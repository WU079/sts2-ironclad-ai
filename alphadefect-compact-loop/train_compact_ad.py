"""GPU Policy-KL + Value Distillation & DAgger Trainer for CompactLoopADNet (2-Layer x 3~4 Loops).

Features:
  - Uses pre-labeled Teacher flat candidate logits (float16) + values -> 0 teacher forward cost during training!
  - Deep supervision across BOTH K=3 (6 eff layers) and K=4 (8 eff layers): 0.30*L(K=3) + 0.70*L(K=4).
  - Dual-temperature KL: KL(T=1.0) + soft_w * T^2 * KL(T=2.0) + value Huber loss.
  - Upweights macro decisions (card picks, shop, map, relics, events) and DAgger disagreement states.
  - EMA weights (decay=0.997) evaluated on held-out validation split and saved in both FP32 and FP16.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO115 = ROOT / "AlphaDefect-Public" / "game-v0.115.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO115 / "python"))

from sts2rl.features import Ragged, collate_ragged, macro_rows  # noqa: E402
from sts2rl.model import packed_meta, use_tf32  # noqa: E402

from compact_loop_ad import CompactLoopADConfig, CompactLoopADNet, load_student, save_student  # noqa: E402


def load_bundle(paths: list[str]):
    rgs, tlogs, tvals, stags = [], [], [], []
    for p in paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        rgs.append(d["ragged"])
        tlogs.append(d["t_cand_logits"])
        tvals.append(d["t_vals"])
        stags.append(d["source_tag"])
        print(f"  loaded {Path(p).name}: {len(d['ragged']):,} frames, meta={d.get('meta', {})}", flush=True)
    rg = Ragged.concat(rgs) if len(rgs) > 1 else rgs[0]
    tlog = np.concatenate(tlogs) if len(tlogs) > 1 else tlogs[0]
    tval = np.concatenate(tvals) if len(tvals) > 1 else tvals[0]
    stag = np.concatenate(stags) if len(stags) > 1 else stags[0]
    assert len(tlog) == int(rg.cand_off[-1])
    assert len(tval) == len(rg) == len(stag)
    return rg, tlog, tval, stag


def extract_cand_slice(arr: np.ndarray, off: np.ndarray, idx: np.ndarray) -> np.ndarray:
    lens = off[idx + 1] - off[idx]
    starts = np.repeat(off[idx], lens)
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    return arr[starts + within]


def make_batch(rg: Ragged, tlog: np.ndarray, tval: np.ndarray, weights: np.ndarray, idx: np.ndarray, dev: torch.device):
    sub = rg.select(idx)
    bt = collate_ragged(sub, attend=False)
    b = bt.to(dev)
    if dev.type == "cuda":
        b.update({k: (torch.from_numpy(v).to(dev, non_blocking=True) if isinstance(v, np.ndarray) else v)
                  for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
    B = len(idx)
    tl_flat = torch.from_numpy(extract_cand_slice(tlog, rg.cand_off, idx).astype(np.float32)).to(dev, non_blocking=True)
    t_logits = torch.full((B, b["width"]), float("-inf"), dtype=torch.float32, device=dev)
    t_logits.index_put_((b["cand_step"], b["cand_slot"]), tl_flat)
    tv = torch.from_numpy(tval[idx].astype(np.float32)).to(dev, non_blocking=True)
    sw = torch.from_numpy(weights[idx].astype(np.float32)).to(dev, non_blocking=True)
    return b, t_logits, tv, sw


def distill_loss(
    s_logits: torch.Tensor,
    s_val: torch.Tensor,
    t_logits: torch.Tensor,
    t_val: torch.Tensor,
    sample_w: torch.Tensor,
    soft_temp: float = 2.0,
    soft_w: float = 0.25,
    val_w: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sl = s_logits.float()
    tl = t_logits.float()
    valid = torch.isfinite(tl)
    # T = 1.0 KL
    t_lp1 = F.log_softmax(tl, dim=-1)
    t_p1 = torch.where(valid, t_lp1.exp(), torch.zeros_like(tl))
    s_lp1 = F.log_softmax(sl, dim=-1)
    kl1 = torch.where(valid, t_p1 * (t_lp1 - s_lp1), torch.zeros_like(tl)).sum(-1)

    if soft_w > 0 and soft_temp > 1.0:
        t_lpT = F.log_softmax(tl / soft_temp, dim=-1)
        t_pT = torch.where(valid, t_lpT.exp(), torch.zeros_like(tl))
        s_lpT = F.log_softmax(sl / soft_temp, dim=-1)
        klT = torch.where(valid, t_pT * (t_lpT - s_lpT), torch.zeros_like(tl)).sum(-1) * (soft_temp * soft_temp)
        kl = kl1 + soft_w * klT
    else:
        kl = kl1

    lv = F.smooth_l1_loss(s_val.float(), t_val.float(), reduction="none")
    w = sample_w / sample_w.mean().clamp(min=1e-6)
    loss = (w * (kl + val_w * lv)).mean()
    return loss, kl1.mean().detach(), lv.mean().detach()


@torch.no_grad()
def evaluate_val(net: CompactLoopADNet, val_rg, val_tlog, val_tval, val_w, dev: torch.device, batch_size: int = 512, max_n: int = 16384):
    net.eval()
    n = min(len(val_rg), max_n)
    idx_all = np.linspace(0, len(val_rg) - 1, n, dtype=np.int64)
    stats = {k: {"kl": [], "agree": [], "v_mae": [], "macro": []} for k in (3, 4)}
    for s in range(0, n, batch_size):
        idx = idx_all[s : s + batch_size]
        b, t_lg, t_v, _ = make_batch(val_rg, val_tlog, val_tval, val_w, idx, dev)
        mac = b["macro"].cpu()
        t_top = t_lg.argmax(-1)
        valid = torch.isfinite(t_lg)
        t_lp = F.log_softmax(t_lg, -1)
        t_p = torch.where(valid, t_lp.exp(), torch.zeros_like(t_lg))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            taps = net.forward_multi(b, (3, 4))
        for k in (3, 4):
            s_lg, s_v = taps[k]
            s_lp = F.log_softmax(s_lg.float(), -1)
            kl = torch.where(valid, t_p * (t_lp - s_lp), torch.zeros_like(t_lg)).sum(-1).cpu()
            ag = (s_lg.float().argmax(-1) == t_top).float().cpu()
            vmae = (s_v.float() - t_v).abs().cpu()
            stats[k]["kl"].append(kl)
            stats[k]["agree"].append(ag)
            stats[k]["v_mae"].append(vmae)
            stats[k]["macro"].append(mac)
    out = {}
    for k in (3, 4):
        kl = torch.cat(stats[k]["kl"])
        ag = torch.cat(stats[k]["agree"])
        vmae = torch.cat(stats[k]["v_mae"])
        mac = torch.cat(stats[k]["macro"])
        comb = ~mac
        out[f"K{k}"] = {
            "kl": round(float(kl.mean()), 5),
            "kl_combat": round(float(kl[comb].mean()), 5) if comb.any() else None,
            "kl_macro": round(float(kl[mac].mean()), 5) if mac.any() else None,
            "top1": round(float(ag.mean()), 4),
            "top1_combat": round(float(ag[comb].mean()), 4) if comb.any() else None,
            "top1_macro": round(float(ag[mac].mean()), 4) if mac.any() else None,
            "val_mae": round(float(vmae.mean()), 4),
        }
    return out


def update_ema(ema_net: CompactLoopADNet, net: CompactLoopADNet, decay: float):
    with torch.no_grad():
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.lerp_(p, 1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="One or more .pkl training bundles")
    ap.add_argument("--val", required=True, help="Held-out validation .pkl bundle")
    ap.add_argument("--out", required=True, help="Output FP32 EMA checkpoint path (.pt)")
    ap.add_argument("--out-fp16", default="", help="Optional compact FP16 checkpoint path (.pt)")
    ap.add_argument("--init-ckpt", default="", help="Optional student checkpoint to resume/fine-tune (DAgger)")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--embed-rank", type=int, default=64)
    ap.add_argument("--ff-dim", type=int, default=384)
    ap.add_argument("--cand-hidden", type=int, default=256)
    ap.add_argument("--val-hidden", type=int, default=128)
    ap.add_argument("--recycle", action="store_true")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--macro-w", type=float, default=2.5)
    ap.add_argument("--disagree-w", type=float, default=2.5)
    ap.add_argument("--k3-weight", type=float, default=0.30)
    ap.add_argument("--soft-w", type=float, default=0.25)
    ap.add_argument("--val-w", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    use_tf32()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== Loading training bundles ===", flush=True)
    tr_rg, tr_tlog, tr_tval, tr_stag = load_bundle(a.train)
    print("=== Loading validation bundle ===", flush=True)
    va_rg, va_tlog, va_tval, va_stag = load_bundle([a.val])

    # Build per-frame weights: upweight macro decisions & DAgger disagreement states
    tr_mac = macro_rows(tr_rg.header, tr_rg.modes())
    tr_w = np.ones(len(tr_rg), dtype=np.float32)
    tr_w[tr_mac] *= a.macro_w
    tr_w[tr_stag == 2] *= a.disagree_w
    va_w = np.ones(len(va_rg), dtype=np.float32)
    print(
        f"Train total: {len(tr_rg):,} frames (macro={int(tr_mac.sum()):,} [{100*tr_mac.mean():.1f}%], "
        f"dagger_disagree={int((tr_stag==2).sum()):,}) | Val: {len(va_rg):,} frames",
        flush=True,
    )

    if a.init_ckpt:
        net, _ = load_student(a.init_ckpt, device=dev)
        print(f"Resumed student from {a.init_ckpt}", flush=True)
    else:
        cfg = CompactLoopADConfig(
            d=a.d,
            embed_rank=a.embed_rank,
            ff_dim=a.ff_dim,
            cand_hidden=a.cand_hidden,
            val_hidden=a.val_hidden,
            recycle=a.recycle,
        )
        net = CompactLoopADNet(cfg).to(dev)
    net.fast = (dev.type == "cuda")
    br = net.param_breakdown()
    print(f"Student params: {br['total']:,} ({br['total']*4/1e6:.2f} MB FP32 / {br['total']*2/1e6:.2f} MB FP16) | breakdown={br}", flush=True)

    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    # Separate decay vs no-decay parameter groups
    decay_p, nodecay_p = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name and "vocab_base" not in name:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": a.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=a.lr,
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    # Stratified sampling probabilities (mildly boost macro + DAgger disagree so every batch is rich)
    samp_prob = np.ones(len(tr_rg), dtype=np.float64)
    samp_prob[tr_mac] *= math.sqrt(a.macro_w)
    samp_prob[tr_stag == 2] *= math.sqrt(a.disagree_w)
    samp_prob /= samp_prob.sum()
    # Adjust residual loss weight so E[samp * loss_w] == desired target weight
    eff_w = (tr_w / (samp_prob * len(tr_rg))).astype(np.float32)

    best_kl = float("inf")
    best_state = None
    history = []
    t0 = time.time()
    n_tr = len(tr_rg)
    k4_w = 1.0 - a.k3_weight

    if a.init_ckpt:
        v0 = evaluate_val(ema_net, va_rg, va_tlog, va_tval, va_w, dev)
        print(f"Step     0 VAL(EMA): K3={v0['K3']} | K4={v0['K4']}", flush=True)
        best_kl = v0["K4"]["kl"]
        best_state = copy.deepcopy(ema_net.state_dict())

    def prep_cpu_batch(seed_idx: np.ndarray):
        sub = tr_rg.select(seed_idx)
        bt = collate_ragged(sub, attend=False)
        pm = packed_meta(bt.core_idx, bt.core_mask) if dev.type == "cuda" else {}
        tl_flat = extract_cand_slice(tr_tlog, tr_rg.cand_off, seed_idx).astype(np.float32)
        tv = tr_tval[seed_idx].astype(np.float32)
        sw = eff_w[seed_idx].astype(np.float32)
        return bt, pm, tl_flat, tv, sw

    def sample_idx():
        idx = rng.choice(n_tr, size=a.batch, replace=False, p=samp_prob)
        idx.sort()
        return idx

    pool = ThreadPoolExecutor(max_workers=2)
    futs = [pool.submit(prep_cpu_batch, sample_idx()) for _ in range(4)]

    try:
        for step in range(1, a.steps + 1):
            # Cosine LR schedule with linear warmup
            if step <= a.warmup:
                lr = a.lr * (step / max(1, a.warmup))
            else:
                prog = (step - a.warmup) / max(1, a.steps - a.warmup)
                lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = lr

            bt, pm, tl_flat_np, tv_np, sw_np = futs.pop(0).result()
            if step + len(futs) < a.steps:
                futs.append(pool.submit(prep_cpu_batch, sample_idx()))

            b = bt.to(dev)
            if dev.type == "cuda":
                b.update({k: (torch.from_numpy(v).to(dev, non_blocking=True) if isinstance(v, np.ndarray) else v) for k, v in pm.items()})
            B = len(tv_np)
            tl_flat = torch.from_numpy(tl_flat_np).to(dev, non_blocking=True)
            t_lg = torch.full((B, b["width"]), float("-inf"), dtype=torch.float32, device=dev)
            t_lg.index_put_((b["cand_step"], b["cand_slot"]), tl_flat)
            t_v = torch.from_numpy(tv_np).to(dev, non_blocking=True)
            sw = torch.from_numpy(sw_np).to(dev, non_blocking=True)

            net.train()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                taps = net.forward_multi(b, (3, 4))
                l3, kl3, lv3 = distill_loss(taps[3][0], taps[3][1], t_lg, t_v, sw, soft_w=a.soft_w, val_w=a.val_w)
                l4, kl4, lv4 = distill_loss(taps[4][0], taps[4][1], t_lg, t_v, sw, soft_w=a.soft_w, val_w=a.val_w)
                loss = a.k3_weight * l3 + k4_w * l4

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            # Ramp EMA decay early so EMA tracks fast early progress
            d_ema = min(a.ema_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema_net, net, d_ema)

            if step % 200 == 0 or step == 1:
                dt = time.time() - t0
                print(
                    f"Step {step:5d}/{a.steps} | lr={lr:.2e} | kl3={float(kl3):.4f} kl4={float(kl4):.4f} "
                    f"lv4={float(lv4):.4f} | {step/dt:.1f} step/s ({dt:.0f}s)",
                    flush=True,
                )

            if step % a.eval_every == 0 or step == a.steps:
                val_res = evaluate_val(ema_net, va_rg, va_tlog, va_tval, va_w, dev)
                history.append({"step": step, **val_res})
                k3, k4 = val_res["K3"], val_res["K4"]
                print(
                    f"  >>> VAL(EMA) @{step:5d} | "
                    f"K3: KL={k3['kl']:.4f} Top1={100*k3['top1']:.2f}% (C={100*k3['top1_combat']:.2f}% M={100*k3['top1_macro']:.2f}%) | "
                    f"K4: KL={k4['kl']:.4f} Top1={100*k4['top1']:.2f}% (C={100*k4['top1_combat']:.2f}% M={100*k4['top1_macro']:.2f}%) vMAE={k4['val_mae']:.4f}",
                    flush=True,
                )
                if k4["kl"] < best_kl:
                    best_kl = k4["kl"]
                    best_state = copy.deepcopy(ema_net.state_dict())
    finally:
        pool.shutdown(wait=False)

    if best_state is not None:
        ema_net.load_state_dict(best_state)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "train_files": [Path(p).name for p in a.train],
        "train_frames": len(tr_rg),
        "steps": a.steps,
        "best_val_k4_kl": best_kl,
        "history": history,
        "params": br,
    }
    save_student(out_p, ema_net, meta=meta, fp16=False)
    print(f"Saved FP32 EMA best checkpoint: {out_p} ({out_p.stat().st_size/1e6:.2f} MB)", flush=True)
    if a.out_fp16:
        fp16_p = Path(a.out_fp16)
        save_student(fp16_p, ema_net, meta=meta, fp16=True)
        print(f"Saved FP16 EMA best checkpoint: {fp16_p} ({fp16_p.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
