"""Online Streaming On-Policy DAgger Distillation for CompactLoopADNet (2-Layer x 3~4 Loops).

Eliminates both overfitting (memorizing small offline sets) and covariate shift (student drifting off
teacher trajectories) with bounded RAM and zero disk bloat:
  - Keeps persistent 16-env Sts2Headless VecEnv alive across all cycles (zero restart overhead).
  - Maintains a fixed Anchor Buffer (greedy teacher runs) + a Rolling DAgger Ring Buffer (newest
    on-policy student trajectories labeled on GPU by the frozen 78.4 MB teacher).
  - Each cycle:
      1. Roll out EMA student on `runs_per_cycle` brand-new unseen W1 seeds (measuring live A10 win rate!).
      2. Label every visited multi-action frame on GPU with frozen Teacher (exact logits + value + disagree tag).
      3. Append to Rolling DAgger Ring Buffer (evicting oldest DAgger chunks once over cap).
      4. Run `steps_per_cycle` AdamW + EMA gradient steps with deep supervision on K=3 & K=4,
         upweighting macro decisions and student-teacher disagreements.
      5. Evaluate EMA weights on held-out R1[200:250] validation set and save best checkpoint (FP32 + FP16).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO115 = ROOT / "AlphaDefect-Public" / "game-v0.115.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO115 / "python"))

from sts2env import EngineError, VecEnv  # noqa: E402
from sts2rl.actor import MODE_RUN  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, macro_rows  # noqa: E402
from sts2rl.model import packed_meta, use_tf32  # noqa: E402

from collect_distill_data import load_seeds, load_teacher, teacher_label_ragged  # noqa: E402
from compact_loop_ad import CompactLoopADNet, load_student, save_student  # noqa: E402
from train_compact_ad import distill_loss, evaluate_val, extract_cand_slice, load_bundle, update_ema  # noqa: E402


class ChunkPool:
    """Bounded FIFO ring buffer of labeled Ragged chunks (avoids expensive global concat on every cycle)."""

    def __init__(self, max_frames: int, macro_w: float, disagree_w: float):
        self.max_frames = max_frames
        self.macro_w = macro_w
        self.disagree_w = disagree_w
        self.chunks: deque[dict] = deque()
        self.total_frames = 0

    def add(self, rg: Ragged, tlog: np.ndarray, tval: np.ndarray, stag: np.ndarray) -> None:
        mac = macro_rows(rg.header, rg.modes())
        w = np.ones(len(rg), dtype=np.float32)
        w[mac] *= self.macro_w
        w[stag == 2] *= self.disagree_w
        sp = np.ones(len(rg), dtype=np.float64)
        sp[mac] *= math.sqrt(self.macro_w)
        sp[stag == 2] *= math.sqrt(self.disagree_w)
        sp /= sp.sum()
        eff_w = (w / (sp * len(rg))).astype(np.float32)
        self.chunks.append({
            "rg": rg,
            "tlog": tlog,
            "tval": tval,
            "stag": stag,
            "eff_w": eff_w,
            "sp": sp,
            "n": len(rg),
        })
        self.total_frames += len(rg)
        while len(self.chunks) > 1 and self.total_frames > self.max_frames:
            old = self.chunks.popleft()
            self.total_frames -= old["n"]

    def sample_batch_cpu(self, batch_size: int, rng: np.random.Generator, use_packed: bool):
        # Allocate counts across chunks proportional to chunk frame count
        ns = np.array([c["n"] for c in self.chunks], dtype=np.float64)
        probs = ns / ns.sum()
        counts = rng.multinomial(batch_size, probs)
        rgs, tls, tvs, sws = [], [], [], []
        for c, k in zip(self.chunks, counts):
            if k <= 0:
                continue
            k = min(int(k), c["n"])
            idx = rng.choice(c["n"], size=k, replace=False, p=c["sp"])
            idx.sort()
            rgs.append(c["rg"].select(idx))
            tls.append(extract_cand_slice(c["tlog"], c["rg"].cand_off, idx).astype(np.float32))
            tvs.append(c["tval"][idx].astype(np.float32))
            sws.append(c["eff_w"][idx].astype(np.float32))
        rg_b = Ragged.concat(rgs) if len(rgs) > 1 else rgs[0]
        bt = collate_ragged(rg_b, attend=False)
        pm = packed_meta(bt.core_idx, bt.core_mask) if use_packed else {}
        return bt, pm, np.concatenate(tls), np.concatenate(tvs), np.concatenate(sws)


@torch.no_grad()
def collect_wave(
    env: VecEnv,
    actor_net: CompactLoopADNet,
    teacher,
    seeds: list[str],
    dev: torch.device,
    asc: int = 10,
    temp: float = 0.0,
    eps: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[Ragged, np.ndarray, np.ndarray, np.ndarray, dict]:
    actor_net.eval()
    task_idx = 0
    obs_buf = []
    student_acts = []
    wins = 0
    done_runs = 0
    stuck_runs = 0
    floors = []
    steps = {}
    fight0 = {}
    cur_obs = {}
    t0 = time.time()

    def launch(i: int):
        nonlocal task_idx
        if task_idx >= len(seeds):
            return
        sd = seeds[task_idx]
        task_idx += 1
        steps[i] = 0
        fight0[i] = 0
        env.send(i, {
            "op": "reset",
            "mode": "run",
            "character": "IRONCLAD",
            "ascension": asc,
            "seed": sd,
            "obs_format": 28,
            "route_summary": True,
            "loop_cut": True,
            "stall_turns": 20,
        })

    def handle_obs(i: int, o):
        nonlocal wins, done_runs, stuck_runs
        if isinstance(o, EngineError):
            done_runs += 1
            stuck_runs += 1
            floors.append(0)
            launch(i)
            return
        if o.done or o.stuck or o.num_actions == 0:
            done_runs += 1
            if o.victory:
                wins += 1
            if o.stuck:
                stuck_runs += 1
            floors.append(int(o.floor))
            launch(i)
            return
        steps[i] += 1
        if not o.in_combat:
            fight0[i] = steps[i]
        elif steps[i] - fight0[i] > 800 or steps[i] > 10000:
            done_runs += 1
            stuck_runs += 1
            floors.append(int(o.floor))
            launch(i)
            return
        cur_obs[i] = o

    for i in range(len(env)):
        launch(i)

    while env.pending or cur_obs:
        for i, o in env.recv_ready(timeout=1.0):
            handle_obs(i, o)
        deadline = time.time() + 0.002
        while cur_obs and env.pending and time.time() < deadline:
            for i, o in env.recv_ready(timeout=max(0.0, deadline - time.time())):
                handle_obs(i, o)
        if not cur_obs:
            continue
        ids = list(cur_obs)
        batch_obs = [cur_obs.pop(i) for i in ids]
        rg_step = Ragged.from_obs(batch_obs, np.full(len(ids), MODE_RUN, dtype=np.int64))
        bt = collate_ragged(rg_step, attend=False)
        b = bt.to(dev)
        if dev.type == "cuda":
            b.update({k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v)
                      for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg, _ = actor_net.forward_infer(b)
        lg_np = lg.float().cpu().numpy()
        for k, (i, o) in enumerate(zip(ids, batch_obs)):
            m = o.num_actions
            row = lg_np[k, :m]
            greedy_act = int(np.argmax(row))
            if eps > 0 and m > 1 and rng is not None and rng.random() < eps:
                act = int(rng.integers(0, m))
            elif temp > 0 and m > 1 and rng is not None:
                sh = (row - np.max(row)) / temp
                pr = np.exp(sh)
                pr /= pr.sum()
                act = int(rng.choice(m, p=pr))
            else:
                act = greedy_act
            if m >= 2:
                obs_buf.append(o)
                student_acts.append(greedy_act)
            env.send_step(i, act)

    dt_roll = time.time() - t0
    rg_all = Ragged.from_obs(obs_buf, np.full(len(obs_buf), MODE_RUN, dtype=np.int64))
    del obs_buf

    t_lbl = time.time()
    t_cand_logits, t_vals = teacher_label_ragged(teacher, rg_all, dev, batch_size=256)
    s_acts = np.asarray(student_acts, dtype=np.int32)
    stag = np.ones(len(rg_all), dtype=np.uint8)
    for idx in range(len(rg_all)):
        c0, c1 = int(rg_all.cand_off[idx]), int(rg_all.cand_off[idx + 1])
        if s_acts[idx] != int(np.argmax(t_cand_logits[c0:c1])):
            stag[idx] = 2
    dt_lbl = time.time() - t_lbl
    stats = {
        "runs": done_runs,
        "wins": wins,
        "win_rate": round(100.0 * wins / max(1, done_runs), 2),
        "avg_floor": round(float(np.mean(floors)), 2) if floors else 0.0,
        "stuck": stuck_runs,
        "frames": len(rg_all),
        "disagree_pct": round(100.0 * float((stag == 2).mean()), 2),
        "roll_s": round(dt_roll, 1),
        "label_s": round(dt_lbl, 1),
    }
    return rg_all, t_cand_logits, t_vals, stag, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--anchor", nargs="+", required=True, help="Offline teacher .pkl files kept as permanent anchor buffer")
    ap.add_argument("--val", required=True, help="Held-out val_r1_50.pkl")
    ap.add_argument("--seeds-file", required=True)
    ap.add_argument("--seed-start", type=int, default=550)
    ap.add_argument("--cycles", type=int, default=16)
    ap.add_argument("--runs-per-cycle", type=int, default=100)
    ap.add_argument("--steps-per-cycle", type=int, default=600)
    ap.add_argument("--dagger-cap", type=int, default=450000, help="Max DAgger frames kept in rolling ring buffer")
    ap.add_argument("--anchor-frac", type=float, default=0.30, help="Fraction of minibatch drawn from teacher anchor buffer")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--macro-w", type=float, default=2.5)
    ap.add_argument("--disagree-w", type=float, default=2.0)
    ap.add_argument("--k3-weight", type=float, default=0.30)
    ap.add_argument("--soft-w", type=float, default=0.25)
    ap.add_argument("--val-w", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--temp-odd", type=float, default=0.25, help="Mild sampling temp on odd cycles for extra state coverage (even cycles pure greedy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-fp16", required=True)
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()

    use_tf32()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== Loading frozen 78.4MB Teacher & Student init checkpoint ===", flush=True)
    teacher = load_teacher(a.teacher, dev)
    net, _ = load_student(a.init_ckpt, device=dev, eval_loops=4)
    net.fast = (dev.type == "cuda")
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    br = net.param_breakdown()
    print(f"Student: {br['total']:,} params ({br['total']*2/1e6:.2f} MB FP16), 2L x K=3~4 loops", flush=True)

    print("=== Loading permanent Anchor Buffer & Val set ===", flush=True)
    anc_rg, anc_tlog, anc_tval, anc_stag = load_bundle(a.anchor)
    anchor_pool = ChunkPool(max_frames=10_000_000, macro_w=a.macro_w, disagree_w=a.disagree_w)
    anchor_pool.add(anc_rg, anc_tlog, anc_tval, anc_stag)
    dagger_pool = ChunkPool(max_frames=a.dagger_cap, macro_w=a.macro_w, disagree_w=a.disagree_w)
    va_rg, va_tlog, va_tval, _ = load_bundle([a.val])
    va_w = np.ones(len(va_rg), dtype=np.float32)

    total_seeds_needed = a.cycles * a.runs_per_cycle
    all_seeds = load_seeds(a.seeds_file, a.seed_start, total_seeds_needed)
    assert len(all_seeds) == total_seeds_needed, f"Need {total_seeds_needed} seeds from {a.seed_start}, got {len(all_seeds)}"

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

    v0 = evaluate_val(ema_net, va_rg, va_tlog, va_tval, va_w, dev)
    best_kl = v0["K4"]["kl"]
    best_state = copy.deepcopy(ema_net.state_dict())
    print(
        f"Init VAL(EMA) | K3: KL={v0['K3']['kl']:.4f} Top1={100*v0['K3']['top1']:.2f}% | "
        f"K4: KL={v0['K4']['kl']:.4f} Top1={100*v0['K4']['top1']:.2f}% "
        f"(C={100*v0['K4']['top1_combat']:.2f}% M={100*v0['K4']['top1_macro']:.2f}%)",
        flush=True,
    )

    total_steps = a.cycles * a.steps_per_cycle
    global_step = 0
    k4_w = 1.0 - a.k3_weight
    history = [{"cycle": 0, "val": v0}]
    t_all = time.time()

    with VecEnv(a.envs) as env, ThreadPoolExecutor(max_workers=2) as pool:
        for cyc in range(1, a.cycles + 1):
            wave_seeds = all_seeds[(cyc - 1) * a.runs_per_cycle : cyc * a.runs_per_cycle]
            # Even cycles: pure greedy (tracks true live A10 win rate!); Odd cycles: mild temp for extra state diversity
            wave_temp = a.temp_odd if (cyc % 2 == 1 and cyc < a.cycles) else 0.0
            rg_w, tl_w, tv_w, st_w, wstats = collect_wave(
                env, ema_net, teacher, wave_seeds, dev, asc=10, temp=wave_temp, eps=0.0, rng=rng
            )
            dagger_pool.add(rg_w, tl_w, tv_w, st_w)
            tag_mode = "GREEDY" if wave_temp == 0.0 else f"temp={wave_temp}"
            print(
                f"\n[Cycle {cyc:2d}/{a.cycles} | {tag_mode}] Live A10: {wstats['wins']}/{wstats['runs']} ({wstats['win_rate']:5.1f}%) "
                f"AvgFlr={wstats['avg_floor']:5.2f} | +{wstats['frames']:,} frames (disagree={wstats['disagree_pct']:.2f}%) | "
                f"DAggerBuf={dagger_pool.total_frames:,} | roll={wstats['roll_s']}s lbl={wstats['label_s']}s",
                flush=True,
            )

            # Train steps_per_cycle gradient updates mixing Anchor + Rolling DAgger buffer
            b_anc = int(round(a.batch * a.anchor_frac))
            b_dag = a.batch - b_anc
            use_pk = (dev.type == "cuda")

            def prep_mixed(job_seed: int):
                jrng = np.random.default_rng(job_seed)
                bt1, pm1, tl1, tv1, sw1 = anchor_pool.sample_batch_cpu(b_anc, jrng, use_pk)
                bt2, pm2, tl2, tv2, sw2 = dagger_pool.sample_batch_cpu(b_dag, jrng, use_pk)
                return (bt1, pm1, tl1, tv1, sw1), (bt2, pm2, tl2, tv2, sw2)

            futs = [pool.submit(prep_mixed, int(rng.integers(0, 2**31))) for _ in range(3)]
            t_tr = time.time()
            kl4_acc = []
            for s in range(1, a.steps_per_cycle + 1):
                global_step += 1
                if global_step <= 200:
                    lr = a.lr * (global_step / 200.0)
                else:
                    prog = (global_step - 200) / max(1, total_steps - 200)
                    lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * prog))
                for g in opt.param_groups:
                    g["lr"] = lr

                sub1, sub2 = futs.pop(0).result()
                if s + len(futs) < a.steps_per_cycle:
                    futs.append(pool.submit(prep_mixed, int(rng.integers(0, 2**31))))

                net.train()
                opt.zero_grad(set_to_none=True)
                for frac, (bt, pm, tl_np, tv_np, sw_np) in ((a.anchor_frac, sub1), (1.0 - a.anchor_frac, sub2)):
                    b = bt.to(dev)
                    if dev.type == "cuda":
                        b.update({k: (torch.from_numpy(v).to(dev, non_blocking=True) if isinstance(v, np.ndarray) else v) for k, v in pm.items()})
                    B = len(tv_np)
                    tl_flat = torch.from_numpy(tl_np).to(dev, non_blocking=True)
                    t_lg = torch.full((B, b["width"]), float("-inf"), dtype=torch.float32, device=dev)
                    t_lg.index_put_((b["cand_step"], b["cand_slot"]), tl_flat)
                    t_v = torch.from_numpy(tv_np).to(dev, non_blocking=True)
                    sw = torch.from_numpy(sw_np).to(dev, non_blocking=True)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        taps = net.forward_multi(b, (3, 4))
                        l3, kl3, _ = distill_loss(taps[3][0], taps[3][1], t_lg, t_v, sw, soft_w=a.soft_w, val_w=a.val_w)
                        l4, kl4, _ = distill_loss(taps[4][0], taps[4][1], t_lg, t_v, sw, soft_w=a.soft_w, val_w=a.val_w)
                        loss = frac * (a.k3_weight * l3 + k4_w * l4)
                    loss.backward()
                    if frac > 0.5:
                        kl4_acc.append(float(kl4))
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                update_ema(ema_net, net, a.ema_decay)

            dt_tr = time.time() - t_tr
            val_res = evaluate_val(ema_net, va_rg, va_tlog, va_tval, va_w, dev)
            k3, k4 = val_res["K3"], val_res["K4"]
            print(
                f"  Train {a.steps_per_cycle} steps ({dt_tr:.1f}s, lr={lr:.2e}, dag_kl4={np.mean(kl4_acc):.4f}) | "
                f"VAL(EMA): K3 KL={k3['kl']:.4f} Top1={100*k3['top1']:.2f}% | "
                f"K4 KL={k4['kl']:.4f} Top1={100*k4['top1']:.2f}% "
                f"(C={100*k4['top1_combat']:.2f}% M={100*k4['top1_macro']:.2f}%) vMAE={k4['val_mae']:.4f} "
                f"| total={(time.time()-t_all)/60:.1f}m",
                flush=True,
            )
            history.append({"cycle": cyc, "global_step": global_step, "wave": wstats, "val": val_res})

            # Always save latest AND track best by val K4 KL
            meta = {"cycles_done": cyc, "global_step": global_step, "best_val_k4_kl": min(best_kl, k4["kl"]), "history": history, "params": br}
            if k4["kl"] < best_kl:
                best_kl = k4["kl"]
                best_state = copy.deepcopy(ema_net.state_dict())
                save_student(a.out, ema_net, meta=meta, fp16=False)
                save_student(a.out_fp16, ema_net, meta=meta, fp16=True)
                print(f"  *** NEW BEST VAL KL={best_kl:.5f} -> saved {Path(a.out_fp16).name} ***", flush=True)

    # Also save final EMA checkpoint in case final on-policy wave is strongest in real play
    final_fp16 = Path(a.out_fp16).with_name(Path(a.out_fp16).stem + "_final.pt")
    save_student(final_fp16, ema_net, meta={"cycles_done": a.cycles, "history": history, "params": br}, fp16=True)
    print(f"\n=== ONLINE DAGGER COMPLETE! Best val K4 KL={best_kl:.5f} | Saved best={a.out_fp16} & final={final_fp16} ===", flush=True)


if __name__ == "__main__":
    main()
