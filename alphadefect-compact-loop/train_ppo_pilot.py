"""Small-Batch KL-Anchored PPO Self-Play Pilot for CompactLoopADNet (K=3, 3.52 MiB) on STS2 v0.115.0.

Key design safeguards to prevent forgetting when RL fine-tuning a 63.0% distilled expert on 1x RTX 3080:
  1. Exact AlphaDefect Ironclad return scale (floor=0.02, act1_boss=0.1, act2_boss=0.5,
     act3_boss1=1.5, act3_boss2=2.0, victory=2.0 -> total ~7.08 on win, matching our distilled value head!).
  2. Dual-chain GAE: step-by-step GAE (gamma=1.0, lam=0.95) for combat + macro-chain GAE (`gae_macro`)
     collapsing inter-macro rewards directly onto macro decisions.
  3. Paired-seed rollouts (32 seeds x 2 rollouts = 64 runs/iter) so seed-difficulty luck cancels out cleanly.
  4. Critic-only warmup iteration (Iter 0) to align value heads to exact v0.115.0 returns before moving policy.
  5. Frozen Stage-3 63.0% reference KL anchor (`kl_coef=0.05`) + conservative PPO clip (`0.15`) +
     `target_kl=0.025` early stop + EMA weights (`decay=0.95` per iter).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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

from sts2env import EngineError, VecEnv  # noqa: E402
from sts2rl.actor import MODE_RUN, is_macro  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, macro_rows  # noqa: E402
from sts2rl.model import packed_meta, use_tf32  # noqa: E402
from sts2rl.train import gae, gae_macro  # noqa: E402

from collect_distill_data import load_seeds  # noqa: E402
from compact_loop_ad import CompactLoopADNet, load_student, save_student  # noqa: E402


# Exact AlphaDefect Ironclad reward constants (from ironclad_ema_v24782.pt config)
R_FLOOR = 0.02
R_ACT1_BOSS = 0.10
R_ACT2_BOSS = 0.50
R_ACT3_BOSS1 = 1.50
R_ACT3_BOSS2 = 2.00
R_VICTORY = 2.00
R_STUCK_PENALTY = -1.0


@torch.no_grad()
def collect_ppo_batch(
    env: VecEnv,
    net: CompactLoopADNet,
    seeds: list[str],
    dev: torch.device,
    rng: np.random.Generator,
    *,
    greedy: bool = False,
    pair_seeds: bool = True,
) -> tuple[dict, dict]:
    """Roll out full A10 runs (optionally paired 2x per seed) and compute exact dual-chain GAE."""
    net.eval()
    run_specs: list[tuple[int, str]] = []
    if pair_seeds:
        for gid, sd in enumerate(seeds):
            run_specs.append((gid, sd))
            run_specs.append((gid, sd))
    else:
        for gid, sd in enumerate(seeds):
            run_specs.append((gid, sd))

    task_idx = 0
    trajs: list[dict] = []
    per_env = {}
    cur_obs = {}
    t0 = time.time()

    def launch(i: int):
        nonlocal task_idx
        if task_idx >= len(run_specs):
            return
        gid, sd = run_specs[task_idx]
        task_idx += 1
        per_env[i] = {
            "gid": gid,
            "seed": sd,
            "obs": [],
            "acts": [],
            "logp": [],
            "vals": [],
            "rews": [],
            "mac": [],
            "multi": [],
            "prev_floor": 0,
            "prev_act": 0,
            "prev_b3_won": 0,
            "steps": 0,
            "fight0": 0,
        }
        env.send(i, {
            "op": "reset",
            "mode": "run",
            "character": "IRONCLAD",
            "ascension": 10,
            "seed": sd,
            "obs_format": 28,
            "route_summary": True,
            "loop_cut": True,
            "stall_turns": 20,
        })

    def finalize(i: int, won: bool, stuck: bool, final_floor: int):
        tr = per_env.pop(i)
        n = len(tr["obs"])
        if n > 0:
            rews = np.asarray(tr["rews"], dtype=np.float32)
            if won and not stuck:
                rews[-1] += R_VICTORY + R_ACT3_BOSS2
            elif stuck:
                rews[-1] += R_STUCK_PENALTY
            vals = np.asarray(tr["vals"], dtype=np.float32)
            mac = np.asarray(tr["mac"], dtype=bool)
            adv, ret = gae(vals, rews, gamma=1.0, lam=0.95)
            gae_macro(vals, rews, mac, lam=0.95, adv=adv, ret=ret)
            trajs.append({
                "gid": tr["gid"],
                "win": bool(won and not stuck),
                "stuck": bool(stuck),
                "floor": int(final_floor),
                "total_ret": float(rews.sum()),
                "obs": tr["obs"],
                "acts": np.asarray(tr["acts"], dtype=np.int64),
                "logp": np.asarray(tr["logp"], dtype=np.float32),
                "vals": vals,
                "adv": adv.astype(np.float32),
                "ret": ret.astype(np.float32),
                "mac": mac,
                "multi": np.asarray(tr["multi"], dtype=bool),
            })
        launch(i)

    def handle_obs(i: int, o):
        tr = per_env[i]
        if isinstance(o, EngineError):
            finalize(i, False, True, tr["prev_floor"])
            return
        # Credit incremental milestone rewards to the PREVIOUS action that caused this transition
        if tr["rews"]:
            r_inc = 0.0
            fl = int(o.floor)
            ac = int(o.act)
            b3w = int(o.header[24]) if ac == 2 else 0
            if fl > tr["prev_floor"]:
                r_inc += R_FLOOR * (fl - tr["prev_floor"])
            if ac > tr["prev_act"]:
                if tr["prev_act"] == 0 and ac >= 1:
                    r_inc += R_ACT1_BOSS
                if tr["prev_act"] <= 1 and ac >= 2:
                    r_inc += R_ACT2_BOSS
            if ac == 2 and b3w > tr["prev_b3_won"]:
                r_inc += R_ACT3_BOSS1 * (b3w - tr["prev_b3_won"])
            tr["rews"][-1] += r_inc
            tr["prev_floor"] = max(tr["prev_floor"], fl)
            tr["prev_act"] = max(tr["prev_act"], ac)
            if ac == 2:
                tr["prev_b3_won"] = max(tr["prev_b3_won"], b3w)
        else:
            tr["prev_floor"] = int(o.floor)
            tr["prev_act"] = int(o.act)

        if o.done or o.stuck or o.num_actions == 0:
            finalize(i, bool(o.victory), bool(o.stuck), max(tr["prev_floor"], int(o.floor)))
            return
        tr["steps"] += 1
        if not o.in_combat:
            tr["fight0"] = tr["steps"]
        elif tr["steps"] - tr["fight0"] > 800 or tr["steps"] > 10000:
            finalize(i, False, True, tr["prev_floor"])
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
            lg, val = net.forward_infer(b)
        lg_f = lg.float()
        lp_all = F.log_softmax(lg_f, dim=-1).cpu().numpy()
        val_np = val.float().cpu().numpy()

        for k, (i, o) in enumerate(zip(ids, batch_obs)):
            m = o.num_actions
            lp_row = lp_all[k, :m]
            if greedy or m == 1:
                act = int(np.argmax(lp_row))
            else:
                probs = np.exp(lp_row - np.max(lp_row))
                probs = probs / probs.sum()
                act = int(rng.choice(m, p=probs))
            tr = per_env[i]
            tr["obs"].append(o)
            tr["acts"].append(act)
            tr["logp"].append(float(lp_row[act]))
            tr["vals"].append(float(val_np[k]))
            tr["rews"].append(0.0)
            tr["mac"].append(bool(is_macro(o)))
            tr["multi"].append(bool(m >= 2))
            env.send_step(i, act)

    dt = time.time() - t0
    wins = sum(1 for t in trajs if t["win"])
    stuck = sum(1 for t in trajs if t["stuck"])
    avg_flr = float(np.mean([t["floor"] for t in trajs])) if trajs else 0.0
    avg_ret = float(np.mean([t["total_ret"] for t in trajs])) if trajs else 0.0

    # Paired-seed GRPO signal check: how many seed pairs had 1 win + 1 loss!
    pair_split = 0
    if pair_seeds:
        by_g: dict[int, list[dict]] = {}
        for t in trajs:
            by_g.setdefault(t["gid"], []).append(t)
        for g_list in by_g.values():
            if len(g_list) == 2 and g_list[0]["win"] != g_list[1]["win"]:
                pair_split += 1
            # Mildly center macro terminal advantages within exact seed pairs to kill seed-difficulty noise!
            if len(g_list) == 2:
                dr = 0.5 * (g_list[0]["total_ret"] - g_list[1]["total_ret"])
                # Blend 25% pure within-seed outcome contrast into macro steps
                g_list[0]["adv"][g_list[0]["mac"]] = 0.75 * g_list[0]["adv"][g_list[0]["mac"]] + 0.25 * dr
                g_list[1]["adv"][g_list[1]["mac"]] = 0.75 * g_list[1]["adv"][g_list[1]["mac"]] - 0.25 * dr

    # Filter to multi-action steps for PPO training (1-action steps have 0 policy gradient!)
    obs_all = []
    acts_l, lp_l, adv_l, ret_l, mac_l, val_l = [], [], [], [], [], []
    for t in trajs:
        keep = t["multi"]
        for o, kflag in zip(t["obs"], keep):
            if kflag:
                obs_all.append(o)
        acts_l.append(t["acts"][keep])
        lp_l.append(t["logp"][keep])
        adv_l.append(t["adv"][keep])
        ret_l.append(t["ret"][keep])
        mac_l.append(t["mac"][keep])
        val_l.append(t["vals"][keep])

    rg = Ragged.from_obs(obs_all, np.full(len(obs_all), MODE_RUN, dtype=np.int64))
    batch_data = {
        "rg": rg,
        "acts": np.concatenate(acts_l),
        "logp": np.concatenate(lp_l),
        "adv": np.concatenate(adv_l),
        "ret": np.concatenate(ret_l),
        "mac": np.concatenate(mac_l),
        "vals": np.concatenate(val_l),
    }
    stats = {
        "runs": len(trajs),
        "wins": wins,
        "win_rate": round(100.0 * wins / max(1, len(trajs)), 2),
        "avg_floor": round(avg_flr, 2),
        "avg_ret": round(avg_ret, 3),
        "stuck": stuck,
        "pair_splits": pair_split,
        "frames": len(rg),
        "roll_s": round(dt, 1),
    }
    return batch_data, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--seeds-file", required=True)
    ap.add_argument("--val-seeds-file", required=True)
    ap.add_argument("--seed-start", type=int, default=4000)
    ap.add_argument("--val-seed-start", type=int, default=200)
    ap.add_argument("--val-runs", type=int, default=50)
    ap.add_argument("--iters", type=int, default=10, help="PPO policy-update iterations (excluding 1 critic warmup iter)")
    ap.add_argument("--pairs-per-iter", type=int, default=32, help="32 paired seeds x 2 = 64 runs/iter")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--lr-actor", type=float, default=2.5e-5)
    ap.add_argument("--lr-critic", type=float, default=1.5e-4)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--kl-coef", type=float, default=0.05, help="Reference KL anchor weight to frozen Stage-3 63.0% policy")
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-combat", type=float, default=0.004)
    ap.add_argument("--ent-macro", type=float, default=0.015)
    ap.add_argument("--ema-decay", type=float, default=0.90, help="Per-iteration EMA smoothing over PPO updates")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-fp16", required=True)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()

    use_tf32()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== Loading Stage-3 63.0% K=3 Champion + Frozen Reference Anchor ===", flush=True)
    net, _ = load_student(a.init_ckpt, device=dev, eval_loops=3, dynamic_loop=False)
    net.fast = (dev.type == "cuda")
    ref_net = copy.deepcopy(net).eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    br = net.param_breakdown()
    print(f"PPO K=3 Student: {br['total']:,} params ({br['total']*2/1024/1024:.2f} MiB FP16)", flush=True)

    # Separate critic parameters vs trunk/policy parameters
    critic_p, actor_p = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("value_mlp", "value_mlp_m")):
            critic_p.append(p)
        else:
            actor_p.append(p)

    opt_critic = torch.optim.Adam(critic_p, lr=a.lr_critic, eps=1e-5)
    opt_all = torch.optim.Adam(
        [{"params": actor_p, "lr": a.lr_actor}, {"params": critic_p, "lr": a.lr_critic}],
        eps=1e-5,
    )

    total_seeds = (a.iters + 1) * a.pairs_per_iter
    train_seeds = load_seeds(a.seeds_file, a.seed_start, total_seeds)
    val_seeds = load_seeds(a.val_seeds_file, a.val_seed_start, a.val_runs)

    history = []
    t_start = time.time()
    best_val_wr = -1.0

    with VecEnv(a.envs) as env:
        # Optional quick baseline check on val_seeds (50 greedy runs)
        if a.val_runs > 0:
            _, v0_st = collect_ppo_batch(env, ema_net, val_seeds, dev, rng, greedy=True, pair_seeds=False)
            best_val_wr = v0_st["win_rate"]
            print(f"[Init Val Greedy {a.val_runs} runs] win={v0_st['wins']}/{v0_st['runs']} ({v0_st['win_rate']}%) AvgFlr={v0_st['avg_floor']} ({v0_st['roll_s']}s)", flush=True)
            history.append({"iter": 0, "val": v0_st})

        for it in range(0, a.iters + 1):
            is_warmup = (it == 0)
            iter_seeds = train_seeds[it * a.pairs_per_iter : (it + 1) * a.pairs_per_iter]
            data, st = collect_ppo_batch(env, net, iter_seeds, dev, rng, greedy=False, pair_seeds=True)
            n = len(data["rg"])
            # Normalize advantages SEPARATELY for combat vs macro so neither dominates!
            adv = data["adv"].copy()
            mac = data["mac"]
            for mask in (~mac, mac):
                if mask.sum() > 1:
                    adv[mask] = (adv[mask] - adv[mask].mean()) / (adv[mask].std() + 1e-6)
            ret = data["ret"]
            # Explained variance of current value head BEFORE update
            ev = 1.0 - float(np.var(ret - data["vals"]) / (np.var(ret) + 1e-8))

            # Run PPO (or critic-only warmup) epochs
            t_upd = time.time()
            pg_losses, vf_losses, kl_refs, approx_kls, clip_fracs, ents = [], [], [], [], [], []
            stopped_early = False
            n_ep = 3 if is_warmup else a.epochs
            opt = opt_critic if is_warmup else opt_all

            # Cosine LR decay across policy iters
            if not is_warmup:
                prog = (it - 1) / max(1, a.iters - 1)
                scale = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = a.lr_actor * scale
                opt.param_groups[1]["lr"] = a.lr_critic * scale

            for ep in range(n_ep):
                perm = rng.permutation(n)
                for s0 in range(0, n, a.minibatch):
                    idx = perm[s0 : s0 + a.minibatch]
                    if len(idx) < 32:
                        continue
                    idx.sort()
                    sub = data["rg"].select(idx)
                    bt = collate_ragged(sub, attend=False)
                    b = bt.to(dev)
                    if dev.type == "cuda":
                        b.update({k: (torch.from_numpy(v).to(dev, non_blocking=True) if isinstance(v, np.ndarray) else v)
                                  for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
                    acts_t = torch.from_numpy(data["acts"][idx]).to(dev, non_blocking=True)
                    old_lp_t = torch.from_numpy(data["logp"][idx]).to(dev, non_blocking=True)
                    adv_t = torch.from_numpy(adv[idx]).to(dev, non_blocking=True)
                    ret_t = torch.from_numpy(ret[idx]).to(dev, non_blocking=True)
                    mac_t = torch.from_numpy(mac[idx]).to(dev, non_blocking=True)

                    net.train()
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        lg, val = net(b)
                        if not is_warmup:
                            with torch.no_grad():
                                rlg, _ = ref_net.forward_infer(b)

                    vf_loss = F.smooth_l1_loss(val.float(), ret_t)
                    if is_warmup:
                        loss = vf_loss
                        vf_losses.append(float(vf_loss.item()))
                    else:
                        lg_f = lg.float()
                        valid = torch.isfinite(lg_f)
                        lp_all = F.log_softmax(lg_f, dim=-1)
                        p_all = torch.where(valid, lp_all.exp(), torch.zeros_like(lg_f))
                        new_lp = lp_all.gather(1, acts_t[:, None]).squeeze(-1)
                        log_ratio = (new_lp - old_lp_t).clamp(-5.0, 5.0)
                        ratio = log_ratio.exp()
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        if float(approx_kl.item()) > a.target_kl * 1.5 and ep > 0:
                            stopped_early = True
                            break
                        pg1 = -adv_t * ratio
                        pg2 = -adv_t * ratio.clamp(1.0 - a.clip, 1.0 + a.clip)
                        pg_loss = torch.maximum(pg1, pg2).mean()

                        ent = -torch.where(p_all > 0, p_all * lp_all, torch.zeros_like(p_all)).sum(-1)
                        ent_w = torch.where(mac_t, a.ent_macro, a.ent_combat)
                        ent_bonus = (ent_w * ent).mean()

                        # Anchor KL(pi_ref || pi_new) against frozen Stage-3 63.0% policy!
                        rlp_all = F.log_softmax(rlg.float(), dim=-1)
                        rp_all = torch.where(valid, rlp_all.exp(), torch.zeros_like(rlg.float()))
                        kl_ref = torch.where(valid, rp_all * (rlp_all - lp_all), torch.zeros_like(lg_f)).sum(-1).mean()

                        loss = pg_loss + a.vf_coef * vf_loss + a.kl_coef * kl_ref - ent_bonus

                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(vf_loss.item()))
                        kl_refs.append(float(kl_ref.item()))
                        approx_kls.append(float(approx_kl.item()))
                        clip_fracs.append(float(((ratio - 1.0).abs() > a.clip).float().mean().item()))
                        ents.append(float(ent.mean().item()))

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_p if is_warmup else net.parameters(), 1.0)
                    opt.step()

                if stopped_early:
                    break

            # Update EMA after each policy iteration (on warmup, sync critic into EMA directly)
            with torch.no_grad():
                if is_warmup:
                    for pe, p in zip(ema_net.parameters(), net.parameters()):
                        pe.copy_(p)
                else:
                    d_ema = min(a.ema_decay, it / (it + 2.0))
                    for pe, p in zip(ema_net.parameters(), net.parameters()):
                        pe.lerp_(p, 1.0 - d_ema)

            dt_upd = time.time() - t_upd
            tag = "CRITIC-WARMUP" if is_warmup else f"PPO {it:2d}/{a.iters}"
            if is_warmup:
                print(
                    f"[{tag}] Samp A10={st['wins']}/{st['runs']} ({st['win_rate']:5.1f}%) AvgFlr={st['avg_floor']:5.2f} "
                    f"AvgRet={st['avg_ret']:.2f} Splits={st['pair_splits']}/{a.pairs_per_iter} EV={ev:.3f} | "
                    f"vf_loss={np.mean(vf_losses):.4f} | roll={st['roll_s']}s upd={dt_upd:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[{tag}] Samp A10={st['wins']}/{st['runs']} ({st['win_rate']:5.1f}%) AvgFlr={st['avg_floor']:5.2f} "
                    f"AvgRet={st['avg_ret']:.2f} Splits={st['pair_splits']}/{a.pairs_per_iter} EV={ev:.3f} | "
                    f"pg={np.mean(pg_losses):+.4f} vf={np.mean(vf_losses):.4f} kl_ref={np.mean(kl_refs):.4f} "
                    f"kl_step={np.mean(approx_kls):.4f} clip={100*np.mean(clip_fracs):.1f}% ent={np.mean(ents):.3f} "
                    f"{'(EARLY_STOP)' if stopped_early else ''}| roll={st['roll_s']}s upd={dt_upd:.1f}s tot={(time.time()-t_start)/60:.1f}m",
                    flush=True,
                )

            rec = {"iter": it, "warmup": is_warmup, "rollout": st, "ev": round(ev, 4)}
            if not is_warmup and a.val_runs > 0 and (it % a.eval_every == 0 or it == a.iters):
                _, vst = collect_ppo_batch(env, ema_net, val_seeds, dev, rng, greedy=True, pair_seeds=False)
                rec["val"] = vst
                print(
                    f"  >>> VAL Greedy(EMA) @{it:2d}: {vst['wins']}/{vst['runs']} ({vst['win_rate']}%) "
                    f"AvgFlr={vst['avg_floor']} ({vst['roll_s']}s)",
                    flush=True,
                )
                if vst["win_rate"] >= best_val_wr:
                    best_val_wr = vst["win_rate"]
                    meta = {"iter": it, "val": vst, "history": history, "params": br}
                    save_student(a.out, ema_net, meta=meta, fp16=False)
                    save_student(a.out_fp16, ema_net, meta=meta, fp16=True)
                    print(f"  *** SAVED BEST PPO EMA -> {Path(a.out_fp16).name} (val={best_val_wr}%) ***", flush=True)
            history.append(rec)

    # Always save final raw + final EMA for comparison
    final_meta = {"iters": a.iters, "best_val_wr": best_val_wr, "history": history, "params": br}
    final_ema = Path(a.out_fp16).with_name(Path(a.out_fp16).stem + "_ema_final.pt")
    final_raw = Path(a.out_fp16).with_name(Path(a.out_fp16).stem + "_raw_final.pt")
    save_student(final_ema, ema_net, meta=final_meta, fp16=True)
    save_student(final_raw, net, meta=final_meta, fp16=True)
    if not Path(a.out_fp16).exists():
        save_student(a.out, ema_net, meta=final_meta, fp16=False)
        save_student(a.out_fp16, ema_net, meta=final_meta, fp16=True)
    print(f"\n=== SMALL-BATCH PPO PILOT COMPLETE! ({(time.time()-t_start)/60:.1f}m) ===", flush=True)


if __name__ == "__main__":
    main()
