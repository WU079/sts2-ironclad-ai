"""Fast parallel trajectory collector + exact Teacher logit/value labeler for AlphaDefect distillation & DAgger.

Supports two modes:
  1. Teacher rollout (greedy or temperature/epsilon exploration): teacher acts AND labels in one pass (zero extra cost).
  2. DAgger student rollout: student acts in real v0.115.0 Sts2Headless envs, while teacher labels every visited
     multi-action frame (recording exact per-candidate logits, value, and whether student disagreed with teacher).

Only stores multi-action decision frames (`num_actions >= 2`).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO115 = ROOT / "AlphaDefect-Public" / "game-v0.115.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO115 / "python"))

from sts2env import EngineError, VecEnv  # noqa: E402
from sts2rl.actor import MODE_RUN  # noqa: E402
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state, packed_meta, use_tf32, zero_new_vocab  # noqa: E402

from compact_loop_ad import load_student  # noqa: E402

VOCAB_N_LEGACY = 1873


def load_teacher(path: str | Path, device: torch.device) -> PolicyValueNet:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
    load_state(net, blob["state"], blob.get("content_names"))
    old_n, vocab_n = blob.get("vocab_n") or VOCAB_N_LEGACY, Catalog().vocab_size
    if old_n < vocab_n:
        with torch.no_grad():
            zero_new_vocab(net, old_n, vocab_n)
    net.to(device).infer_ready()
    net.fast = (device.type == "cuda")
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def load_seeds(seeds_file: str, start: int, count: int) -> list[str]:
    p = Path(seeds_file)
    if p.suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        seeds = obj["seeds"] if isinstance(obj, dict) else obj
    else:
        seeds = [l.strip() for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip() and not l.startswith("#")]
    return list(seeds[start : start + count])


@torch.no_grad()
def teacher_label_ragged(teacher: PolicyValueNet, rg: Ragged, device: torch.device, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return flat float16 candidate logits (len == rg.cand_off[-1]) and float16 values (len == len(rg))."""
    n = len(rg)
    cand_logits = np.empty(int(rg.cand_off[-1]), dtype=np.float16)
    vals = np.empty(n, dtype=np.float16)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        sub = rg.select(np.arange(s, e, dtype=np.int64))
        bt = collate_ragged(sub, attend=False)
        b = bt.to(device)
        if device.type == "cuda":
            b.update({k: (torch.from_numpy(v).to(device) if isinstance(v, np.ndarray) else v)
                      for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg, v = teacher.forward_infer(b)
        lg_cpu = lg.float().cpu().numpy()
        vals[s:e] = v.float().cpu().numpy().astype(np.float16)
        # Extract flat legal candidate logits
        for local_i in range(e - s):
            gi = s + local_i
            c0, c1 = int(rg.cand_off[gi]), int(rg.cand_off[gi + 1])
            m = c1 - c0
            row = lg_cpu[local_i, :m]
            # Shift by max for numerical precision in float16 (softmax invariant!)
            row = row - np.max(row)
            cand_logits[c0:c1] = np.clip(row, -60.0, 0.0).astype(np.float16)
    return cand_logits, vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="Path to teacher .pt checkpoint")
    ap.add_argument("--student", default="", help="Optional student .pt for DAgger rollouts")
    ap.add_argument("--eval-loops", type=int, default=4)
    ap.add_argument("--seeds-file", required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--runs", type=int, default=400)
    ap.add_argument("--asc", type=int, default=10)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature for rollout diversity (0=greedy)")
    ap.add_argument("--eps", type=float, default=0.0, help="Epsilon random legal action prob for rollout exploration")
    ap.add_argument("--max-steps-run", type=int, default=10000)
    ap.add_argument("--max-steps-fight", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, help="Output .pkl path")
    a = ap.parse_args()

    use_tf32()
    dev = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed)
    seeds = load_seeds(a.seeds_file, a.seed_start, a.runs)
    assert len(seeds) == a.runs, f"Requested {a.runs} seeds from offset {a.seed_start}, got {len(seeds)}"

    teacher = load_teacher(a.teacher, dev)
    is_dagger = bool(a.student)
    if is_dagger:
        actor_net, _ = load_student(a.student, device=dev, eval_loops=a.eval_loops)
        actor_net.fast = (dev.type == "cuda")
        print(f"[DAgger] Actor=Student({Path(a.student).name}, K={a.eval_loops}), Teacher={Path(a.teacher).name}", flush=True)
    else:
        actor_net = teacher
        print(f"[Teacher Rollout] {Path(a.teacher).name}, temp={a.temp}, eps={a.eps}", flush=True)

    task_idx = 0
    obs_buf: list = []
    # For teacher rollouts, store logits+val directly; for DAgger, store student chosen action to compare against teacher
    direct_logits: list[np.ndarray] = []
    direct_vals: list[float] = []
    dagger_student_acts: list[int] = []

    wins = 0
    done_runs = 0
    stuck_runs = 0
    floors: list[int] = []

    steps = {}
    fight0 = {}
    t_start = time.time()

    with VecEnv(a.envs) as env:
        cur_obs = {}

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
                "ascension": a.asc,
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
                if done_runs % 50 == 0 or done_runs == len(seeds):
                    dt = time.time() - t_start
                    print(
                        f"  [{done_runs:4d}/{len(seeds)}] win={wins}/{done_runs} ({100*wins/done_runs:5.1f}%) "
                        f"avg_flr={np.mean(floors):5.2f} stuck={stuck_runs} frames={len(obs_buf):,} "
                        f"({dt:.1f}s, {dt/done_runs:.2f}s/run)",
                        flush=True,
                    )
                launch(i)
                return
            steps[i] += 1
            if not o.in_combat:
                fight0[i] = steps[i]
            elif steps[i] - fight0[i] > a.max_steps_fight or steps[i] > a.max_steps_run:
                done_runs += 1
                stuck_runs += 1
                floors.append(int(o.floor))
                launch(i)
                return
            cur_obs[i] = o

        for i in range(a.envs):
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
            modes = np.full(len(ids), MODE_RUN, dtype=np.int64)
            rg_step = Ragged.from_obs(batch_obs, modes)
            bt = collate_ragged(rg_step, attend=False)
            b = bt.to(dev)
            if dev.type == "cuda":
                b.update({k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v)
                          for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})

            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg, val = actor_net.forward_infer(b)
            lg_np = lg.float().cpu().numpy()
            val_np = val.float().cpu().numpy()

            for k, (i, o) in enumerate(zip(ids, batch_obs)):
                m = o.num_actions
                row = lg_np[k, :m]
                greedy_act = int(np.argmax(row))
                if a.eps > 0 and m > 1 and rng.random() < a.eps:
                    act = int(rng.integers(0, m))
                elif a.temp > 0 and m > 1:
                    shifted = (row - np.max(row)) / a.temp
                    probs = np.exp(shifted)
                    probs = probs / probs.sum()
                    act = int(rng.choice(m, p=probs))
                else:
                    act = greedy_act

                if m >= 2:
                    obs_buf.append(o)
                    if is_dagger:
                        dagger_student_acts.append(greedy_act)
                    else:
                        shifted = row - np.max(row)
                        direct_logits.append(np.clip(shifted, -60.0, 0.0).astype(np.float16))
                        direct_vals.append(float(val_np[k]))

                env.send_step(i, act)

    print(f"Rollout complete: {len(obs_buf):,} multi-action frames from {done_runs} runs. Packing Ragged...", flush=True)
    rg_all = Ragged.from_obs(obs_buf, np.full(len(obs_buf), MODE_RUN, dtype=np.int64))
    del obs_buf

    if is_dagger:
        t_lbl = time.time()
        print("Labeling DAgger frames with Teacher on GPU...", flush=True)
        t_cand_logits, t_vals = teacher_label_ragged(teacher, rg_all, dev, batch_size=256)
        # Compute student vs teacher top-1 disagreement
        s_acts = np.asarray(dagger_student_acts, dtype=np.int32)
        disagree = np.zeros(len(rg_all), dtype=np.uint8)
        for idx in range(len(rg_all)):
            c0, c1 = int(rg_all.cand_off[idx]), int(rg_all.cand_off[idx + 1])
            t_act = int(np.argmax(t_cand_logits[c0:c1]))
            disagree[idx] = 2 if s_acts[idx] != t_act else 1
        dis_rate = float((disagree == 2).mean())
        print(f"Teacher labeling done in {time.time() - t_lbl:.1f}s | Student-Teacher Top1 disagree={100*dis_rate:.2f}%", flush=True)
        source_tag = disagree
    else:
        t_cand_logits = np.concatenate(direct_logits)
        t_vals = np.asarray(direct_vals, dtype=np.float16)
        source_tag = np.zeros(len(rg_all), dtype=np.uint8)

    assert len(t_cand_logits) == int(rg_all.cand_off[-1])
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ragged": rg_all,
        "t_cand_logits": t_cand_logits,
        "t_vals": t_vals,
        "source_tag": source_tag,  # 0=teacher rollout, 1=dagger agree, 2=dagger disagree
        "meta": {
            "runs": done_runs,
            "wins": wins,
            "win_rate": wins / max(1, done_runs),
            "avg_floor": float(np.mean(floors)) if floors else 0.0,
            "stuck": stuck_runs,
            "frames": len(rg_all),
            "is_dagger": is_dagger,
            "seeds_file": a.seeds_file,
            "seed_start": a.seed_start,
            "temp": a.temp,
            "eps": a.eps,
        },
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {out_path} ({mb:.1f} MB, {len(rg_all):,} frames)", flush=True)


if __name__ == "__main__":
    main()
