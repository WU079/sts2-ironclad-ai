"""Exact paired A10 NoSL evaluator for CompactLoopADNet v1/v2 (K=3, K=4+Feedback, or Dynamic Loop)."""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO115 = ROOT / "AlphaDefect-Public" / "game-v0.115.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO115 / "python"))

from sts2rl.actor import MODE_RUN  # noqa: E402
from sts2rl.evaluator import play, run_pos  # noqa: E402
from sts2rl.features import collate_ragged  # noqa: E402
from sts2rl.model import packed_meta  # noqa: E402

from compact_loop_ad import load_student  # noqa: E402


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return 100 * (center - half), 100 * (center + half)


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


class PackedStudentWrapper(torch.nn.Module):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def from_ragged(self, rg, device):
        bt = collate_ragged(rg, attend=False)
        b = bt.to(device)
        if device.type == "cuda":
            b.update({k: (torch.from_numpy(v).to(device) if isinstance(v, np.ndarray) else v)
                      for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
        return self.net(b)


def load_seeds(seeds_file: str, start: int, count: int) -> list[str]:
    p = Path(seeds_file)
    if p.suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        seeds = obj["seeds"] if isinstance(obj, dict) else obj
    else:
        seeds = [l.strip() for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip() and not l.startswith("#")]
    return list(seeds[start : start + count])


def load_jsonl_by_seed(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            r = json.loads(line)
            if "seed" in r:
                out[r["seed"]] = r
    return out


def stage_loss_breakdown(rows: list[dict]) -> dict[str, int]:
    cnt = collections.Counter()
    for r in rows:
        if r["win"]:
            continue
        act, flr_in_act, boss = r["pos"]
        if boss > 0:
            cnt[f"Act{act+1}:Boss#{boss}"] += 1
        elif act == 0 and flr_in_act >= 17:
            cnt["Act1:Boss"] += 1
        elif act == 1 and flr_in_act >= 16:
            cnt["Act2:Boss"] += 1
        elif act == 2 and flr_in_act == 15:
            cnt["Act3:Boss#1"] += 1
        elif act == 2 and flr_in_act >= 16:
            cnt["Act3:Boss#2"] += 1
        else:
            cnt[f"Act{act+1}:PreBoss"] += 1
    return dict(sorted(cnt.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-loops", type=int, default=4)
    ap.add_argument("--dynamic-loop", action="store_true")
    ap.add_argument("--dyn-mode", choices=("rule", "learned"), default="rule")
    ap.add_argument("--dyn-ent-thr", type=float, default=0.35)
    ap.add_argument("--dyn-margin-thr", type=float, default=0.60)
    ap.add_argument("--dyn-vdelta-thr", type=float, default=0.15)
    ap.add_argument("--dyn-esc-thr", type=float, default=0.35)
    ap.add_argument("--seeds-file", required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--asc", type=int, default=10)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-jsonl", default="")
    a = ap.parse_args()

    dev = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    net, _ = load_student(
        a.ckpt,
        device=dev,
        eval_loops=a.eval_loops,
        dynamic_loop=a.dynamic_loop,
        dyn_mode=a.dyn_mode,
        dyn_ent_thr=a.dyn_ent_thr,
        dyn_margin_thr=a.dyn_margin_thr,
        dyn_vdelta_thr=a.dyn_vdelta_thr,
        dyn_esc_thr=a.dyn_esc_thr,
    )
    net.fast = (dev.type == "cuda")
    net.reset_dyn_stats()
    br = net.param_breakdown()
    mode_desc = (
        f"DYNAMIC({a.dyn_mode}: H>{a.dyn_ent_thr}/m<{a.dyn_margin_thr}/dv>{a.dyn_vdelta_thr}"
        if a.dynamic_loop and a.dyn_mode == "rule"
        else f"DYNAMIC(learned thr={a.dyn_esc_thr})"
        if a.dynamic_loop
        else f"FIXED K={a.eval_loops}"
    )
    print(
        f"Evaluating {Path(a.ckpt).name} | params={br['total']:,} ({br['total']*2/1024/1024:.2f} MiB FP16) | "
        f"{mode_desc} | cand_feedback={net.cfg.cand_feedback} | device={dev}",
        flush=True,
    )

    seeds = load_seeds(a.seeds_file, a.seed_start, a.runs)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "runs.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    tasks = [
        (
            {
                "mode": "run",
                "character": "IRONCLAD",
                "ascension": a.asc,
                "seed": sd,
                "obs_format": 28,
                "route_summary": True,
                "loop_cut": True,
                "stall_turns": 20,
                "snapshots": False,
                "tag": idx,
            },
            MODE_RUN,
            "run",
        )
        for idx, sd in enumerate(seeds)
    ]
    it = iter(tasks)
    lock = threading.Lock()
    results: list[dict] = []
    t0 = time.time()

    def next_task():
        with lock:
            return next(it, None)

    def on_result(r: dict):
        tag = r.get("tag")
        sd = seeds[tag] if isinstance(tag, int) else ""
        row = {"asc": a.asc, "seed": sd, "eval_loops": a.eval_loops, "dynamic": a.dynamic_loop,
               "pos": run_pos(r), **{k: v for k, v in r.items() if k not in ("kind", "tag")}}
        with lock:
            results.append(row)
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n = len(results)
            if n % 25 == 0 or n == len(seeds):
                w = sum(1 for x in results if x["win"])
                fl = np.mean([x["floor"] for x in results])
                dt = time.time() - t0
                extra = ""
                if a.dynamic_loop and net.dyn_stats["multi_steps"] > 0:
                    ep = 100.0 * net.dyn_stats["escalated_steps"] / net.dyn_stats["multi_steps"]
                    extra = f" esc4={ep:.1f}%"
                print(f"  [{n:3d}/{len(seeds)}] win={w}/{n} ({100*w/n:5.1f}%) avg_flr={fl:5.2f}{extra} ({dt:.1f}s, {dt/n:.2f}s/run)", flush=True)

    stop = threading.Event()
    caps = {"run": 20000, "fight": 1000}
    wrapper = PackedStudentWrapper(net)
    play(wrapper, dev, next_task, a.envs, stop, None, caps, str(out_dir / "loops.txt"), 0, on_result=on_result, time_cap=600.0)

    n = len(results)
    w = sum(1 for x in results if x["win"])
    stuck = sum(1 for x in results if x.get("stuck"))
    fl = float(np.mean([x["floor"] for x in results]))
    a2 = 100.0 * np.mean([x["act"] >= 1 or x["win"] for x in results])
    a3 = 100.0 * np.mean([x["act"] >= 2 or x["win"] for x in results])
    lo, hi = wilson(w, n)
    dt = time.time() - t0
    losses_by_stage = stage_loss_breakdown(results)
    print(f"\n=== FINAL RESULT ({Path(a.ckpt).name} | {mode_desc}) ===", flush=True)
    print(
        f"A{a.asc} NoSL Greedy (0 search): {w}/{n} = {100*w/n:.1f}% (95% Wilson {lo:.1f}%-{hi:.1f}%) | "
        f"AvgFlr={fl:.2f} | Act2={a2:.1f}% | Act3={a3:.1f}% | Stuck={stuck} | {dt:.1f}s ({dt/n:.2f}s/run)",
        flush=True,
    )
    print(f"  Deaths by stage: {losses_by_stage}", flush=True)
    dyn_info = None
    if a.dynamic_loop:
        tot = max(1, net.dyn_stats["total_steps"])
        mul = max(1, net.dyn_stats["multi_steps"])
        esc = net.dyn_stats["escalated_steps"]
        dyn_info = {
            **net.dyn_stats,
            "escalated_pct_all": round(100.0 * esc / tot, 2),
            "escalated_pct_multi": round(100.0 * esc / mul, 2),
            "avg_eff_layers_all": round(6.0 + 2.0 * esc / tot, 3),
        }
        print(f"  Dynamic Loop stats: {dyn_info}", flush=True)

    summary = {
        "ckpt": str(a.ckpt),
        "params": br["total"],
        "mode": mode_desc,
        "cand_feedback": net.cfg.cand_feedback,
        "runs": n,
        "wins": w,
        "win_rate": round(100 * w / n, 2),
        "wilson95": [round(lo, 2), round(hi, 2)],
        "avg_floor": round(fl, 2),
        "reach_act2": round(float(a2), 2),
        "reach_act3": round(float(a3), 2),
        "stuck": stuck,
        "deaths_by_stage": losses_by_stage,
        "dyn_stats": dyn_info,
        "elapsed_s": round(dt, 1),
        "s_per_run": round(dt / n, 3),
    }

    if a.teacher_jsonl and Path(a.teacher_jsonl).exists():
        t_map = load_jsonl_by_seed(Path(a.teacher_jsonl))
        s_map = {r["seed"]: r for r in results}
        common = [sd for sd in seeds if sd in t_map and sd in s_map]
        tw = sum(1 for sd in common if t_map[sd]["win"])
        sw = sum(1 for sd in common if s_map[sd]["win"])
        both_w = sum(1 for sd in common if t_map[sd]["win"] and s_map[sd]["win"])
        t_only = sum(1 for sd in common if t_map[sd]["win"] and not s_map[sd]["win"])
        s_only = sum(1 for sd in common if not t_map[sd]["win"] and s_map[sd]["win"])
        both_l = sum(1 for sd in common if not t_map[sd]["win"] and not s_map[sd]["win"])
        pval = exact_mcnemar(t_only, s_only)
        t_fl = float(np.mean([t_map[sd]["floor"] for sd in common]))
        print(f"=== PAIRED COMPARISON vs Teacher ({len(common)} common seeds) ===", flush=True)
        print(f"  Teacher (78.4MB, 19.58M): {tw}/{len(common)} ({100*tw/len(common):.1f}%), AvgFlr={t_fl:.2f}", flush=True)
        print(f"  Student ({mode_desc}, {br['total']/1e6:.2f}M): {sw}/{len(common)} ({100*sw/len(common):.1f}%), AvgFlr={fl:.2f}", flush=True)
        print(f"  Paired 2x2: BothWin={both_w}, TeacherOnly={t_only}, StudentOnly={s_only}, BothLose={both_l} | McNemar p={pval:.4f}", flush=True)
        summary["paired_vs_teacher"] = {
            "common": len(common),
            "teacher_wins": tw,
            "student_wins": sw,
            "both_win": both_w,
            "teacher_only": t_only,
            "student_only": s_only,
            "both_lose": both_l,
            "mcnemar_p": round(pval, 4),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
