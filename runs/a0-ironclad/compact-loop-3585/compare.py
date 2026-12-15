"""Summarize reproduced 128-seed records in runs/a0-ironclad/compact-loop-3585."""
import glob
import json
import math
from pathlib import Path

DIR = Path(__file__).resolve().parent


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_tag(tag: str) -> dict[str, dict]:
    by_seed = {}
    for p in sorted(glob.glob(str(DIR / f"{tag}-[0-9]-records.jsonl"))):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                by_seed[r["seed"]] = r
    return by_seed


order = ["incumbent", "c3585", "c3585_f3585", "trio", "trio_noheur"]
data = {t: load_tag(t) for t in order if glob.glob(str(DIR / f"{t}-[0-9]-records.jsonl"))}
if not data:
    raise SystemExit("No *-records.jsonl found. Run run.ps1 first.")

print(f"{'Tag':14s} | {'N':>3s} | {'Wins':>13s} | {'AvgFlr':>6s} | {'Act1 Boss':>11s} | {'Act2 Boss':>11s} | {'Act3 Boss':>11s} | {'Fail':>4s} | {'Mean s':>6s}")
print("-" * 102)
for t, rows_d in data.items():
    rows = list(rows_d.values())
    n = len(rows)
    wins = sum(1 for r in rows if r["outcome"] == "won")
    fails = sum(1 for r in rows if r.get("failure") or r.get("outcome") == "failed")
    ok_rows = [r for r in rows if not (r.get("failure") or r.get("outcome") == "failed")]
    avg_flr = sum(r["floor"] for r in rows) / max(1, n)
    mean_s = sum(r["elapsed_ms"] for r in ok_rows) / max(1, len(ok_rows)) / 1000.0
    boss = []
    for act in (0, 1, 2):
        reached = won = 0
        for r in rows:
            bs = [c for c in r.get("combats", []) if c.get("room") == "Boss" and c.get("act") == act]
            if bs:
                reached += 1
                if bs[-1].get("end") and not bs[-1]["end"].get("died", True):
                    won += 1
        boss.append(f"{won:3d}/{reached:<3d}({won/max(1,reached)*100:2.0f}%)")
    print(f"{t:14s} | {n:3d} | {wins:3d}/{n:<3d}({wins/max(1,n)*100:4.1f}%) | {avg_flr:6.2f} | {boss[0]:>11s} | {boss[1]:>11s} | {boss[2]:>11s} | {fails:4d} | {mean_s:6.2f}")

if "incumbent" in data:
    print("\n=== Paired McNemar vs incumbent ===")
    for t in order:
        if t == "incumbent" or t not in data:
            continue
        seeds = sorted(set(data["incumbent"]) & set(data[t]))
        both = gained = lost = 0
        for s in seeds:
            wa = data["incumbent"][s]["outcome"] == "won"
            wb = data[t][s]["outcome"] == "won"
            if wa and wb: both += 1
            elif wb and not wa: gained += 1
            elif wa and not wb: lost += 1
        p = exact_mcnemar_p(gained, lost)
        print(f"  incumbent -> {t:12s}: ret={both:2d}, +{gained:2d}/-{lost:2d} (net {gained-lost:+3d}), p={p:.4f}")
