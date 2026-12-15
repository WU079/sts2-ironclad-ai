"""Select map forks from self-play logs and label the two verified rollouts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            yield json.loads(line)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def fork(entry):
    if entry["surface"] != "map" or entry["legal"] < 2:
        return None
    state = entry["run_view"]
    if state["act"] > 1 or not state["map"]["visited"]:
        return None
    points = {(p["col"], p["row"]): p for p in state["map"]["points"]}
    arrived = state["map"]["visited"][-1]
    children = points[arrived["col"], arrived["row"]]["next"]
    kinds = {f"map:{p['col']},{p['row']}": points[p["col"], p["row"]]["type"] for p in children}
    chosen = entry["chosen"]
    if chosen not in kinds:
        return None
    original = kinds[chosen]
    alternatives = [a for a, kind in kinds.items() if kind != original]
    if not alternatives:
        return None

    def priority(action):
        rooms = {original, kinds[action]}
        return len(rooms & {"Elite", "RestSite"})

    alternative = max(alternatives, key=priority)
    return {
        "run": entry["run"], "obs_hash": entry["obs_hash"], "floor": state["floor"], "act": state["act"],
        "chosen": chosen, "alternative": alternative, "rooms": [original, kinds[alternative]],
        "priority": priority(alternative),
    }


def select(directory, output, source):
    selected = {}
    for prefix in source:
        records = {r["run_id"]: r for r in rows(directory / f"{prefix}-records.jsonl")
                   if r["outcome"] in {"won", "lost"} and not r["game_errors"]}
        for entry in rows(directory / f"{prefix}-log.jsonl"):
            if entry["run"] not in records:
                continue
            pair = fork(entry)
            if pair is None:
                continue
            run = pair["run"]
            if run not in selected or rank(pair) < rank(selected[run]):
                selected[run] = pair | {"seed": records[run]["seed"]}
    pairs = []
    for held_out, count in ((False, 80), (True, 20)):
        pool = [p for p in selected.values() if (int(p["run"], 16) % 5 == 0) == held_out]
        if len(pool) < count:
            raise ValueError(f"Need {count} eligible forks in holdout={held_out}, found {len(pool)}")
        pairs.extend(sorted(pool, key=rank)[:count])
    if len({p["seed"] for p in pairs}) != len(pairs):
        raise ValueError("Route pairs must have distinct seeds")
    output.mkdir()
    write_json(output / "forks.json", pairs)
    (output / "seeds.txt").write_text("\n".join(p["seed"] for p in pairs) + "\n", encoding="ascii")
    for arm in ("chosen", "alternative"):
        write_json(output / f"{arm}.json", {
            p["run"]: {"obs_hash": p["obs_hash"], "action": p[arm]} for p in pairs
        })
    print(dict(Counter(pair["act"] + 1 for pair in pairs)))


def rank(pair):
    return (-pair["act"], -pair["priority"], pair["floor"], pair["run"])


def load(output, arm):
    records = {}
    logs = defaultdict(list)
    for file in sorted(output.glob(f"{arm}-*-records.jsonl")):
        for row in rows(file):
            run = row["run_id"]
            if run in records or row["outcome"] not in {"won", "lost"} or row["game_errors"]:
                raise ValueError(f"Invalid branch in {file}: {run}")
            records[run] = row
        log = file.with_name(file.name.removesuffix("-records.jsonl") + "-log.jsonl")
        for row in rows(log):
            logs[row["run"]].append(row)
    return records, logs


def signature(step):
    return (step["surface"], step["obs_hash"], step["chosen"])


def score(record):
    bosses = [c for c in record["combats"] if c["room"] == "Boss"]
    cleared = sum((c.get("end") or {}).get("died") is False for c in bosses)
    return (record["outcome"] == "won", cleared, record["floor"])


def health_at(log, horizon):
    for step in log:
        view = step.get("run_view")
        if view and view["floor"] >= horizon:
            return view["hp"] / max(1, view["max_hp"])
    return 0.0


def collect(output):
    pairs = json.loads((output / "forks.json").read_bytes())
    chosen, chosen_logs = load(output, "chosen")
    alternative, alternative_logs = load(output, "alternative")
    runs = {p["run"] for p in pairs}
    if len(runs) != 100 or not (runs == chosen.keys() == alternative.keys() == chosen_logs.keys() == alternative_logs.keys()):
        raise ValueError("Expected 100 complete matched branches")
    counts = Counter()
    labeled = []
    for pair in pairs:
        run = pair["run"]
        a, b = chosen_logs[run], alternative_logs[run]
        old, new = chosen[run], alternative[run]
        if old["seed"] != pair["seed"] or new["seed"] != pair["seed"] or old["config"] != new["config"]:
            raise ValueError(f"Unmatched config or seed for {run}")
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if signature(x) != signature(y)), None)
        if i is None or signature(a[i]) != ("map", pair["obs_hash"], pair["chosen"]) or signature(b[i]) != ("map", pair["obs_hash"], pair["alternative"]) or a[i]["run_view"] != b[i]["run_view"]:
            raise ValueError(f"Unexpected divergence for {run}")
        results = [score(old), score(new)]
        if results[0] == results[1]:
            hp_a, hp_b = (health_at(log[i + 1:], pair["floor"] + 4) for log in (a, b))
            if abs(hp_a - hp_b) < 0.05:
                counts["tie"] += 1
                continue
            winner = int(hp_b > hp_a)
        else:
            winner = int(results[1] > results[0])
        actions = [pair["chosen"], pair["alternative"]]
        counts[("chosen", "alternative")[winner]] += 1
        labeled.append({"run": run, "seed": pair["seed"], "env": a[i]["env"], "state": a[i]["run_view"],
                        "better_action": actions[winner], "worse_action": actions[1 - winner]})
    (output / "route-pairs.jsonl").write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in labeled), encoding="utf-8")
    summary = {"runs": 2 * len(pairs), "pairs": len(pairs), "labels": dict(counts),
               "by_act": dict(Counter(p["act"] + 1 for p in pairs)),
               "train_labels": sum(int(p["run"], 16) % 5 != 0 for p in labeled),
               "held_out_labels": sum(int(p["run"], 16) % 5 == 0 for p in labeled),
               "mean_floors": [sum(r["floor"] for r in arm.values()) / len(pairs) for arm in (chosen, alternative)]}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "collect"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--directory", type=Path, default=Path("runs/a0-ironclad"))
    parser.add_argument("--source", nargs="+", default=[f"selfplay-balanced-30mb-r1-{i}" for i in range(3)])
    args = parser.parse_args()
    if args.stage == "select":
        select(args.directory, args.output, args.source)
    else:
        collect(args.output)
