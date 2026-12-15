"""Select training seeds and label matched low-HP campfire branches."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        yield from map(json.loads, source)


def select_seeds(directory, limit):
    if limit < 1:
        raise ValueError("The seed limit must be positive")
    eligible = {}
    for first, last in ((501, 625), (626, 750), (751, 875), (876, 1000)):
        prefix = directory / f"selfplay-{first}-{last}"
        seeds = {run["run_id"]: run["seed"] for run in read_jsonl(prefix.with_name(prefix.name + "-records.jsonl"))}
        with prefix.with_name(prefix.name + "-log.jsonl").open(encoding="utf-8") as source:
            for line in source:
                if '"surface":"rest"' not in line:
                    continue
                row = json.loads(line)
                state = row["run_view"]
                run = row["run"]
                if int(run, 16) % 5 and row["chosen"] in {"rest:HEAL", "rest:SMITH"} and row["legal"] >= 2:
                    if 2 * state["hp"] < state["max_hp"]:
                        eligible[run] = seeds[run]
    selected = [eligible[run] for run in sorted(eligible)[:limit]]
    if not selected:
        raise ValueError("No eligible training seeds found")
    (directory / "rest-branch-seeds.txt").write_text("\n".join(selected) + "\n", encoding="ascii")
    print(f"Selected {len(selected)} campfire training seeds")


def load_branch(directory, choice):
    records = {row["run_id"]: row for row in read_jsonl(directory / f"rest-branch-{choice}-records.jsonl")}
    steps = defaultdict(list)
    for row in read_jsonl(directory / f"rest-branch-{choice}-log.jsonl"):
        view = row.get("run_view")
        step = (row["obs_hash"], row["chosen"], row["surface"])
        health = (view["floor"], view["hp"] / max(1, view["max_hp"])) if view else None
        steps[row["run"]].append((step, health, view if row["surface"] == "rest" else None))
    if any(row["outcome"] not in {"won", "lost"} or row["game_errors"] for row in records.values()):
        raise ValueError(f"Incomplete {choice} branch")
    if records.keys() != steps.keys():
        raise ValueError(f"Record/log mismatch in {choice} branch")
    return records, steps


def afterstate(steps, floor):
    return next((view for step, _, view in steps if step[1:] == ("leave", "rest") and view["floor"] == floor), None)


def result(record, steps, horizon):
    progress = min(record["floor"], horizon)
    health = next((point[1] for _, point, _ in steps if point is not None and point[0] >= horizon), 0.0)
    return progress, health


def collect(directory):
    heal_records, heal_steps = load_branch(directory, "heal")
    smith_records, smith_steps = load_branch(directory, "smith")
    if heal_records.keys() != smith_records.keys():
        raise ValueError("Branch seed sets differ")
    counts = Counter()
    path = directory / "rest-pairs.jsonl"
    lines = []
    for run, heal in heal_steps.items():
        smith = smith_steps[run]
        if int(run, 16) % 5 == 0:
            raise ValueError(f"Validation run {run} appeared in branch training")
        first = next((i for i, (a, b) in enumerate(zip(heal, smith)) if a[0] != b[0]), None)
        if first is None:
            if len(heal) != len(smith):
                raise ValueError(f"Run {run} ended before a common campfire decision")
            counts["no legal branch"] += 1
            continue
        heal_choice, _, start = heal[first]
        smith_choice, _, _ = smith[first]
        if heal_choice[0] != smith_choice[0] or heal_choice[1:] != ("rest:HEAL", "rest") or smith_choice[1:] != ("rest:SMITH", "rest"):
            raise ValueError(f"Run {run} diverged outside the compared campfire")
        floor = start["floor"]
        heal_after = afterstate(heal[first + 1:], floor)
        smith_after = afterstate(smith[first + 1:], floor)
        if heal_after is None or smith_after is None:
            counts["incomplete rest"] += 1
            continue
        horizon = floor + 4
        a = result(heal_records[run], heal[first + 1:], horizon)
        b = result(smith_records[run], smith[first + 1:], horizon)
        if a[0] == b[0] and abs(a[1] - b[1]) < 0.05:
            counts["tie"] += 1
            continue
        preferred = "heal" if a > b else "smith"
        better, worse = (heal_after, smith_after) if preferred == "heal" else (smith_after, heal_after)
        row = {"run": run, "seed": heal_records[run]["seed"], "floor": floor, "preferred": preferred,
               "better": better, "worse": worse}
        lines.append(json.dumps(row, separators=(",", ":")) + "\n")
        counts[preferred] += 1
    if not lines:
        raise ValueError("No informative campfire comparisons collected")
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(lines), encoding="utf-8")
    temporary.replace(path)
    print(f"{len(heal_records)} paired seeds: {dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "collect"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args()
    if args.stage == "select":
        select_seeds(args.directory, args.limit)
    else:
        collect(args.directory)
