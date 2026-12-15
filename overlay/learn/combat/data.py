"""The combat net's samples: each round's start in the decision logs, the state a search leaf
stands in, with how its combat ended.

A sample is the first combat decision of a round, with the public record of the enemies' moves the brain had at it
(Harness's history, as the log holds it). The state is read by the simulator's code, not here (common.Encoder): its
tokens are what CombatNet feeds the net in play. Its targets: a death, or the share of max
HP still to be lost in one of BUCKETS buckets spanning [LOSS_MIN, 1) (below 0: a combat that healed), and after a win, per
potion held, whether it is gone; relative to the state, so the HP and potions it has now count in full.

Every fifth run (by run id) is held out, for early stopping and the report.

The endings are those of the policy that played, so a state is read in its line's environment (`env`: NoSL's carry its
mark, CombatTokens.EnvTokens), and a sample keeps it: SL's and NoSL's games train one net.
"""

import json
import zlib
from collections import Counter
from functools import partial

from common import HEAD, pack, runs_by_log
from workers import each

BUCKETS = 50  # buckets of the HP share lost from the state to a win
LOSS_MIN = -0.25  # the lowest bucket's bottom: a share healed
WIDTH = (1 - LOSS_MIN) / BUCKETS
POTION_GROUPS = 5  # groups of BUCKETS / POTION_GROUPS buckets in a row, each with its own chances of the potions going


def potion_group(cls: int) -> int:
    """The group of buckets a win's ending class (1 to BUCKETS) falls in, whose potion chances go with it."""
    return (cls - 1) // (BUCKETS // POTION_GROUPS)
KEEP = 1000  # one held-out round start in this many keeps its observation, for the net file's test states


def held_out(run_id: str) -> bool:
    return int(run_id, 16) % 5 == 0


def combats(path: str, encoder) -> dict[str, list[dict]]:
    """Per run, its combats in order: each round's start (its observation, the history logged with it, its environment
    and its tokens) and the run's view after the combat. A combat closes at the next macro decision, or when the round
    goes back, as Dispatcher's history does."""
    runs = {}
    starts, lines = [], []  # the round starts, each with its line of the log, for the encoder
    with open(path) as f:
        for line in f:
            m = HEAD.match(line)
            if not m:
                continue
            run, env, surface = m.groups()
            if surface == "card_choice":
                continue
            r = runs.setdefault(run, {"fights": [], "open": False})
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if surface != "combat":
                r["open"] = False
                view = e.get("run_view")
                if view is not None and r["fights"] and r["fights"][-1]["after"] is None:
                    r["fights"][-1]["after"] = view
                continue
            obs = e["obs"]
            fight = r["fights"][-1] if r["open"] else None
            if fight is None or obs["round"] < fight["starts"][-1]["obs"]["round"]:
                fight = {"starts": [], "after": None}
                r["fights"].append(fight)
                r["open"] = True
            if not fight["starts"] or fight["starts"][-1]["obs"]["round"] != obs["round"]:
                fight["starts"].append({"obs": obs, "history": e.get("history") or [], "env": env})
                starts.append(fight["starts"][-1])
                lines.append(line)
    for start, read in zip(starts, encoder.combats(lines, path), strict=True):
        start["tokens"] = read["tokens"]
    return {run: r["fights"] for run, r in runs.items()}


def potions_used(obs: dict, after: dict) -> list[int]:
    """Per potion held at this state, in slot order, whether it is gone from the first run view after the fight, each
    copy left there keeping one. A fight's actions miss a Fairy spent with none, and the last round's start a potion
    drunk after it; a potion gained later is no potion of this state."""
    left = Counter(after["potions"])
    used = []
    for p in obs["potions"]:
        if p is not None:
            used.append(0 if left[p] > 0 else 1)
            left[p] -= 1
    return used


def share(hp: int, max_hp: int) -> float:
    return hp / max(1, max_hp)


def ending(obs: dict, end: dict) -> int:
    """The class of a combat's end from a state: 0 for a death, else 1 + the bucket of the HP share lost since."""
    if end["died"]:
        return 0
    lost = share(obs["player"]["hp"], obs["player"]["max_hp"]) - share(end["hp"], end["max_hp"])
    return 1 + max(0, min(BUCKETS - 1, int((lost - LOSS_MIN) / (1 - LOSS_MIN) * BUCKETS)))


def sample(run: str, start: dict, end: dict, after: dict | None) -> dict:
    """A round's start (its observation, history and tokens, the tokens packed: common.pack); only a few held-out ones
    keep the observation and the history they were made from, which CombatNet reads again when it loads the net
    file."""
    obs = start["obs"]
    now = share(obs["player"]["hp"], obs["player"]["max_hp"])
    s = {
        "run": run,
        "tokens": pack(start["tokens"]),
        "class": ending(obs, end),
        "potion_used": [0 for p in obs["potions"] if p is not None] if end["died"] else potions_used(obs, after),
        "lost": None if end["died"] else now - share(end["hp"], end["max_hp"]),
        "share": now,
        "room": obs.get("room") or "<none>",
        "act": obs["act"],
        "encounter": obs.get("encounter") or "<none>",
        "round": obs["round"],
        "env": start["env"],
    }
    if held_out(run) and zlib.crc32(f"{run}:{obs['encounter']}:{obs['round']}:{obs['player']['hp']}".encode()) % KEEP == 0:
        s |= {"obs": obs, "history": start["history"]}
    return s


def future_targets(starts: list[dict], end: dict) -> list[list[tuple[float, float]]]:
    """Net HP loss and death after 1–3 rounds, holding the combat's terminal state fixed."""
    players = {s["obs"]["round"]: s["obs"]["player"] for s in starts}
    final_round = max(players)
    final_hp = 0 if end["died"] else end["hp"]
    labels = []
    for current, player in players.items():
        horizons = []
        for step in (1, 2, 3):
            target = current + step
            if target > final_round:
                hp, died = final_hp, float(end["died"])
            elif target in players:
                hp, died = players[target]["hp"], 0.0
            else:
                # A missing intermediate observation gives no target for this horizon.
                horizons.append((0.0, -1.0))
                continue
            horizons.append((share(player["hp"] - hp, player["max_hp"]), died))
        labels.append(horizons)
    return labels


def _enemy_hp_ratio(obs: dict) -> float:
    """Total live enemy HP divided by total enemy max HP, clamped to [0, 1]."""
    enemies = obs.get("enemies") or []
    max_hp = sum(max(1, int(e.get("max_hp") or 0)) for e in enemies)
    if max_hp <= 0:
        return 0.0
    hp = sum(max(0, int(e.get("hp") or 0)) for e in enemies)
    return max(0.0, min(1.0, hp / max_hp))


def dynamics_targets(starts: list[dict], end: dict, horizons: int = 4) -> list[list[tuple[float, float, float, float]]]:
    """Per-horizon (1..horizons) combat dynamics targets: (player_hp_loss, dead, enemy_hp_ratio, combat_over).

    Negative values mark missing/unobserved targets for masking:
    - a missing intermediate round masks all targets (dead = -1, enemy_ratio = -1, over = -1);
    - after a death, enemy_hp_ratio is unknown (-1) while hp_loss, dead=1, over=1 remain valid;
    - after a win, enemy_hp_ratio=0, dead=0, over=1.
    """
    by_round = {s["obs"]["round"]: s["obs"] for s in starts}
    final_round = max(by_round)
    final_hp = 0 if end["died"] else end["hp"]
    labels = []
    for s in starts:
        current = s["obs"]["round"]
        player = s["obs"]["player"]
        row = []
        for step in range(1, horizons + 1):
            target = current + step
            if target > final_round:
                hp_loss = share(player["hp"] - final_hp, player["max_hp"])
                dead = float(end["died"])
                enemy_ratio = -1.0 if end["died"] else 0.0
                row.append((hp_loss, dead, enemy_ratio, 1.0))
            elif target in by_round:
                t_obs = by_round[target]
                hp_loss = share(player["hp"] - t_obs["player"]["hp"], player["max_hp"])
                row.append((hp_loss, 0.0, _enemy_hp_ratio(t_obs), 0.0))
            else:
                row.append((0.0, -1.0, -1.0, -1.0))
        labels.append(row)
    return labels


def read_log(i: int, log: str, runs: dict, encoder, *, future: bool = False, dynamics_steps: int = 0) -> tuple[list[dict], int]:
    """The round starts of the I-th log of a list as samples, each keyed (i, run), and how many of its runs were
    skipped (read below)."""
    samples, skipped = [], 0
    for run, fights in combats(log, encoder).items():
        r = runs.get(run)
        if r is None or r.get("failure"):
            continue
        # a combat the run died in before its first decision (entered at 0 HP) has no round start in the log
        ends = [c for c in r["combats"] if c.get("hp") != 0]
        if len(fights) != len(ends) or any(
            b["starts"][0]["obs"]["encounter"] != f["encounter"] for b, f in zip(fights, ends, strict=True)
        ):
            skipped += 1
            continue
        for k, (fight, f) in enumerate(zip(fights, ends, strict=True)):
            end = f.get("end") or ({"died": True} if k == len(ends) - 1 and r.get("outcome") == "lost" else None)
            if end is None or (not end["died"] and fight["after"] is None):
                continue
            labels = future_targets(fight["starts"], end) if future else None
            dyn = dynamics_targets(fight["starts"], end, dynamics_steps) if dynamics_steps > 0 else None
            for j, start in enumerate(fight["starts"]):
                row = sample(run, start, end, fight["after"]) | {"key": (i, run), "ascension": int(r.get("ascension", 0))}
                if labels is not None:
                    row["future"] = labels[j]
                if dyn is not None:
                    row["dynamics"] = dyn[j]
                samples.append(row)
    return samples, skipped


def read(logs: str, records: str, encoder, workers: int = 0, *, future: bool = False, dynamics_steps: int = 0) -> tuple[list[dict], int]:
    """The round starts of the logs' combats as samples, and how many runs were skipped: those whose combats do not
    match their record's (a log cut short, a combat logged apart). The run's last combat in a lost run counts as a death
    even with no `end` in its record; a win with no run view after it is left out. WORKERS processes read the logs
    (workers.each)."""
    samples, skipped = [], 0
    pairs = ((i, log, runs) for i, (log, runs) in enumerate(runs_by_log(logs, records)))
    for got, n in each(partial(read_log, future=future, dynamics_steps=dynamics_steps), pairs, encoder, workers):
        samples += got
        skipped += n
    return samples, skipped
