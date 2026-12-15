"""V's samples: what was measured, never what someone judged.

Every macro decision of the decision logs (`run --log`) is a sample: its run as V reads it, and from the run records
(`run --records`, joined by run id) where the run ended: died on a floor, won, or stopped (censored). Its second head
learns the HP each of the run's next combats cost. Each run weighs the same however many decisions it has, and every
fifth run (by run id) is held out, for early stopping and the report. Every character's runs are read: one V serves
them all. A run's map moves give a second sample each, the chosen point's afterstate, with the run's own outcome: what
V reads when it values a map option, which no logged view shows.

A run is read by the simulator's code, not here (common.Encoder): its tokens and its numbers, and a map move's
afterstate, are what RunNet feeds V in play, each in its line's environment (`env`: a NoSL run carries env:NoSL).

Event options (plans/2026-11-17-0306-nosl-shared-nets.md, 3.2; plans/2026-11-18-1340-nosl-v0.md, 3.3) teach V in
NoSL what an option whose result its button does not show is worth, read with the option pending (RunNet.PendingOf), in
NoSL. NoSL's logs give two kinds of sample, apart from the decisions (`event`, and each weighs EVENT_WEIGHT of one
decision of its run, not counted among them):
- the option taken (`taken`), with the run's own outcome, as a map move's afterstate is;
- in self-play (run --event-lines), every such option of an event, played out on the node's clone as NoSL plays it to
  where the room is left (EventLines). One whose line left the room is labelled from there by a frozen V in NoSL
  (`later`, which v/bootstrap.py values: without --bootstrap these are left out); one whose run ended there died on
  that floor; one whose line started a combat, came back or ran long gives no sample.
SL's logs give none: the lines builds of 2026-11-17 logged there taught the pair both environments shared then, and
since 2026-11-18 each has its own.
"""

import functools
import json
import re

from common import HEAD, LearnError, pack, runs_by_log
from v import saves, spec
from workers import each

AUX = 6  # the next combats whose HP cost the second head learns
ACT2 = 18  # the first floor of the second act: the reach head learns whether a run gets past the first act's boss
DECISION = re.compile(r'\{"run":"\w+","decision_id":(\d+)')  # a log line's decision number in its run
EVENT_WEIGHT = 1.0  # an event option's sample, in decisions of its run
ENDS = {"left", "died", "won"}  # how a line of an event option ends that gives a sample (EventLine.Ending)


def held_out(run_id: str) -> bool:
    return int(run_id, 16) % 5 == 0


def sample(run: str, read: dict, floors: int, reached: int | None = None, kind: str = "censored") -> dict:
    """A run as V reads it (`read`: its tokens and its numbers by name, the encoder's) as a sample, its tokens packed
    (common.pack): died on floor reached, won, or lived through the floor before reached (censored); with no reach, it
    has no hazard label."""
    state = [float(read["state"][name]) for name in spec.STATE]
    start = min(max(int(read["state"]["floor"]), 0), floors - 1)
    end = start if reached is None else max(start, min(reached, floors - 1))
    return {
        "run": run,
        "tokens": pack(read["tokens"]),
        "state": state,
        "start": start,
        "end": end,
        "kind": kind,
        "next": [],
        "weight": 1.0,
        "reach": 1.0 if reached is not None and reached >= ACT2 else 0.0,
    }


def next_combats(record: dict, floor: int) -> list[float]:
    """The share of max HP each of the run's next combats after the floor cost, at most AUX of them (a death costs
    what was left)."""
    costs = []
    combats = record.get("combats", [])
    for c in combats:
        if c["floor"] <= floor or len(costs) == AUX:
            continue
        # a death inside the player's own action (a card in hand at the turn's end, a play) leaves the fight no end
        end = c.get("end") or ({"died": True} if c is combats[-1] and record.get("outcome") == "lost" else {})
        lost = c["hp"] - (0 if end.get("died") else end.get("hp", c["hp"]))
        costs.append(min(max(lost / max(c["max_hp"], 1), 0.0), 1.0))
    return costs


def macro_lines(log: str, runs: dict) -> list[tuple[str, str, str]]:
    """The lines of a log that are macro decisions of the runs given, each with its run id and environment; a line
    still being written is left out."""
    try:
        f = open(log)
    except OSError as e:
        raise LearnError(f"cannot read {log}: {e.strerror}") from e
    with f:
        heads = ((HEAD.match(line), line) for line in f)
        return [(m[1], m[2], line) for m, line in heads if m and m[1] in runs and '"run_view"' in line and line.endswith("\n")]


def read_log(i: int, log: str, runs: dict, floors: int, encoder, combat: str | None = None) -> tuple[list[dict], list[dict]]:
    """The samples of the I-th log of a list, each keyed (i, run), and the runs of its records that did not fail; with
    the combat net file COMBAT, each decision's held potions with what each saved later (`saves`, v/saves.py)."""
    runs = {k: r for k, r in runs.items() if not r.get("failure")}
    saved = saves.labels(log, runs, encoder, combat) if combat else {}
    samples = []
    lines = macro_lines(log, runs)
    for (run, env, line), read in zip(lines, encoder.runs([line for _, _, line in lines], log), strict=True):
        if read is None:
            continue
        r = runs[run]
        kind = {"won": "won", "lost": "died"}.get(r["outcome"], "censored")
        s = sample(run, read["run"], floors, r["floor"], kind)
        nxt = next_combats(r, int(read["run"]["state"]["floor"]))
        logged = json.loads(line) if held_out(run) or "event" in read else None
        if held_out(run):
            s["view"] = pack(logged["run_view"])
        more = [sample(run, read["entered"], floors, r["floor"], kind)] if "entered" in read else []
        decision = int(DECISION.match(line)[1])
        for x in [s, *more]:
            x["saves"] = saved.get((run, decision), [])
            # own: the decision's own view, which a multi-step target may start from (v/bootstrap.py)
            samples.append(x | {"key": (i, run), "floor": r["floor"], "next": nxt, "decision": decision, "own": x is s, "env": env})
        for option, answer in zip(logged.get("event", []) if logged else [], read.get("event", []), strict=True):
            for e in event_samples(run, env, option, answer, floors, r["floor"], kind):
                if held_out(run):
                    e["view"] = pack(logged["run_view"] | {"pending": option["option"]})
                samples.append(e | {"key": (i, run), "floor": r["floor"], "next": [], "decision": decision, "own": False})
    return samples, list(runs.values())


def event_samples(run: str, env: str, option: dict, answer: dict, floors: int, reached: int, kind: str) -> list[dict]:
    """An event option's samples (the module's doc), from its logged line (`option`) and the encoder's answer for it:
    the run with the option pending, in NoSL; if it was taken, labelled by the run's own outcome, and if its line was
    played out, by where the line ended. None from SL's logs."""
    if env != "NoSL":
        return []
    out = []
    if option.get("taken"):
        out.append(sample(run, answer["run"], floors, reached, kind) | {"env": "NoSL", "event": "taken", "pending": True})
    ending = answer.get("ending")
    if ending not in ENDS:
        return out
    end = answer["end"]
    if ending != "left":  # the run ended in the room
        out.append(sample(run, answer["run"], floors, int(end["state"]["floor"]), ending) | {"env": "NoSL", "event": "ended", "pending": True})
        return out
    later = sample(run, end, floors)
    out.append(sample(run, answer["run"], floors) | {
        "env": "NoSL", "event": "left", "pending": True,
        "later": {"tokens": later["tokens"], "state": later["state"], "start": later["start"]},
    })
    return out


def read_runs(
    logs: str, records: str, floors: int, encoder, workers: int = 0, combat: str | None = None, *, wins_only: bool = False
) -> tuple[list[dict], list[dict]]:
    """The logged decisions as samples, and the run records; WORKERS processes read the logs (workers.each); with the
    combat net file COMBAT, f's labels too (read_log). WINS_ONLY keeps complete wins without game errors.

    A sample keeps its tokens and state, not its view: as Python objects a view is ~54 KB, ten times those (2026-10-30:
    plan v6 generation 3's 2.16M decisions took ~117 GB a training, now 21 GB); a held-out decision keeps its view,
    packed, for the net file's test runs. As objects a sample was 14.8 KB, with its tokens packed 3.1 KB, half of that
    the held-out views' JSON, now packed too (2026-11-14, 100 runs of v9 g2)."""
    samples, runs_seen = [], []
    inputs = runs_by_log(logs, records)
    if wins_only:
        inputs = [(log, {k: r for k, r in runs.items() if r["outcome"] == "won" and not r.get("game_errors")})
                  for log, runs in inputs]
    pairs = ((i, log, runs) for i, (log, runs) in enumerate(inputs) if runs)
    for got, seen in each(functools.partial(read_log, floors=floors, combat=combat), pairs, encoder, workers):
        samples += got
        runs_seen += seen
    per_run = {}
    for s in samples:
        if "event" not in s:
            per_run[s["key"]] = per_run.get(s["key"], 0) + 1
    for s in samples:
        s["weight"] = (EVENT_WEIGHT if "event" in s else 1.0) / per_run[s["key"]]
    return samples, runs_seen
