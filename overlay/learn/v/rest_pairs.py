"""Auxiliary ranking targets from matched campfire and map rollouts."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from common import LearnError
from v import data


def read(path: str, train_runs: set[str], encoder, floors: int) -> list[dict]:
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or any(row["run"] not in train_runs for row in rows):
        raise LearnError("Rest comparisons must belong to the training split")
    views = [json.dumps({"run_view": row[side]}) for side in ("better", "worse") for row in rows]
    readings = encoder.runs(views, path)
    return [data.sample(row["run"], reading["run"], floors)
            for row, reading in zip(rows * 2, readings, strict=True)]


def read_routes(path: str, encoder, floors: int) -> tuple[list[dict], list[dict]]:
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if len({row["run"] for row in rows}) != len(rows):
        raise LearnError("Route comparisons must have distinct run ids")
    if any(row["env"] != "NoSL" or row["better_action"] == row["worse_action"] for row in rows):
        raise LearnError("Route comparisons need two distinct map moves in NoSL")

    def encode(part):
        views = [json.dumps({"env": row["env"], "surface": "map", "run_view": row["state"], "chosen": row[side]})
                 for side in ("better_action", "worse_action") for row in part]
        readings = encoder.runs(views, path)
        if any(not reading or "entered" not in reading for reading in readings):
            raise LearnError("Could not encode a route comparison's entered state")
        return [data.sample(row["run"], reading["entered"], floors)
                for row, reading in zip(part * 2, readings, strict=True)]

    train = [row for row in rows if not data.held_out(row["run"])]
    held = [row for row in rows if data.held_out(row["run"])]
    if not train or not held:
        raise LearnError("Route comparisons need both training and held-out seeds")
    return encode(train), encode(held)


def margins(model, batch):
    logits = model(*batch.inputs())
    floors = torch.arange(logits.shape[1], device=logits.device)
    visible_future = floors >= batch.start[:, None]
    values = (F.logsigmoid(-logits) * visible_future).sum(1)
    better, worse = values.chunk(2)
    return better - worse


def loss(model, batch):
    return F.softplus(-margins(model, batch)).mean()
