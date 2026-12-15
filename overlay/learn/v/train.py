"""Train V from self-play, and write its net file for `run --value`.

The samples are v/data.py's: the logged macro decisions of every character with where their runs ended and the next
combats' HP costs. The loss is the hazards' cross-entropy plus the second head's squared errors; early stopping on the
held-out runs weighs them the same way. A run is valued by its chance to win, the chance to survive every floor; the
report gives the Brier score of that chance on the held-out decisions against whether their runs were won
(`brier_held_out`, and `brier_held_out_floor_only` for the training runs' hazards whatever the state), and of the
held-out decisions that hold a potion, the share V values higher with one potion gone (`potion_below_empty`,
v/potions.py).

--init goes on from a net file instead of from scratch: its state scaling and weights, read back from its ONNX (the
second head, not in the file, starts anew). The report then also gives the file's own held-out loss and Brier score
(`init_held_out_loss`, `init_brier_held_out`), on the same held-out decisions.
With --init-checkpoint, take both heads' weights from the matching .pt file and keep the net file's state scaling.
The per-epoch .pt files store model weights, so the optimizer starts fresh.

--teacher-list adds completed teacher wins. --teacher-weight multiplies their value and combat-cost loss weights
on the training split. The held-out samples keep the regular per-run weighting.

--bootstrap FA.json,FB.json --horizon N trains on multi-step targets (v/bootstrap.py): a training decision keeps what
happened over the next N floors and from there on is labelled with the hazards of a frozen V that never saw its run,
FA trained on fold A of the training runs alone and FB on fold B (`--fold A`, `--fold B`); the held-out decisions keep
their real outcomes, so the report and early stopping are on the same labels as without.

Event options (v/data.py) train with the rest; an SL line's that left the room is labelled by the frozen V's, so only
with --bootstrap. Their held-out samples are not in the held-out loss, which stays on real outcomes: the report gives
theirs apart (`held_out_event_loss`, labelled by both frozen V's, neither of which saw those runs), with how many of
each kind there were (`event_samples`), and the held-out loss of SL's and NoSL's decisions apart
(`held_out_loss_by_env`).

The net's sizes and the training's settings are fixed below: an experiment changes them here, and only a result keeps
the change.

A run is read by the simulator's code (common.Encoder): --encoder is how to start it, the simulator's `encode` at
the commit that will play the net (`"~/sts2/sim-REV.sh encode"`), or the program src/Sts2Ai.Encode.

    uv run python -m v.train --list PREFIX --name NAME --encoder "SIM encode" [--init ../weights/all/CHAMPION.json]
"""

import functools
import json
import math
import random
import warnings
from typing import Annotated

import typer
from loguru import logger

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch  # noqa: E402

import common  # noqa: E402
import game_ids  # noqa: E402
from common import LearnError  # noqa: E402
from v import bootstrap, data, export, potions, rest_pairs, spec  # noqa: E402
from v.net import Batch, Net, aux_loss, hazard_loss, win_chance  # noqa: E402
from weights import out_path  # noqa: E402
from workers import built  # noqa: E402

script = common.app()

FLOORS = 64  # the hazard head's floors, from floor 0
EPOCHS, PATIENCE = 40, 3  # at most, and without a better held-out loss before stopping
BATCH = 256  # decisions per step
LR, WEIGHT_DECAY = 3e-5, 1e-4
AUX_WEIGHT = 3.0  # the second head's squared errors, per decision
REACH_WEIGHT = 0.2  # the reach head's cross-entropy, per decision: whether the run gets past the first act's boss
REST_PAIR_WEIGHT = 0.1
REST_PAIR_INTERVAL = 16
ROUTE_PAIR_WEIGHT = 0.1


@script.command(help=__doc__)
def main(
    list_: Annotated[str, typer.Option("--list", help="the list pair PREFIX-logs.txt and PREFIX-recs.txt")],
    name: Annotated[str, typer.Option(help="the net's name, as the champion will show it")],
    encoder: Annotated[str, typer.Option(help="how to start the encoder that reads the runs: \"SIM encode\"")],
    out: Annotated[str | None, typer.Option(help="where the file goes (default: weights/all/NAME.json)")] = None,
    init: Annotated[
        str | None,
        typer.Option(
            help="a net file to go on from: its state scaling and weights (the second head anew)"
        ),
    ] = None,
    seed: int = 0,
    workers: Annotated[int, typer.Option(help="processes that read the logs, threads that build the batches (0: this one)")] = 8,
    fold: Annotated[str | None, typer.Option(help="train on one fold of the training runs alone: A or B")] = None,
    frozen: Annotated[
        str | None,
        typer.Option("--bootstrap", help="the frozen V's of folds A and B, FA.json,FB.json, for multi-step targets"),
    ] = None,
    horizon: Annotated[int, typer.Option(help="with --bootstrap: the floors labelled with what happened")] = 0,
    max_epochs: Annotated[int, typer.Option(help="epochs at most (patience may stop it sooner)")] = EPOCHS,
    rest_pairs_path: Annotated[str | None, typer.Option("--rest-pairs", help="matched campfire comparisons from training seeds")] = None,
    route_pairs_path: Annotated[str | None, typer.Option("--route-pairs", help="matched map moves, split by run id")] = None,
    route_weight: Annotated[float, typer.Option("--route-weight", help="weight of the route loss in training and of the held-out one in selection")] = ROUTE_PAIR_WEIGHT,
    init_checkpoint: Annotated[
        str | None,
        typer.Option(help="matching .pt checkpoint for --init, including the second head"),
    ] = None,
    teacher_list: Annotated[str | None, typer.Option(help="separate list prefix with teacher run logs and records")] = None,
    teacher_weight: Annotated[float, typer.Option(help="weight multiplier on training decisions from teacher wins")] = 1.0,
    learning_rate: Annotated[float, typer.Option("--lr", help="AdamW learning rate")] = LR,
) -> None:
    if fold is not None and fold not in bootstrap.FOLDS:
        raise LearnError(f"--fold is one of {', '.join(bootstrap.FOLDS)}, not {fold}")
    if (frozen is None) != (horizon == 0) or horizon < 0:
        raise LearnError("--bootstrap and --horizon (at least 1) go together")
    if init_checkpoint and not init:
        raise LearnError("--init-checkpoint requires the matching --init net file")
    if not math.isfinite(teacher_weight) or teacher_weight <= 0 or (teacher_weight != 1 and not teacher_list):
        raise LearnError("--teacher-weight must be positive and needs --teacher-list when different from 1")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise LearnError("--lr must be positive")
    out_file = out_path(name, out)
    start = export.read(init) if init else None
    torch.manual_seed(seed)
    random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logs, records = common.train_lists(list_)
    reader = common.Encoder(encoder)
    if missing := [name for name in spec.STATE if name not in reader.hello["state"]]:
        raise LearnError(f"the encoder knows no {', '.join(missing)} of a run: is it this code's commit?")
    samples, runs = data.read_runs(logs, records, FLOORS, reader, workers)
    teacher_ids = set()
    if teacher_list:
        teacher_logs, teacher_records = common.train_lists(teacher_list)
        teacher_samples, teacher_runs = data.read_runs(teacher_logs, teacher_records, FLOORS, reader, workers, wins_only=True)
        teacher_ids = {r["run_id"] for r in teacher_runs}
        if len(teacher_ids) != len(teacher_runs) or teacher_ids.intersection(r["run_id"] for r in runs):
            raise LearnError("Teacher wins must have distinct seeds and must be separate from the base runs")
        if not teacher_samples:
            raise LearnError("Teacher list contains no usable decisions from completed wins")
        samples.extend(teacher_samples)
        runs.extend(teacher_runs)
    paired = rest_pairs.read(rest_pairs_path, {s["run"] for s in samples if not data.held_out(s["run"])}, reader, FLOORS) if rest_pairs_path else []
    routes, route_held = rest_pairs.read_routes(route_pairs_path, reader, FLOORS) if route_pairs_path else ([], [])
    reader.close()
    if not frozen and (left := sum(1 for s in samples if "later" in s)):
        logger.info("{} event options whose lines left the room are left out: their labels need --bootstrap", left)
        samples = [s for s in samples if "later" not in s]
    event_kinds = {k: sum(1 for s in samples if s.get("event") == k) for k in ("taken", "left", "ended")}
    train = [s for s in samples if not data.held_out(s["run"]) and fold in (None, bootstrap.fold(s["run"]))]
    test = [s for s in samples if data.held_out(s["run"]) and "event" not in s]
    test_events = [s for s in samples if data.held_out(s["run"]) and "event" in s]
    if not train or not test:
        raise LearnError(f"{len(train)} train and {len(test)} held-out samples: too few runs")
    if teacher_list:
        teacher_train = [s for s in train if s["run"] in teacher_ids]
        if not teacher_train:
            raise LearnError("No teacher decisions in the selected training split")
        for s in teacher_train:
            s["weight"] *= teacher_weight
        teacher_share = sum(s["weight"] for s in teacher_train) / sum(s["weight"] for s in train)
        logger.info("{} teacher decisions in training ({:.1%} of decision weight)", len(teacher_train), teacher_share)
    logger.info(
        "{} decisions of {} runs ({} held out)",
        len(samples),
        len({s["key"] for s in samples}),
        len({s["key"] for s in test}),
    )

    # Going on from a net keeps its state scaling; every net's tables are the game's.
    tables = game_ids.macro_tables()
    if start and start["vocab"] != tables:
        raise LearnError(f"{init} holds other tables than learn/game_ids.json's")
    if start and start["state"]["names"] != spec.STATE:
        raise LearnError(f"{init} reads the state {start['state']['names']}, not v/spec.py's {spec.STATE}")
    index = {t: {i: k for k, i in enumerate(ids)} for t, ids in tables.items()}
    if start:
        mean = torch.tensor(start["state"]["mean"], dtype=torch.float64)
        std = torch.tensor(start["state"]["std"], dtype=torch.float64)
    else:
        x = torch.tensor([s["state"] for s in train], dtype=torch.float64)
        w = torch.tensor([s["weight"] for s in train], dtype=torch.float64)
        mean = (w[:, None] * x).sum(0) / w.sum()
        std = ((w[:, None] * (x - mean) ** 2).sum(0) / w.sum()).sqrt()
        std = torch.where(std > 1e-9, std, torch.ones_like(std))

    def make(part):
        return Batch(part, index, mean, std, FLOORS, device)

    rest_batch = make(paired) if paired else None
    if rest_batch is not None:
        logger.info("{} paired campfire comparisons", len(paired) // 2)
    route_batch = make(routes) if routes else None
    route_test = make(route_held) if route_held else None
    if route_batch is not None:
        logger.info("{} training and {} held-out route comparisons", len(routes) // 2, len(route_held) // 2)

    build = functools.partial(Batch, index=index, mean=mean, std=std, floors=FLOORS, device="cpu")

    def batches(part, shuffle):
        order = random.sample(range(len(part)), len(part)) if shuffle else list(range(len(part)))
        parts = ([part[k] for k in order[i : i + BATCH]] for i in range(0, len(order), BATCH))
        yield from built(build, parts, device, workers)

    # The held-out batches are built again at each look rather than kept: on a list of 125,000 runs they outgrow a 16 G
    # GPU. Built in order, with no draw, so each look sees the same batches.
    test_weight = sum(s["weight"] for s in test)

    # Baseline: per floor, the hazard the training runs show, whatever the state.
    alive, deaths = torch.zeros(FLOORS, dtype=torch.float64), torch.zeros(FLOORS, dtype=torch.float64)
    for b in batches(train, False):
        m, wt = b.label_mask.double().cpu(), b.weight.double().cpu()[:, None]
        alive, deaths = alive + (m * wt).sum(0), deaths + (b.target.double().cpu() * m * wt).sum(0)
    base_hazard = ((deaths + 0.5) / (alive + 1)).clamp(1e-4, 1 - 1e-4)
    base_logits = torch.log(base_hazard / (1 - base_hazard)).float().to(device)

    # Multi-step targets, after the baseline, which stays on what happened.
    boot = None
    if frozen:
        with torch.random.fork_rng(devices=[]):  # the frozen V's leave the training's own draws as they were
            nets = bootstrap.frozen([export.read(p) for p in frozen.split(",")], tables, FLOORS, device)
        got = bootstrap.attach(train, horizon, nets, index, FLOORS, BATCH, device, workers)
        boot = {"nets": {f: nets[f][0]["name"] for f in sorted(nets)}, "horizon": horizon, "share": got / len(train)}
        logger.info("{} of {} training decisions labelled {} floors on by {}", got, len(train), horizon, boot["nets"])
        lines = bootstrap.attach_events(train + test_events, nets, index, FLOORS, BATCH, device, workers)
        logger.info("{} event options labelled where their lines left the room", lines)
    event_batches = list(batches(test_events, False))
    event_weight = sum(s["weight"] for s in test_events)

    def event_loss(model):
        """The held-out event options' loss, by their own labels."""
        if not event_batches:
            return None
        with torch.no_grad():
            return sum(float((hazard_loss(model(*b.inputs()), b) * b.weight).sum()) for b in event_batches) / event_weight

    def by_env(model):
        """The held-out loss of SL's decisions and of NoSL's apart."""
        out = {}
        for env in ("SL", "NoSL"):
            mine = [s for s in test if s.get("env", "SL") == env]
            if mine:
                with torch.no_grad():
                    total = sum(float((hazard_loss(model(*b.inputs()), b) * b.weight).sum()) for b in batches(mine, False))
                out[env] = total / sum(s["weight"] for s in mine)
        return out

    def evaluate(model):
        total, aux_total, wins = 0.0, 0.0, []
        with torch.no_grad():
            for b in batches(test, False):
                if model:
                    logits, aux = model.both(*b.inputs())
                    aux_total += float((aux_loss(aux, b) * b.weight).sum())
                else:
                    logits = base_logits.expand(len(b.weight), -1)
                total += float((hazard_loss(logits, b) * b.weight).sum())
                wins.append(win_chance(torch.sigmoid(logits), b.start))
        return total / test_weight, aux_total / test_weight, torch.cat(wins)

    def route_metrics(model):
        with torch.no_grad():
            margins = rest_pairs.margins(model, route_test)
            return torch.nn.functional.softplus(-margins).mean().item(), (margins > 0).float().mean().item()

    model = Net({t: len(ids) for t, ids in tables.items()}, FLOORS)
    if start:
        weights = export.weights(start, model)
        if init_checkpoint:
            checkpoint = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint, strict=False)
            for key, weight in weights.items():
                if not key.startswith("aux_head.") and not key.startswith("reach_head.") and not torch.equal(checkpoint[key], weight):
                    raise LearnError(f"{init_checkpoint} does not match {init} at {key}")
        else:
            model.load_state_dict(weights, strict=False)
    else:
        # The net starts from the baseline and learns how the state moves each floor's hazard away from it.
        with torch.no_grad():
            model.head.bias.copy_(base_logits)
    model = model.to(device)
    if start:
        model.eval()
        init_loss, _, init_won_chance = evaluate(model)
        logger.info("the file's held-out loss {:.4f}", init_loss)
        if route_test is not None:
            init_route_loss, init_route_agreement = route_metrics(model)
            logger.info("initial held-out route loss {:.4f}, agreement {:.1%}", init_route_loss, init_route_agreement)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    best, best_state, stale, epochs = math.inf, None, 0, 0
    if init_checkpoint:
        best, best_state = init_loss, {k: v.clone() for k, v in model.state_dict().items()}
        if route_test is not None:
            best += route_weight * init_route_loss
    for epoch in range(max_epochs):
        epochs = epoch + 1
        model.train()
        for step, b in enumerate(batches(train, True)):
            logits, aux, reach = model.heads(*b.inputs())
            per_sample = hazard_loss(logits, b) + AUX_WEIGHT * aux_loss(aux, b)
            loss = (per_sample * b.weight).sum() / b.weight.sum()
            loss = loss + REACH_WEIGHT * torch.nn.functional.binary_cross_entropy_with_logits(reach, b.reach)
            if rest_batch is not None and step % REST_PAIR_INTERVAL == 0:
                loss = loss + REST_PAIR_WEIGHT * rest_pairs.loss(model, rest_batch)
            if route_batch is not None and step % REST_PAIR_INTERVAL == 0:
                loss = loss + route_weight * rest_pairs.loss(model, route_batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        held, held_aux, _ = evaluate(model)
        logger.info("epoch {}: held-out loss {:.4f}, next combats {:.4f}, event options {}", epoch, held, held_aux, event_loss(model))
        # each epoch's weights beside the net file, so a training cut short keeps them (the user, 2026-11-17)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_file.with_name(f"{out_file.stem}.e{epoch}.pt"))
        selection = held
        if route_test is not None:
            route_loss, route_agreement = route_metrics(model)
            selection += route_weight * route_loss
            logger.info("epoch {}: held-out route loss {:.4f}, agreement {:.1%}", epoch, route_loss, route_agreement)
        if selection < best - 1e-4:
            best, best_state, stale = selection, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()

    # The report: held-out loss against the baseline, and how well the chance to win predicts the runs won.
    held, held_aux, won_chance = evaluate(model)
    base_loss, _, base_won_chance = evaluate(None)
    weights = torch.tensor([s["weight"] for s in test], dtype=torch.float64, device=won_chance.device)
    won = torch.tensor([float(s["kind"] == "won") for s in test], dtype=torch.float64, device=won_chance.device)

    def brier(chance):
        return float((weights * (chance - won) ** 2).sum() / weights.sum())

    report = {
        "runs": len({s["key"] for s in samples}),
        "held_out_runs": len({s["key"] for s in test}),
        "samples": len(samples),
        "won": sum(1 for r in runs if r["outcome"] == "won"),
        "vocab": {t: len(ids) for t, ids in tables.items()},
        "held_out_loss": held,
        "held_out_loss_floor_only": base_loss,
        "held_out_next_combats": held_aux,
        "won_held_out_runs": len({s["key"] for s in test if s["kind"] == "won"}),
        "brier_held_out": brier(won_chance),
        "brier_held_out_floor_only": brier(base_won_chance),
        # how often V would still throw a potion away: under potions.LIMIT, MacroBrain.Offered goes
        "potion_below_empty": potions.below_empty(potions.by(model, make), test)["share"],
        "held_out_loss_by_env": by_env(model),
        "event_samples": event_kinds,
        "held_out_event_loss": event_loss(model),
    }
    if start:
        report |= {"init_held_out_loss": init_loss, "init_brier_held_out": brier(init_won_chance)}
    if paired:
        report["rest_pairs"] = len(paired) // 2
    if route_test is not None:
        route_loss, route_agreement = route_metrics(model)
        report["routes"] = {"train": len(routes) // 2, "held_out": len(route_held) // 2,
                            "held_out_loss": route_loss, "held_out_agreement": route_agreement}
        if start:
            report["routes"].update(init_loss=init_route_loss, init_agreement=init_route_agreement)
    if teacher_list:
        report["teacher"] = {
            "runs": len(teacher_ids), "train_runs": len({s["run"] for s in teacher_train}),
            "train_samples": len(teacher_train), "train_weight_share": teacher_share,
            "held_out_runs": len({s["run"] for s in test if s["run"] in teacher_ids}),
        }
    if boot:
        report["bootstrapped_share"] = boot["share"]  # of the training decisions
    print(json.dumps(report))

    settings = {
        "floors": FLOORS, "epochs": max_epochs, "patience": PATIENCE, "batch": BATCH, "lr": learning_rate, "weight_decay": WEIGHT_DECAY,
        "aux_weight": AUX_WEIGHT, "reach_weight": REACH_WEIGHT, "dim": Net.DIM, "hidden": Net.HIDDEN, "body": Net.BODY,
    }  # fmt: skip
    trained = common.trained(list_, start, seed, epochs, settings, reader)
    if route_pairs_path:
        trained["routes"] = {"pairs": route_pairs_path, "weight": route_weight}
    if teacher_list:
        trained["teacher"] = {"list": teacher_list, "weight": teacher_weight}
    if fold:
        trained["fold"] = fold  # a frozen V of v/bootstrap.py: it never saw the other fold's runs
    if boot:
        trained["bootstrap"] = {"nets": boot["nets"], "horizon": horizon}
    net = export.net_file(name, FLOORS, tables, mean, std, model, test + test_events, report, seed, trained)
    export.write(net, out_file)
    logger.info("wrote {}", out_file)


if __name__ == "__main__":
    common.run(script)
