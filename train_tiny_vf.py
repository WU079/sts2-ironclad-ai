"""Compact Looped V (run value) and f (potion value) trainers for Spire Zero.

Applies the same Pre-body input-injected gated recurrent architecture (`CompactLoopBody`)
that succeeded on combat net c, compressing V (12 MB -> ~1.9 MB gz) and f (9.1 MB -> ~1.9 MB gz)
while fixing V's potion_below_empty bias and f's underfitting/underestimation.
"""

import base64
import copy
import functools
import gzip
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Annotated

import onnx
import typer
from loguru import logger

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "spire-zero" / "learn"))

import common  # noqa: E402
import game_ids  # noqa: E402
from common import LearnError  # noqa: E402
from f import export as f_export  # noqa: E402
from f import net as f_net  # noqa: E402
from v import data as v_data  # noqa: E402
from v import export as v_export  # noqa: E402
from v import net as v_net  # noqa: E402
from v import potions as v_potions  # noqa: E402
from v import rest_pairs  # noqa: E402
from v import spec as v_spec  # noqa: E402
from weights import out_path  # noqa: E402
from workers import built  # noqa: E402

script = common.app()
FLOORS = 64
AUX_WEIGHT = 3.0
REACH_WEIGHT = 0.2


def deep_step_weights(k_steps: int) -> list[float]:
    if k_steps <= 1:
        return [1.0]
    raw = [0.45 ** (k_steps - 1 - k) for k in range(k_steps)]
    s = sum(raw)
    return [w / s for w in raw]


def log_win_chance(logits: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """Exact log P(survive all floors >= start) = sum_{g >= start} -softplus(logits_g)."""
    g = torch.arange(logits.shape[1], device=logits.device)[None, :]
    active = (g >= start[:, None]).float()
    return (-F.softplus(logits) * active).sum(1)


def counterfactual_distill_loss(
    model: v_net.CompactLoopNet,
    teacher_model: v_net.Net,
    b: v_net.Batch,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    floors_ar: torch.Tensor,
    n_cards: int,
    n_potions: int,
) -> torch.Tensor:
    """Live GPU counterfactual + synthetic-A10 delta distillation against teacher_v.

    Constructs paired (base, perturbed) states directly on GPU covering:
      - Synthetic A0 <-> A10 difficulty & potion_slots shifts (across all 3,867 runs!)
      - HP and Gold trade-offs (rest vs smith, shop spending)
      - Potion add/drop/swap perturbations
      - Card add/drop/upgrade perturbations
    Trains student to match BOTH teacher's absolute 64-floor distribution & log_win_chance
    AND exact teacher decision margins: Delta(lw) = lw(perturbed) - lw(base).
    """
    B = len(b.weight)
    dev = b.weight.device
    idx_state = v_spec.INPUTS.index("state")
    idx_cards = v_spec.INPUTS.index("cards")
    idx_ups = v_spec.INPUTS.index("ups")
    idx_cmask = v_spec.INPUTS.index("card_mask")
    idx_pots = v_spec.INPUTS.index("potions")
    idx_pmask = v_spec.INPUTS.index("potion_mask")

    hp_i = v_spec.STATE.index("hp")
    mhp_i = v_spec.STATE.index("max_hp")
    gold_i = v_spec.STATE.index("gold")
    asc_i = v_spec.STATE.index("ascension")
    ps_i = v_spec.STATE.index("potion_slots")

    base_inp = [t.clone() for t in b.inputs()]
    cf_inp = [t.clone() for t in b.inputs()]

    raw_base = base_inp[idx_state] * std_t + mean_t
    raw_cf = raw_base.clone()

    # Split batch into 4 perturbation groups
    g = torch.arange(B, device=dev) % 4

    # For 50% of groups 1,2,3 (non-asc perturbations), elevate BOTH base and cf to A10 so student learns exact A10 decision margins!
    elev = (g != 0) & (torch.rand(B, device=dev) < 0.5)
    if elev.any():
        raw_base[elev, asc_i] = 10.0
        raw_base[elev, ps_i] = raw_base[elev, ps_i].clamp_max(2.0)
        raw_cf[elev, asc_i] = 10.0
        raw_cf[elev, ps_i] = raw_cf[elev, ps_i].clamp_max(2.0)

    # Group 0: Pure A0 <-> A10 shift
    m0 = g == 0
    if m0.any():
        is_a10 = raw_cf[m0, asc_i] > 5.0
        raw_cf[m0, asc_i] = torch.where(is_a10, torch.zeros_like(raw_cf[m0, asc_i]), torch.full_like(raw_cf[m0, asc_i], 10.0))
        raw_cf[m0, ps_i] = torch.where(is_a10, torch.full_like(raw_cf[m0, ps_i], 3.0), torch.full_like(raw_cf[m0, ps_i], 2.0))

    # Group 1: HP & Gold counterfactual (rest/smith/shop trade-off)
    m1 = g == 1
    if m1.any():
        dhp = (torch.rand(m1.sum(), device=dev) * 50.0 - 25.0)
        dgold = (torch.rand(m1.sum(), device=dev) * 400.0 - 200.0)
        raw_cf[m1, hp_i] = (raw_cf[m1, hp_i] + dhp).clamp(min=1.0).minimum(raw_cf[m1, mhp_i].clamp(min=1.0))
        raw_cf[m1, gold_i] = (raw_cf[m1, gold_i] + dgold).clamp(min=0.0)

    # Group 2: Potion counterfactual (drop or replace/add a potion)
    m2_idx = torch.nonzero(g == 2, as_tuple=False).squeeze(1)
    if len(m2_idx) > 0 and cf_inp[idx_pots].shape[1] > 0:
        P = cf_inp[idx_pots].shape[1]
        slot = torch.randint(0, P, (len(m2_idx),), device=dev)
        cur_m = cf_inp[idx_pmask][m2_idx, slot]
        toggle_off = cur_m > 0.5
        new_pid = torch.randint(1, max(2, n_potions), (len(m2_idx),), device=dev, dtype=cf_inp[idx_pots].dtype)
        cf_inp[idx_pmask][m2_idx, slot] = torch.where(toggle_off, torch.zeros_like(cur_m), torch.ones_like(cur_m))
        cf_inp[idx_pots][m2_idx, slot] = torch.where(toggle_off, torch.zeros_like(new_pid), new_pid)

    # Group 3: Card counterfactual (upgrade toggle, remove card, or swap card)
    m3_idx = torch.nonzero(g == 3, as_tuple=False).squeeze(1)
    if len(m3_idx) > 0 and cf_inp[idx_cards].shape[1] > 0:
        C = cf_inp[idx_cards].shape[1]
        cm = cf_inp[idx_cmask][m3_idx]
        # Pick an active card slot when available
        rand_c = torch.rand_like(cm) * cm - (1.0 - cm)
        slot = rand_c.argmax(dim=1)
        mode = torch.randint(0, 3, (len(m3_idx),), device=dev)
        # mode 0: toggle upgrade
        up_m = mode == 0
        if up_m.any():
            r_u, s_u = m3_idx[up_m], slot[up_m]
            cur_u = cf_inp[idx_ups][r_u, s_u]
            cf_inp[idx_ups][r_u, s_u] = torch.where(cur_u > 0.5, torch.zeros_like(cur_u), torch.ones_like(cur_u))
        # mode 1: remove card
        rm_m = mode == 1
        if rm_m.any():
            r_r, s_r = m3_idx[rm_m], slot[rm_m]
            cf_inp[idx_cmask][r_r, s_r] = 0.0
        # mode 2: replace card id
        sw_m = mode == 2
        if sw_m.any():
            r_s, s_s = m3_idx[sw_m], slot[sw_m]
            cf_inp[idx_cards][r_s, s_s] = torch.randint(1, max(2, n_cards), (len(r_s),), device=dev, dtype=cf_inp[idx_cards].dtype)
            cf_inp[idx_cmask][r_s, s_s] = 1.0

    base_inp[idx_state] = (raw_base - mean_t) / std_t
    cf_inp[idx_state] = (raw_cf - mean_t) / std_t

    with torch.no_grad():
        tb_logits = teacher_model(*base_inp)
        tc_logits = teacher_model(*cf_inp)
        tb_lw = log_win_chance(tb_logits, b.start)
        tc_lw = log_win_chance(tc_logits, b.start)
        t_delta = tc_lw - tb_lw
        tc_probs = torch.sigmoid(tc_logits)

    sb_logits = model(*base_inp)
    sc_logits = model(*cf_inp)
    sb_lw = log_win_chance(sb_logits, b.start)
    sc_lw = log_win_chance(sc_logits, b.start)
    s_delta = sc_lw - sb_lw

    t_act = (floors_ar >= b.start[:, None]).float()
    cf_haz = (F.binary_cross_entropy_with_logits(sc_logits, tc_probs, reduction="none") * t_act).sum(1)
    lw_err = F.smooth_l1_loss(sc_lw, tc_lw, beta=0.1, reduction="none") + F.smooth_l1_loss(sb_lw, tb_lw, beta=0.1, reduction="none")
    delta_err = F.smooth_l1_loss(s_delta, t_delta, beta=0.05, reduction="none")
    return (0.5 * cf_haz + lw_err + 3.0 * delta_err).mean()


def potion_mono_loss(model: v_net.CompactLoopNet, b: v_net.Batch, logits_with: torch.Tensor, foul_idx: int, margin: float = 0.01) -> torch.Tensor:
    """Penalize states where dropping one non-Foul held potion raises V's predicted log win chance."""
    pot_ids = b.feed["potions"]
    pot_mask = b.feed["potion_mask"]
    eligible = (pot_mask > 0.5) & (pot_ids != foul_idx)
    has_any = eligible.any(dim=1)
    if not has_any.any():
        return logits_with.new_zeros(())
    row_idx = torch.nonzero(has_any, as_tuple=False).squeeze(1)
    # Randomly pick one eligible non-Foul potion slot per eligible row and drop it from potion_mask.
    rand_scores = torch.rand_like(pot_mask[row_idx]) * eligible[row_idx].float() - (1.0 - eligible[row_idx].float())
    pick_slot = rand_scores.argmax(dim=1)
    dropped_inputs = []
    mask_idx = v_spec.INPUTS.index("potion_mask")
    for k, name in enumerate(v_spec.INPUTS):
        t = b.feed[name][row_idx]
        if k == mask_idx:
            t = t.clone()
            t[torch.arange(len(row_idx), device=t.device), pick_slot] = 0.0
        dropped_inputs.append(t)
    logits_without = model(*dropped_inputs)
    lw_with = log_win_chance(logits_with[row_idx], b.start[row_idx])
    lw_without = log_win_chance(logits_without, b.start[row_idx])
    return (F.softplus((lw_without - lw_with + margin) * 5.0) / 5.0).mean()


@script.command("train-v")
def train_v(
    list_: Annotated[str, typer.Option("--list", help="PREFIX for PREFIX-logs.txt and PREFIX-recs.txt")],
    name: Annotated[str, typer.Option(help="the V net name")],
    encoder: Annotated[str, typer.Option(help="encoder command")],
    out: Annotated[str | None, typer.Option(help="output JSON path (also writes .json.gz)")] = None,
    distill_v: Annotated[str | None, typer.Option("--distill-v", help="optional teacher V net (.json/.json.gz) for hybrid distillation")] = None,
    distill_weight: float = 0.6,
    route_pairs_path: Annotated[str | None, typer.Option("--route-pairs", help="optional route pairs jsonl for eval/training")] = None,
    route_weight: float = 0.0,
    dim: int = 32,
    hidden: int = 96,
    body: int = 160,
    loop_hidden: int = 256,
    steps: int = 3,
    dropout: float = 0.15,
    aux_weight: float = AUX_WEIGHT,
    reach_weight: float = REACH_WEIGHT,
    potion_mono_weight: float = 0.15,
    lw_weight: Annotated[float, typer.Option("--lw-weight", help="direct log_win_chance distillation weight")] = 0.0,
    cf_weight: Annotated[float, typer.Option("--cf-weight", help="live GPU counterfactual A10/HP/Gold/Potion/Card delta distillation weight")] = 0.0,
    cf_interval: int = 2,
    asc_upsample: Annotated[int, typer.Option("--asc-upsample", help="post-split train upsampling factor for ascension>0 samples")] = 1,
    potion_mono_interval: int = 4,
    batch_size: int = 256,
    lr: float = 8e-4,
    min_lr: float = 2e-5,
    weight_decay: float = 1e-2,
    ema_decay: float = 0.997,
    max_epochs: int = 12,
    patience: int = 3,
    seed: int = 0,
    workers: int = 0,
) -> None:
    t0 = time.perf_counter()
    out_file = out_path(name, out)
    torch.manual_seed(seed)
    random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    logger.info("train-v {} device={}", name, torch.cuda.get_device_name(0) if device == "cuda" else device)

    logs, records = common.train_lists(list_)
    reader = common.Encoder(encoder)
    if missing := [n for n in v_spec.STATE if n not in reader.hello["state"]]:
        raise LearnError(f"encoder missing state fields: {', '.join(missing)}")
    samples, runs = v_data.read_runs(logs, records, FLOORS, reader, workers)
    routes, route_held = rest_pairs.read_routes(route_pairs_path, reader, FLOORS) if route_pairs_path else ([], [])
    reader.close()

    samples = [s for s in samples if "later" not in s]
    event_kinds = {k: sum(1 for s in samples if s.get("event") == k) for k in ("taken", "left", "ended")}
    train = [s for s in samples if not v_data.held_out(s["run"])]
    test = [s for s in samples if v_data.held_out(s["run"]) and "event" not in s]
    test_events = [s for s in samples if v_data.held_out(s["run"]) and "event" in s]
    asc_idx = v_spec.STATE.index("ascension")
    test_a10 = [s for s in test if s["state"][asc_idx] > 0.5]
    if asc_upsample > 1:
        a10_tr = [s for s in train if s["state"][asc_idx] > 0.5]
        if a10_tr:
            train = train + a10_tr * (asc_upsample - 1)
            logger.info("upsampled {} A10 train samples {}x -> train={}, test_a10={}", len(a10_tr), asc_upsample, len(train), len(test_a10))
    if not train or not test:
        raise LearnError(f"{len(train)} train and {len(test)} test samples: too few runs")
    logger.info(
        "{} macro decisions from {} runs ({} held out); train={}, test={}",
        len(samples), len({s["key"] for s in samples}), len({s["key"] for s in test}), len(train), len(test),
    )

    tables = game_ids.macro_tables()
    sizes = {t: len(ids) for t, ids in tables.items()}
    index = {t: {i: k for k, i in enumerate(ids)} for t, ids in tables.items()}
    foul_idx = index["potions"].get("FOUL_POTION", -1)

    teacher_model = None
    teacher_meta = None
    if distill_v:
        teacher_meta = v_export.read(distill_v)
        if teacher_meta["vocab"] != tables or teacher_meta["state"]["names"] != v_spec.STATE:
            raise LearnError(f"--distill-v {distill_v} vocab/state mismatch")
        ts = teacher_meta.get("trained", {}).get("settings", {})
        teacher_model = v_net.Net(sizes, FLOORS, dim=ts.get("dim"), hidden=ts.get("hidden"), body=ts.get("body"))
        teacher_model.load_state_dict(v_export.weights(teacher_meta, teacher_model), strict=False)
        teacher_model.eval().to(device)
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        mean = torch.tensor(teacher_meta["state"]["mean"], dtype=torch.float64)
        std = torch.tensor(teacher_meta["state"]["std"], dtype=torch.float64)
        logger.info("loaded distill teacher V: {} (params={:,})", teacher_meta["name"], sum(p.numel() for p in teacher_model.parameters()))
    else:
        x = torch.tensor([s["state"] for s in train], dtype=torch.float64)
        w = torch.tensor([s["weight"] for s in train], dtype=torch.float64)
        mean = (w[:, None] * x).sum(0) / w.sum()
        std = ((w[:, None] * (x - mean) ** 2).sum(0) / w.sum()).sqrt()
        std = torch.where(std > 1e-9, std, torch.ones_like(std))

    def make(part):
        return v_net.Batch(part, index, mean, std, FLOORS, device)

    route_batch = make(routes) if (routes and route_weight > 0) else None
    route_test = make(route_held) if route_held else None
    build = functools.partial(v_net.Batch, index=index, mean=mean, std=std, floors=FLOORS, device="cpu")

    def batches(part, shuffle):
        order = random.sample(range(len(part)), len(part)) if shuffle else list(range(len(part)))
        parts = ([part[k] for k in order[i : i + batch_size]] for i in range(0, len(order), batch_size))
        yield from built(build, parts, device, workers)

    # Floor-only baseline hazards
    alive, deaths = torch.zeros(FLOORS, dtype=torch.float64), torch.zeros(FLOORS, dtype=torch.float64)
    for b in batches(train, False):
        m, wt = b.label_mask.double().cpu(), b.weight.double().cpu()[:, None]
        alive, deaths = alive + (m * wt).sum(0), deaths + (b.target.double().cpu() * m * wt).sum(0)
    base_hazard = ((deaths + 0.5) / (alive + 1)).clamp(1e-4, 1 - 1e-4)
    base_logits = torch.log(base_hazard / (1 - base_hazard)).float().to(device)

    test_weight = sum(s["weight"] for s in test)
    test_weights_t = torch.tensor([s["weight"] for s in test], dtype=torch.float64, device=device)
    test_won_t = torch.tensor([float(s["kind"] == "won") for s in test], dtype=torch.float64, device=device)

    floors_ar = torch.arange(FLOORS, device=device)[None, :]

    def evaluate(model):
        total, aux_total, dist_total, wins = 0.0, 0.0, 0.0, []
        if model is not None:
            model.eval()
        with torch.no_grad():
            for b in batches(test, False):
                inp = b.inputs()
                if model is not None:
                    if hasattr(model, "both"):
                        logits, aux = model.both(*inp)
                        aux_total += float((v_net.aux_loss(aux, b) * b.weight).sum())
                    else:
                        logits = model(*inp)
                else:
                    logits = base_logits.expand(len(b.weight), -1)
                total += float((v_net.hazard_loss(logits, b) * b.weight).sum())
                if teacher_model is not None and model is not None:
                    t_pr = torch.sigmoid(teacher_model(*inp))
                    t_act = (floors_ar >= b.start[:, None]).float()
                    dl = (F.binary_cross_entropy_with_logits(logits, t_pr, reduction="none") * t_act).sum(1)
                    dist_total += float((dl * b.weight).sum())
                wins.append(v_net.win_chance(torch.sigmoid(logits), b.start))
        wc = torch.cat(wins)
        brier = float((test_weights_t * (wc - test_won_t) ** 2).sum() / test_weights_t.sum())
        return total / test_weight, aux_total / test_weight, brier, (dist_total / test_weight if teacher_model is not None else 0.0)

    if teacher_model is not None:
        t_loss, _, t_brier, t_ent = evaluate(teacher_model)
        t_pbe = v_potions.below_empty(v_potions.by(teacher_model, make), test)["share"]
        t_rloss, t_ragree = (None, None)
        if route_test is not None:
            with torch.no_grad():
                tm = rest_pairs.margins(teacher_model, route_test)
                t_rloss, t_ragree = F.softplus(-tm).mean().item(), (tm > 0).float().mean().item()
        logger.info(
            "TEACHER V ({}) on same held-out | loss={:.4f} self_ent={:.4f} brier={:.4f} pbe={:.2%} route_agree={}",
            teacher_meta["name"], t_loss, t_ent, t_brier, t_pbe or 0.0, f"{t_ragree:.1%}" if t_ragree is not None else "n/a",
        )

    def route_metrics(model):
        if route_test is None:
            return None, None
        model.eval()
        with torch.no_grad():
            margins = rest_pairs.margins(model, route_test)
            return F.softplus(-margins).mean().item(), (margins > 0).float().mean().item()

    model = v_net.CompactLoopNet(
        sizes, FLOORS, dim=dim, hidden=hidden, body=body, loop_hidden=loop_hidden, steps=steps, dropout=dropout
    ).to(device)
    with torch.no_grad():
        model.head.bias.copy_(base_logits)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("CompactLoopVNet params={:,} (dim={}, hidden={}, body={}, loop_hidden={}, steps={})", n_params, dim, hidden, body, loop_hidden, steps)

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train) / batch_size)
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 15))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return (min_lr / lr) + (1.0 - min_lr / lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    step_weights = deep_step_weights(steps)

    best, best_state, best_tag, stale = math.inf, None, "", 0
    global_step = 0
    mean_gpu = mean.float().to(device)
    std_gpu = std.float().to(device)
    for epoch in range(max_epochs):
        model.train()
        for step_idx, b in enumerate(batches(train, True)):
            inp = b.inputs()
            t_probs = None
            t_lw = None
            t_active = None
            if teacher_model is not None and distill_weight > 0.0:
                with torch.no_grad():
                    t_logits = teacher_model(*inp)
                    t_probs = torch.sigmoid(t_logits)
                    if lw_weight > 0.0:
                        t_lw = log_win_chance(t_logits, b.start)
                t_active = (floors_ar >= b.start[:, None]).float()
            all_heads = model.heads_steps(*inp)
            loss = 0.0
            for sw, (logits, aux, reach) in zip(step_weights, all_heads, strict=True):
                real_h = v_net.hazard_loss(logits, b)
                if t_probs is not None:
                    dist_h = (F.binary_cross_entropy_with_logits(logits, t_probs, reduction="none") * t_active).sum(1)
                    if t_lw is not None:
                        s_lw = log_win_chance(logits, b.start)
                        dist_h = dist_h + lw_weight * F.smooth_l1_loss(s_lw, t_lw, beta=0.1, reduction="none")
                    h_term = (1.0 - distill_weight) * real_h + distill_weight * dist_h
                else:
                    h_term = real_h
                per_sample = h_term + (aux_weight * v_net.aux_loss(aux, b) if aux_weight > 0.0 else 0.0)
                step_l = (per_sample * b.weight).sum() / b.weight.sum()
                if reach_weight > 0.0:
                    step_l = step_l + reach_weight * F.binary_cross_entropy_with_logits(reach, b.reach)
                loss = loss + sw * step_l
            if cf_weight > 0.0 and teacher_model is not None and step_idx % cf_interval == 0:
                loss = loss + cf_weight * counterfactual_distill_loss(
                    model, teacher_model, b, mean_gpu, std_gpu, floors_ar, sizes["cards"], sizes["potions"],
                )
            if potion_mono_weight > 0.0 and step_idx % potion_mono_interval == 0:
                loss = loss + potion_mono_weight * potion_mono_loss(model, b, all_heads[-1][0], foul_idx)
            if route_batch is not None and step_idx % 16 == 0:
                loss = loss + route_weight * rest_pairs.loss(model, route_batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm, alpha=1.0 - d)

        r_loss, r_aux, r_brier, r_dist = evaluate(model)
        e_loss, e_aux, e_brier, e_dist = evaluate(ema_model)
        r_msg = ""
        if teacher_model is not None and distill_weight > 0.0:
            r_sel_r = (1.0 - distill_weight) * r_loss + distill_weight * r_dist
            r_sel_e = (1.0 - distill_weight) * e_loss + distill_weight * e_dist
            r_msg += f" | dist raw={r_dist:.4f} ema={e_dist:.4f}"
        else:
            r_sel_r, r_sel_e = r_loss, e_loss
        if route_test is not None:
            rl_r, rag_r = route_metrics(model)
            rl_e, rag_e = route_metrics(ema_model)
            r_msg += f" | route_agree={rag_e:.1%}"
            if route_weight > 0:
                r_sel_r += route_weight * rl_r
                r_sel_e += route_weight * rl_e
        if test_a10 and teacher_model is not None:
            ema_model.eval()
            a10_d, a10_lw, a10_w = 0.0, 0.0, 0.0
            with torch.no_grad():
                for b in batches(test_a10, False):
                    inp_a = b.inputs()
                    tl_a = teacher_model(*inp_a)
                    sl_a = ema_model(*inp_a)
                    t_pr = torch.sigmoid(tl_a)
                    t_act = (floors_ar >= b.start[:, None]).float()
                    dl = (F.binary_cross_entropy_with_logits(sl_a, t_pr, reduction="none") * t_act).sum(1)
                    lw_e = (log_win_chance(sl_a, b.start) - log_win_chance(tl_a, b.start)).abs()
                    a10_d += float((dl * b.weight).sum())
                    a10_lw += float((lw_e * b.weight).sum())
                    a10_w += float(b.weight.sum())
            r_msg += f" | a10_dist={a10_d / max(1e-9, a10_w):.4f} a10_lwMAE={a10_lw / max(1e-9, a10_w):.4f}"
        logger.info(
            "epoch {:2d} (lr={:.2e}): held raw={:.4f}(brier={:.4f}) ema={:.4f}(brier={:.4f}, aux={:.4f}){}",
            epoch, sched.get_last_lr()[0], r_loss, r_brier, e_loss, e_brier, e_aux, r_msg,
        )
        improved = False
        for tag, cand, val in (("raw", model, r_sel_r), ("ema", ema_model, r_sel_e)):
            if val < best - 1e-4:
                best = val
                best_tag = f"e{epoch}-{tag}"
                best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                improved = True
        if improved:
            stale = 0
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                logger.info("early stopping V after {} stale epochs", stale)
                break

    logger.info("selected best checkpoint {} with held-out loss {:.4f}", best_tag, best)
    model.load_state_dict(best_state)
    model.eval()
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0

    held, held_aux, brier, held_dist = evaluate(model)
    base_loss, _, base_brier, _ = evaluate(None)
    pbe = v_potions.below_empty(v_potions.by(model, make), test)["share"]
    rloss, ragree = route_metrics(model)
    logger.info("FINAL V | loss={:.4f} (floor_only={:.4f}) | dist={:.4f} | brier={:.4f} | potion_below_empty={:.2%} | route_agree={}", held, base_loss, held_dist, brier, pbe or 0.0, f"{ragree:.1%}" if ragree is not None else "n/a")

    # Test-time K scaling diagnostic on V
    scaling = {}
    orig_k = model.steps
    for k in (1, 2, 3, 4):
        model.steps = k
        kl, ka, kb, kd = evaluate(model)
        scaling[str(k)] = {"loss": round(kl, 5), "brier": round(kb, 5), "aux": round(ka, 5), "dist": round(kd, 5)}
        logger.info("V TEST-TIME K={} | loss={:.4f} dist={:.4f} brier={:.4f}", k, kl, kd, kb)
    model.steps = orig_k

    report = {
        "runs": len({s["key"] for s in samples}),
        "held_out_runs": len({s["key"] for s in test}),
        "samples": len(samples),
        "won": sum(1 for r in runs if r["outcome"] == "won"),
        "vocab": sizes,
        "params": n_params,
        "peak_vram_mib": round(peak_vram_mib, 2),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "held_out_loss": held,
        "held_out_loss_floor_only": base_loss,
        "held_out_next_combats": held_aux,
        "brier_held_out": brier,
        "brier_held_out_floor_only": base_brier,
        "potion_below_empty": pbe,
        "event_samples": event_kinds,
        "test_time_scaling": scaling,
    }
    if ragree is not None:
        report["routes"] = {"held_out_loss": rloss, "held_out_agreement": ragree}

    settings = {
        "arch": "tiny-loop-v", "floors": FLOORS, "epochs": max_epochs, "batch": batch_size,
        "lr": lr, "min_lr": min_lr, "weight_decay": weight_decay, "dropout": dropout,
        "ema_decay": ema_decay, "best_tag": best_tag, "aux_weight": aux_weight, "reach_weight": reach_weight,
        "potion_mono_weight": potion_mono_weight,
        "distill_v": teacher_meta["name"] if teacher_meta is not None else None,
        "distill_weight": distill_weight if teacher_meta is not None else 0.0,
        "dim": dim, "hidden": hidden, "body": body, "loop_hidden": loop_hidden, "steps": steps,
    }
    trained = common.trained(list_, None, seed, max_epochs, settings, reader)
    nf = v_export.net_file(name, FLOORS, tables, mean, std, model, test + test_events, report, seed, trained)
    onnx.checker.check_model(onnx.load_from_string(base64.b64decode(nf["onnx"])))
    reloaded = v_export.weights(nf, model)
    for k_name, p_val in model.named_parameters():
        if k_name.startswith(("aux_head.", "reach_head.")):
            continue
        if not torch.allclose(p_val.detach().cpu(), reloaded[k_name], atol=1e-6):
            raise LearnError(f"V ONNX round-trip mismatch on {k_name}")

    payload = (json.dumps(nf) + "\n").encode("utf-8")
    gz_payload = gzip.compress(payload, compresslevel=6, mtime=0)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(payload)
    out_file.with_name(out_file.name + ".gz").write_bytes(gz_payload)
    report["size_bytes"] = {"raw": len(payload), "gz": len(gz_payload)}
    out_file.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote {} ({:.2f} MB raw, {:.2f} MB gz, {} tests, peak VRAM {:.1f} MiB)", out_file, len(payload) / 1e6, len(gz_payload) / 1e6, len(nf["tests"]), peak_vram_mib)


@script.command("train-f")
def train_f(
    list_: Annotated[str, typer.Option("--list", help="PREFIX for PREFIX-logs.txt and PREFIX-recs.txt")],
    name: Annotated[str, typer.Option(help="the f net name")],
    encoder: Annotated[str, typer.Option(help="encoder command")],
    combat_net: Annotated[str, typer.Option("--combat-net", help="combat net (.json or .json.gz) labeling potion HP saved")],
    init: Annotated[str, typer.Option("--init", help="compact-loop V net (.json or .json.gz) to initialize body from")],
    out: Annotated[str | None, typer.Option(help="output JSON path (also writes .json.gz)")] = None,
    distill_f: Annotated[str | None, typer.Option("--distill-f", help="optional teacher F net (.json/.json.gz) for soft distillation")] = None,
    distill_weight: Annotated[float, typer.Option("--distill-weight", help="weight of teacher F soft distillation vs hard labels (0..1)")] = 0.85,
    steps_override: Annotated[int, typer.Option("--steps", help="optional loop steps override (0=inherit from --init)")] = 0,
    asc_upsample: Annotated[int, typer.Option("--asc-upsample", help="post-split train upsampling factor for ascension>0 samples")] = 1,
    batch_size: int = 256,
    body_lr: float = 1.5e-4,
    head_lr: float = 1e-3,
    min_lr_ratio: float = 0.03,
    weight_decay: float = 1e-3,
    dropout: float = 0.15,
    ema_decay: float = 0.997,
    max_epochs: int = 12,
    patience: int = 3,
    seed: int = 0,
    workers: int = 0,
) -> None:
    t0 = time.perf_counter()
    out_file = out_path(name, out)
    start = v_export.read(init)
    s_set = start.get("trained", {}).get("settings", {})
    if s_set.get("arch") != "tiny-loop-v":
        raise LearnError(f"--init {init} must be a tiny-loop-v net (got arch={s_set.get('arch')})")

    dim, hidden, body, loop_hidden, steps = s_set["dim"], s_set["hidden"], s_set["body"], s_set["loop_hidden"], s_set["steps"]
    if steps_override > 0:
        steps = steps_override
    torch.manual_seed(seed)
    random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    logger.info("train-f {} device={} init={} combat_net={}", name, torch.cuda.get_device_name(0) if device == "cuda" else device, start["name"], Path(combat_net).name)

    tables = game_ids.macro_tables()
    if start["vocab"] != tables:
        raise LearnError(f"{init} vocab mismatch")
    if start["state"]["names"] != v_spec.STATE:
        raise LearnError(f"{init} state mismatch")
    sizes = {t: len(ids) for t, ids in tables.items()}
    index = {t: {i: k for k, i in enumerate(ids)} for t, ids in tables.items()}
    mean = torch.tensor(start["state"]["mean"], dtype=torch.float64)
    std = torch.tensor(start["state"]["std"], dtype=torch.float64)

    logs, records = common.train_lists(list_)
    reader = common.Encoder(encoder)
    samples, _ = v_data.read_runs(logs, records, FLOORS, reader, workers, combat_net)
    reader.close()

    runs_total = len({s["key"] for s in samples})
    samples = [s for s in samples if "event" not in s and s["saves"]]
    train = [s for s in samples if not v_data.held_out(s["run"])]
    test = [s for s in samples if v_data.held_out(s["run"])]
    asc_idx = v_spec.STATE.index("ascension")
    if asc_upsample > 1:
        a10_tr = [s for s in train if s["state"][asc_idx] > 0.5]
        if a10_tr:
            train = train + a10_tr * (asc_upsample - 1)
            logger.info("upsampled {} A10 F train samples {}x -> train={}", len(a10_tr), asc_upsample, len(train))
    if not train or not test:
        raise LearnError("too few potion samples")

    def known(part):
        return [(p, v) for s in part for p, v in s["saves"] if v is not None]

    logger.info(
        "{} potion decisions from {} runs ({} held out); known potions train={}, test={}",
        len(samples), runs_total, len({s["key"] for s in test}), len(known(train)), len(known(test)),
    )

    build = functools.partial(f_net.Batch, index=index, mean=mean, std=std, device="cpu")

    def batches(part, shuffle):
        order = random.sample(range(len(part)), len(part)) if shuffle else list(range(len(part)))
        parts = ([part[k] for k in order[i : i + batch_size]] for i in range(0, len(order), batch_size))
        yield from built(build, parts, device, workers)

    teacher_f = None
    teacher_f_name = None
    state_idx = f_net.INPUTS.index("state")
    t_scale = t_shift = None
    if distill_f:
        tf_meta = v_export.read(distill_f)
        if tf_meta["vocab"] != tables or tf_meta["state"]["names"] != v_spec.STATE:
            raise LearnError(f"--distill-f {distill_f} vocab/state mismatch")
        tfs = tf_meta.get("trained", {}).get("settings", {})
        teacher_f = f_net.Net(sizes, dim=tfs.get("dim"), hidden=tfs.get("hidden"), body=tfs.get("body"))
        teacher_f.load_state_dict(f_export.weights(tf_meta, teacher_f), strict=True)
        teacher_f.eval().to(device)
        for p in teacher_f.parameters():
            p.requires_grad_(False)
        teacher_f_name = tf_meta["name"]
        t_mean = torch.tensor(tf_meta["state"]["mean"], dtype=torch.float64)
        t_std = torch.tensor(tf_meta["state"]["std"], dtype=torch.float64)
        t_scale = (std / t_std).float().to(device)
        t_shift = ((mean - t_mean) / t_std).float().to(device)
        logger.info("loaded distill teacher F: {} (params={:,}, weight={})", teacher_f_name, sum(p.numel() for p in teacher_f.parameters()), distill_weight)

    def teacher_f_pred(b):
        inp = list(b.inputs())
        inp[state_idx] = inp[state_idx] * t_scale + t_shift
        return teacher_f(*inp)

    test_weight = sum(s["weight"] for s in test)

    def evaluate(model):
        model.eval()
        total, sq, n, d_total, d_sq, d_n, by = 0.0, 0.0, 0, 0.0, 0.0, 0, {}
        with torch.no_grad():
            for b, part in zip(batches(test, False), (test[i : i + batch_size] for i in range(0, len(test), batch_size)), strict=True):
                pred = model(*b.inputs())
                total += float((f_net.loss(pred, b) * b.weight).sum())
                sq += float(((pred - b.saved) ** 2 * b.known).sum())
                n += int(b.known.sum())
                if teacher_f is not None:
                    tp = teacher_f_pred(b)
                    hmask = (b.feed["asked"] > 0).float()
                    dl = (((pred - tp) / f_net.SCALE) ** 2 * hmask).sum(1)
                    d_total += float((dl * b.weight).sum())
                    d_sq += float(((pred - tp) ** 2 * hmask).sum())
                    d_n += int(hmask.sum())
                for k, s in enumerate(part):
                    for j, (p, v) in enumerate(s["saves"]):
                        if v is not None:
                            row = by.setdefault(p, [0, 0.0, 0.0])
                            row[0], row[1], row[2] = row[0] + 1, row[1] + v, row[2] + float(pred[k, j])
        return total / test_weight, math.sqrt(sq / max(1, n)), (d_total / test_weight if teacher_f is not None else 0.0), (math.sqrt(d_sq / max(1, d_n)) if teacher_f is not None else 0.0), by

    model = f_net.CompactLoopNet(sizes, dim=dim, hidden=hidden, body=body, loop_hidden=loop_hidden, steps=steps, dropout=dropout)
    model.load_state_dict(f_export.weights(start, model))
    saved_mean = max(sum(v for _, v in known(train)) / max(1, len(known(train))), 0.1)
    with torch.no_grad():
        model.head[-1].weight.zero_()
        model.head[-1].bias.fill_(math.log(math.expm1(saved_mean / f_net.SCALE)))
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    init_loss, init_rmse, init_dloss, init_drmse, _ = evaluate(model)
    logger.info("CompactLoopFNet params={:,} | init held-out loss={:.5f} ({:.2f} HP) dist={:.5f} ({:.2f} HP)", n_params, init_loss, init_rmse, init_dloss, init_drmse)

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    head_params = [p for n, p in model.named_parameters() if n.startswith("head.")]
    body_params = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    opt = torch.optim.AdamW([{"params": body_params, "lr": body_lr}, {"params": head_params, "lr": head_lr}], weight_decay=weight_decay)

    steps_per_epoch = math.ceil(len(train) / batch_size)
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 15))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    step_weights = deep_step_weights(steps)

    best, best_state, best_tag, stale = math.inf, None, "", 0
    global_step = 0
    for epoch in range(max_epochs):
        model.train()
        for b in batches(train, True):
            t_pred = None
            hmask = None
            if teacher_f is not None and distill_weight > 0.0:
                with torch.no_grad():
                    t_pred = teacher_f_pred(b)
                hmask = (b.feed["asked"] > 0).float()
            preds = model.forward_steps(*b.inputs())
            step_loss = 0.0
            for sw, pred in zip(step_weights, preds, strict=True):
                hard_l = f_net.loss(pred, b)
                if t_pred is not None:
                    dist_l = (((pred - t_pred) / f_net.SCALE) ** 2 * hmask).sum(1)
                    per_sample = (1.0 - distill_weight) * hard_l + distill_weight * dist_l
                else:
                    per_sample = hard_l
                step_loss = step_loss + sw * ((per_sample * b.weight).sum() / b.weight.sum())
            opt.zero_grad()
            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm, alpha=1.0 - d)

        r_loss, r_rmse, r_dl, r_dr, _ = evaluate(model)
        e_loss, e_rmse, e_dl, e_dr, _ = evaluate(ema_model)
        if teacher_f is not None and distill_weight > 0.0:
            r_sel = (1.0 - distill_weight) * r_loss + distill_weight * r_dl
            e_sel = (1.0 - distill_weight) * e_loss + distill_weight * e_dl
            logger.info("epoch {:2d}: held raw={:.5f}({:.2f}HP, d={:.2f}HP) ema={:.5f}({:.2f}HP, d={:.2f}HP)", epoch, r_loss, r_rmse, r_dr, e_loss, e_rmse, e_dr)
        else:
            r_sel, e_sel = r_loss, e_loss
            logger.info("epoch {:2d}: held raw={:.5f}({:.2f} HP) ema={:.5f}({:.2f} HP)", epoch, r_loss, r_rmse, e_loss, e_rmse)
        improved = False
        for tag, cand, val in (("raw", model, r_sel), ("ema", ema_model, e_sel)):
            if val < best - 1e-6:
                best = val
                best_tag = f"e{epoch}-{tag}"
                best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                improved = True
        if improved:
            stale = 0
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                logger.info("early stopping F after {} stale epochs", stale)
                break

    logger.info("selected best checkpoint {} with held-out loss {:.5f}", best_tag, best)
    model.load_state_dict(best_state)
    model.eval()
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0

    held, rmse, held_dl, held_dr, by = evaluate(model)
    by_id = {}
    for p, v in known(train):
        by_id.setdefault(p, []).append(v)
    means = {p: sum(v) / len(v) for p, v in by_id.items()}
    overall = sum(v for _, v in known(train)) / max(1, len(known(train)))
    rmse_id_mean = math.sqrt(sum((means.get(p, overall) - v) ** 2 for p, v in known(test)) / max(1, len(known(test))))
    logger.info("FINAL F | rmse={:.3f} HP vs id_mean={:.3f} HP (distill_rmse={:.3f} HP, init={:.3f} HP)", rmse, rmse_id_mean, held_dr, init_rmse)

    c_meta = v_export.read(combat_net)
    report = {
        "runs": runs_total,
        "held_out_runs": len({s["key"] for s in test}),
        "samples": len(samples),
        "potions": len(known(samples)),
        "held_out_potions": len(known(test)),
        "params": n_params,
        "peak_vram_mib": round(peak_vram_mib, 2),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "held_out_loss": held,
        "rmse_held_out": rmse,
        "distill_rmse_held_out": held_dr,
        "rmse_id_mean": rmse_id_mean,
        "init_held_out_loss": init_loss,
        "init_rmse_held_out": init_rmse,
        "by_potion": {p: {"potions": c, "saved": s / c, "f": fv / c} for p, (c, s, fv) in sorted(by.items(), key=lambda x: -x[1][0])},
    }
    settings = {
        "arch": "tiny-loop-f", "epochs": max_epochs, "batch": batch_size,
        "body_lr": body_lr, "head_lr": head_lr, "weight_decay": weight_decay, "dropout": dropout,
        "ema_decay": ema_decay, "best_tag": best_tag,
        "dim": dim, "hidden": hidden, "body": body, "loop_hidden": loop_hidden, "steps": steps,
        "combat_net": c_meta["name"], "distill_f": teacher_f_name, "distill_weight": distill_weight if teacher_f is not None else 0.0,
    }
    trained = common.trained(list_, start, seed, max_epochs, settings, reader)
    nf = f_export.net_file(name, tables, mean, std, model, test, report, seed, trained)
    onnx.checker.check_model(onnx.load_from_string(base64.b64decode(nf["onnx"])))
    reloaded = f_export.weights(nf, model)
    for k_name, p_val in model.named_parameters():
        if not torch.allclose(p_val.detach().cpu(), reloaded[k_name], atol=1e-6):
            raise LearnError(f"F ONNX round-trip mismatch on {k_name}")

    payload = (json.dumps(nf) + "\n").encode("utf-8")
    gz_payload = gzip.compress(payload, compresslevel=6, mtime=0)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(payload)
    out_file.with_name(out_file.name + ".gz").write_bytes(gz_payload)
    report["size_bytes"] = {"raw": len(payload), "gz": len(gz_payload)}
    out_file.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote {} ({:.2f} MB raw, {:.2f} MB gz, {} tests, peak VRAM {:.1f} MiB)", out_file, len(payload) / 1e6, len(gz_payload) / 1e6, len(nf["tests"]), peak_vram_mib)


if __name__ == "__main__":
    common.run(script)
