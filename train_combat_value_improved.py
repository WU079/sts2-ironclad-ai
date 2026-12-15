"""Improved combat value net trainer (HL-Gauss ordinal target smoothing, dropout, AdamW, cosine LR, EMA).

Exports a Spire Zero combat net JSON/ONNX, optionally with a shared residual loop.
"""

import copy
import functools
import json
import math
import random
import sys
import warnings
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "spire-zero" / "learn"))

import common  # noqa: E402
import game_ids  # noqa: E402
from combat import data, export, report, spec  # noqa: E402
from combat.net import POTION_WEIGHT, Batch, LoopNet, Net, loss as hard_loss, won_group  # noqa: E402
from common import LearnError  # noqa: E402
from weights import out_path  # noqa: E402
from workers import built  # noqa: E402

script = common.app()
ENVS = ("SL", "NoSL")
AUX_WEIGHT = 0.2


def future_loss(pred, samples):
    """Average the HP loss and death prediction errors over observed horizons."""
    lost, dead = pred.new_tensor([s["future"] for s in samples]).unbind(-1)
    hp_pred, death_logits = pred.reshape(-1, 3, 2).unbind(-1)
    valid = dead >= 0
    hp_error = F.smooth_l1_loss(hp_pred, lost, beta=0.1, reduction="none")
    death_error = F.binary_cross_entropy_with_logits(death_logits, dead.clamp_min(0), reduction="none")
    return ((hp_error + death_error) * valid).sum(1) / valid.sum(1).clamp_min(1)


def forward_with_dropout(model: Net, dropout: float, *inputs):
    """Run Net.forward with functional dropout after body's hidden ReLUs (training only)."""
    if dropout <= 0.0 or not model.training:
        return model(*inputs)
    # Replicate encode() up to self.body, then apply body layers with dropout after each ReLU.
    (
        cards, ups, piles, mods, mod_mask, powers, power_amounts, power_mask, player,
        enemies, enemy_scalars, enemy_mask, enemy_powers, enemy_power_amounts, enemy_power_mask,
        intents, intent_values, intent_mask, relics, relic_mask, potions, potion_mask, context, context_mask,
        power_stacks, power_cards, power_card_mask, enemy_power_stacks, enemy_power_cards, enemy_power_card_mask,
        orbs, orb_mask, allies, ally_scalars, ally_mask, ally_powers, ally_power_amounts, ally_power_mask, extra,
        costs, mod_amounts, relic_values, relic_status, damages, orb_values, numbers, power_details, enemy_power_details,
    ) = inputs
    x = (
        model.cards(cards)
        + ups[..., None] * model.card_up(cards)
        + costs[..., None] * model.cost
        + damages[..., None] * (model.damage + model.card_damage(cards))
        + numbers[..., 0:1] * model.card_block(cards)
        + numbers[..., 1:2] * model.card_calc(cards)
        + numbers[..., 2:3] * model.card_replay(cards)
        + numbers[..., 3:4] * model.stars
        + numbers[..., 4:5] * model.gathered
        + numbers[..., 5:6] * model.card_grown(cards)
        + ((model.modifiers(mods) + mod_amounts[..., None] * model.mod_amount(mods)) * mod_mask[..., None]).sum(2)
        + piles @ model.pile
    )
    per_pile = torch.bmm(piles.transpose(1, 2), model.card_phi(x)).flatten(1) * model.SUM_SCALE
    i = (
        model.intents(intents)
        + intent_values[..., 0:1] * model.intent_damage(intents)
        + intent_values[..., 1:2] * model.intent_total(intents)
    )
    slots = ((i * intent_mask[..., None]).sum(3) + model.slot).flatten(2)
    e = torch.cat(
        [
            model.enemies(enemies) + model.enemy_scalars(enemy_scalars),
            model.power_sum(
                enemy_powers,
                enemy_power_amounts,
                enemy_power_mask,
                enemy_power_stacks,
                enemy_power_cards,
                enemy_power_card_mask,
                enemy_power_details,
            ),
            slots,
        ],
        2,
    )
    foes = (model.enemy_phi(e) * enemy_mask[..., None]).sum(1)
    mine = model.power_sum(
        powers, power_amounts, power_mask, power_stacks, power_cards, power_card_mask, power_details
    )
    held = (
        model.relics(relics)
        + relic_values[..., 0:1] * model.relic_counter(relics)
        + relic_values[..., 2:3] * model.melted
        + model.relic_status(relic_status)
    )
    parts = [per_pile, player, mine, foes, (held * relic_mask[..., None]).sum(1)]
    for table, ids, mask in ((model.potions, potions, potion_mask), (model.context, context, context_mask)):
        parts.append((table(ids) * mask[..., None]).sum(1))
    places = torch.arange(orbs.shape[1], device=orbs.device).clamp_max(spec.MAX_ORBS - 1)[None, :]
    orb = (
        model.orbs(orbs)
        + orb_values[..., 0:1] * model.orb_passive(orbs)
        + orb_values[..., 1:2] * model.orb_evoke(orbs)
        + model.orb_at(places * model.orbs.num_embeddings + orbs)
    )
    parts.append((orb * orb_mask[..., None]).sum(1))
    ally = model.ally_phi(
        torch.cat(
            [
                model.allies(allies) + model.ally_scalars(ally_scalars),
                model.power_sum(ally_powers, ally_power_amounts, ally_power_mask),
            ],
            2,
        )
    )
    parts += [(ally * ally_mask[..., None]).sum(1), extra]
    z = torch.cat(parts, 1)
    z = F.dropout(z, p=dropout * 0.5, training=True)
    for layer in model.body:
        z = layer(z)
        if isinstance(layer, torch.nn.ReLU):
            z = F.dropout(z, p=dropout, training=True)
    potions_out = model.potion_head(z).view(z.shape[0], data.POTION_GROUPS, -1)
    return model.reachable(model.head(z), player), potions_out


def smooth_loss(out, b: Batch, bottoms: torch.Tensor, sigma: float, death_weight: float = 1.0):
    """HL-Gauss ordinal target smoothing on the 50 win buckets; death (class 0) stays sharp."""
    logits, potions = out
    won = (b.target > 0).float()
    if sigma <= 0.0:
        ce = F.cross_entropy(logits, b.target, reduction="none")
    else:
        n_cls = logits.shape[1]  # 1 + BUCKETS
        # Reachable win buckets mask (matching Net.reachable)
        player = b.tensors[spec.INPUTS.index("player")]
        share = player[:, 0:1]
        open_ = (bottoms < share) & (bottoms + data.WIDTH > share - 1 - 1e-6)  # (B, BUCKETS)

        # Build soft target distribution (B, 1 + BUCKETS)
        target_dist = torch.zeros_like(logits)
        # Death samples: pure 1-hot at class 0
        death_mask = b.target == 0
        target_dist[death_mask, 0] = 1.0

        # Win samples: Gaussian centered at target bucket (1..BUCKETS), masked to open_
        win_mask = ~death_mask
        if win_mask.any():
            idx = torch.arange(data.BUCKETS, device=logits.device, dtype=torch.float32)[None, :]  # (1, BUCKETS)
            center = (b.target[win_mask] - 1).float()[:, None]  # (W, 1)
            gauss = torch.exp(-0.5 * ((idx - center) / sigma) ** 2)
            gauss = gauss * open_[win_mask].float()
            # Fallback if numerical edge case leaves zero sum: put 1 on true target
            s = gauss.sum(dim=1, keepdim=True)
            zero_rows = (s.squeeze(1) <= 1e-8)
            if zero_rows.any():
                gauss[zero_rows] = 0.0
                gauss[zero_rows, (b.target[win_mask][zero_rows] - 1)] = 1.0
                s = gauss.sum(dim=1, keepdim=True)
            target_dist[win_mask, 1:] = gauss / s

        log_probs = F.log_softmax(logits, dim=1)
        ce = -(target_dist * log_probs).sum(dim=1)

    if death_weight != 1.0:
        w = torch.where(b.target == 0, torch.full_like(ce, death_weight), torch.ones_like(ce))
        ce = ce * w

    gone = F.binary_cross_entropy_with_logits(
        won_group(potions, b.target).gather(1, b.potions), b.potion_used, reduction="none"
    )
    used = (gone * b.potion_mask).sum(1)
    return ce + POTION_WEIGHT * won * used


@script.command()
def main(
    list_: Annotated[str, typer.Option("--list", help="PREFIX for PREFIX-logs.txt and PREFIX-recs.txt")],
    name: Annotated[str, typer.Option(help="the net's name")],
    encoder: Annotated[str, typer.Option(help="encoder command")],
    out: Annotated[str | None, typer.Option(help="output JSON path")] = None,
    init: Annotated[str | None, typer.Option(help="init net JSON path")] = None,
    loop: Annotated[bool, typer.Option("--loop", help="Freeze --init and train a shared combat loop with 1–3 round targets")] = False,
    eval_list: Annotated[str | None, typer.Option("--eval-list", help="optional fixed list to report held-out metrics on")] = None,
    seed: int = 0,
    workers: int = 0,
    max_epochs: int = 20,
    batch_size: int = 256,
    lr: float = 6e-4,
    min_lr: float = 2e-5,
    weight_decay: float = 1e-2,
    dropout: float = 0.2,
    sigma: float = 1.25,
    ema_decay: float = 0.995,
    boss_weight: float = 1.0,
    eval_only_r2c_weight: float = 1.0,
    only_room: Annotated[str | None, typer.Option("--only-room", help="train and hold out only this room's samples, such as Boss")] = None,
) -> None:
    out_file = out_path(name, out)
    torch.manual_seed(seed)
    random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if loop and not init:
        raise LearnError("--loop requires --init")
    logger.info("device: {}", torch.cuda.get_device_name(0) if device == "cuda" else device)

    reader = common.Encoder(encoder)
    if reader.hello["lags"] != spec.LAGS:
        raise LearnError(f"encoder lags {reader.hello['lags']} != net {spec.LAGS}")
    samples, skipped = data.read(*common.train_lists(list_), reader, workers, future=loop)
    if only_room:
        samples = [s for s in samples if s["room"] == only_room]
    train = [s for s in samples if not data.held_out(s["run"])]
    test = [s for s in samples if data.held_out(s["run"])]
    if not train or not test:
        raise LearnError(f"{len(train)} train and {len(test)} held-out samples: too few runs")
    logger.info("{} round starts from {} runs ({} skipped); train={}, test={}", len(samples), len({s["key"] for s in samples}), skipped, len(train), len(test))

    eval_test, eval_train = None, None
    if eval_list:
        es, _ = data.read(*common.train_lists(eval_list), reader, workers)
        eval_train = [s for s in es if not data.held_out(s["run"])]
        eval_test = [s for s in es if data.held_out(s["run"])]
        logger.info("fixed eval_list: {} held-out samples from {} runs", len(eval_test), len({s["key"] for s in eval_test}))

    tables = game_ids.combat_tables()
    start = export.read(init) if init else None
    if start and start["vocab"] != tables:
        raise LearnError(f"{init} vocab mismatch")
    index = {t: {i: k for k, i in enumerate(ids)} for t, ids in tables.items()}
    build = functools.partial(Batch, index=index, device="cpu")

    def batches(part, shuffle):
        order = random.sample(range(len(part)), len(part)) if shuffle else list(range(len(part)))
        parts = ([part[k] for k in order[i : i + batch_size]] for i in range(0, len(order), batch_size))
        yield from built(build, parts, device, workers)

    # Pre-build held-out batches? Keep streaming like upstream to save VRAM.
    def eval_hard_loss(m, part):
        m.eval()
        tot = 0.0
        with torch.no_grad():
            for b in batches(part, False):
                tot += float(hard_loss(m(*b.inputs()), b).sum())
        return tot / len(part)

    sizes = {t: len(ids) for t, ids in tables.items()}
    initial_settings = start.get("trained", {}).get("settings", {}) if start else {}
    strength = initial_settings.get("hard_strength")
    model = (LoopNet(tables, dropout, hard_strength=strength) if loop else Net(sizes)).to(device)
    if start:
        has_loop = initial_settings.get("loop", False)
        if has_loop and not loop:
            raise LearnError("a loop checkpoint requires --loop")
        if loop and not has_loop:
            model.load_state_dict(model.state_dict() | export.weights(start, Net(sizes)))
        else:
            model.load_state_dict(export.weights(start, model))
        init_loss = eval_hard_loss(model, test)
        logger.info("init held-out hard loss {:.4f}", init_loss)

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Sample weights for optional boss upweighting
    def sample_weights(part_list):
        if boss_weight == 1.0:
            return None
        return [boss_weight if s["room"] == "Boss" else 1.0 for s in part_list]

    trainable = [p for p in model.parameters() if p.requires_grad]
    aux_head = None
    if loop:
        logger.info("shared loop: {} trainable deployment parameters", sum(p.numel() for p in trainable))
        # Training only. No auxiliary outputs are added to the simulator interface.
        aux_head = torch.nn.Linear(model.BODY, 6).to(device)
        trainable.extend(aux_head.parameters())
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train) / batch_size)
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 20))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (min_lr / lr) + (1.0 - min_lr / lr) * cosine

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best, best_state, best_tag = math.inf, None, ""
    global_step = 0
    for epoch in range(max_epochs):
        model.train()
        order = random.sample(range(len(train)), len(train))
        for i in range(0, len(order), batch_size):
            chunk = [train[k] for k in order[i : i + batch_size]]
            b = Batch(chunk, index, device)
            if loop:
                z = model.encode(*b.inputs())
                out_preds = model.predictions(z, b.tensors[spec.INPUTS.index("player")])
            else:
                out_preds = forward_with_dropout(model, dropout, *b.inputs())
            per_s = smooth_loss(out_preds, b, model.bottoms, sigma=sigma)
            if loop:
                per_s = per_s + AUX_WEIGHT * future_loss(aux_head(z), chunk)
            if boss_weight != 1.0:
                w = torch.tensor([boss_weight if s["room"] == "Boss" else 1.0 for s in chunk], dtype=torch.float32, device=device)
                step_loss = (per_s * w).sum() / w.sum()
            else:
                step_loss = per_s.mean()
            opt.zero_grad()
            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            global_step += 1
            # Update EMA
            d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    if pm.requires_grad:
                        pe.mul_(d).add_(pm, alpha=1.0 - d)

        raw_loss = eval_hard_loss(model, test)
        ema_loss = eval_hard_loss(ema_model, test)
        extra_msg = ""
        if eval_test is not None:
            e_raw = eval_hard_loss(model, eval_test)
            e_ema = eval_hard_loss(ema_model, eval_test)
            extra_msg = f" | eval528 raw={e_raw:.4f} ema={e_ema:.4f}"
        logger.info("epoch {:2d} (lr={:.2e}): held raw={:.4f} ema={:.4f}{}", epoch, sched.get_last_lr()[0], raw_loss, ema_loss, extra_msg)

        for tag, cand, val in (("raw", model, raw_loss), ("ema", ema_model, ema_loss)):
            if val < best - 1e-4:
                best = val
                best_tag = f"e{epoch}-{tag}"
                best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}

    logger.info("selected best checkpoint {} with held-out hard loss {:.4f}", best_tag, best)
    model.load_state_dict(best_state)
    model.eval()

    envs = [e for e in ENVS if any(s["env"] == e for s in samples)]
    env = "+".join(envs)

    def by_env(part):
        out_d = {}
        for e in envs:
            mine = [s for s in part if s["env"] == e]
            if mine:
                out_d[e] = eval_hard_loss(model, mine)
        return out_d

    fit = {
        "env": env,
        "runs": len({s["key"] for s in samples}),
        "held_out_runs": len({s["key"] for s in test}),
        "samples": len(samples),
        "held_out_samples": len(test),
        "vocab": {t: len(ids) for t, ids in tables.items()},
        **report.summary(model, test, batches(test, False), train),
        "held_out_loss_by_env": by_env(test),
    }
    if eval_test is not None:
        esum = report.summary(model, eval_test, batches(eval_test, False), eval_train)
        fit["eval528"] = esum["held_out"]
        fit["eval528_by_room"] = esum["by_room"]
        ho = esum["held_out"]
        br = esum["by_room"]
        ba = esum["by_act"]
        logger.info(
            "EVAL528 | CE={:.4f} | AUC={:.4f} | rank={:.4f} | A1={:.3f} A2={:.3f} A3={:.3f} | Boss={:.3f}(auc={:.3f}) Elite={:.3f}",
            ho["ce"], ho["auc_death"], ho["rank_lost"],
            ba["0"]["ce"], ba["1"]["ce"], ba["2"]["ce"],
            br["Boss"]["ce"], br["Boss"]["auc_death"], br["Elite"]["ce"],
        )

    reader.close()
    print(json.dumps({k: v for k, v in fit.items() if k not in ("by_encounter", "by_potion")}))

    kept = [s for s in test if "obs" in s]
    settings = {
        "epochs": max_epochs, "batch": batch_size, "lr": lr, "min_lr": min_lr, "weight_decay": weight_decay,
        "dropout": dropout, "sigma": sigma, "ema_decay": ema_decay, "boss_weight": boss_weight,
        "best_tag": best_tag, "potion_weight": POTION_WEIGHT, "dim": Net.DIM, "hidden": Net.HIDDEN, "body": Net.BODY,
    }
    if loop:
        settings.update(loop=True, ordinary_steps=2, boss_steps=4, bottleneck=64, frozen_base=True,
                        aux_weight=AUX_WEIGHT, future_rounds=[1, 2, 3], targets=["net_hp_loss", "death"])
        if strength is not None:
            settings.update(hard_strength=strength, ordinary_steps=0, elite_steps=2)
        fit.update(init_held_out_loss=init_loss, selected_held_out_loss=best)
    trained = common.trained(list_, start, seed, max_epochs, settings, reader)
    export.write(export.net_file(name, env, tables, model, kept, fit, seed, trained), out_file)
    logger.info("wrote {}", out_file)


if __name__ == "__main__":
    common.run(script)
