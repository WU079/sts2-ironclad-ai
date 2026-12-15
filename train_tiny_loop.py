"""Compact Looped Combat Value Net trainer & small-parameter/small-data benchmark.

Supports four controlled architectures with identical ONNX/SimWorker deployment contract:
  - tiny-loop   : CompactLoopNet (weight-tied gated recurrent block + pre-body injection + step-aligned dynamics)
  - tiny-untied : CompactUntiedNet (parameter-matched non-shared depth-D residual baseline + same dynamics)
  - tiny-flat   : Net shrunk to matching parameter count (shallow 2-layer body baseline)
  - big-flat    : Full original Net (64/128/512, 1.85M params) reference baseline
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
from combat import data, export, report, spec  # noqa: E402
from combat.net import (  # noqa: E402
    POTION_WEIGHT,
    Batch,
    CompactLoopNet,
    CompactUntiedNet,
    Net,
    loss as hard_loss,
)
from combat.data import BUCKETS, POTION_GROUPS, potion_group  # noqa: E402
from common import LearnError  # noqa: E402
from weights import out_path  # noqa: E402
from workers import built  # noqa: E402

script = common.app()
ENVS = ("SL", "NoSL")


def param_breakdown(model: torch.nn.Module) -> dict[str, int]:
    emb = 0
    core = 0
    for name, p in model.named_parameters():
        c = p.numel()
        if (
            not name.startswith(("body", "head", "potion_head", "loop", "blocks"))
            and "_phi" not in name
            and "_scalars" not in name
            and p.ndim == 2
            and name.endswith(".weight")
        ):
            emb += c
        else:
            core += c
    return {"total": emb + core, "embeddings": emb, "core": core}


def build_group_matrix(device: torch.device) -> torch.Tensor:
    """Matrix M of shape (1 + BUCKETS, POTION_GROUPS) mapping winning bucket c -> its potion group."""
    m = torch.zeros(1 + BUCKETS, POTION_GROUPS, device=device)
    for c in range(1, 1 + BUCKETS):
        m[c, int(potion_group(torch.tensor(c)))] = 1.0
    return m


def combat_distill_loss(
    s_out: tuple[torch.Tensor, torch.Tensor],
    t_probs: torch.Tensor,
    t_pot_probs: torch.Tensor,
    t_group_w: torch.Tensor,
    b: Batch,
) -> torch.Tensor:
    """Per-sample soft distillation loss on the same scale as combat.net.loss.

    Matches both the (1 + BUCKETS) ending distribution and every potion group's held-potion
    use probabilities weighted by the teacher's probability mass in each winning bucket group.
    """
    s_logits, s_potions = s_out
    s_log_probs = F.log_softmax(s_logits, dim=1)
    ce_soft = -(t_probs * s_log_probs).sum(1)
    g_cnt = s_potions.shape[1]
    idx = b.potions[:, None, :].expand(-1, g_cnt, -1)
    s_p = s_potions.gather(2, idx)
    t_p = t_pot_probs.gather(2, idx)
    pot_bce = F.binary_cross_entropy_with_logits(s_p, t_p, reduction="none")
    pot_soft = (pot_bce * b.potion_mask[:, None, :] * t_group_w[:, :, None]).sum(dim=(1, 2))
    return ce_soft + POTION_WEIGHT * pot_soft


def dynamics_step_loss(step_preds: list[torch.Tensor], samples: list[dict]) -> torch.Tensor:
    """Step-aligned 4-target dynamics loss across steps k = 1..K.

    Each step_preds[k] has shape (B, 4): [hp_loss, dead_logit, enemy_hp_ratio_logit, over_logit].
    Targets from data.dynamics_targets have shape (B, K, 4): (hp_loss, dead, enemy_ratio, over),
    with negative values masking unobserved entries.
    """
    K = len(step_preds)
    stacked_pred = torch.stack(step_preds, dim=1)  # (B, K, 4)
    tgt = stacked_pred.new_tensor([s["dynamics"][:K] for s in samples])  # (B, K, 4)

    hp_pred, dead_logit, enemy_logit, over_logit = stacked_pred.unbind(-1)
    hp_tgt, dead_tgt, enemy_tgt, over_tgt = tgt.unbind(-1)

    valid_step = dead_tgt >= 0
    valid_enemy = enemy_tgt >= 0

    hp_err = F.smooth_l1_loss(hp_pred, hp_tgt, beta=0.1, reduction="none") * valid_step
    dead_err = F.binary_cross_entropy_with_logits(dead_logit, dead_tgt.clamp_min(0), reduction="none") * valid_step
    over_err = F.binary_cross_entropy_with_logits(over_logit, over_tgt.clamp_min(0), reduction="none") * valid_step
    enemy_pred = torch.sigmoid(enemy_logit)
    enemy_err = F.smooth_l1_loss(enemy_pred, enemy_tgt.clamp_min(0), beta=0.1, reduction="none") * valid_enemy

    per_sample = (hp_err + dead_err + 0.5 * over_err).sum(1) / valid_step.sum(1).clamp_min(1)
    per_sample = per_sample + enemy_err.sum(1) / valid_enemy.sum(1).clamp_min(1)
    return per_sample


def flat_forward_with_dropout(model: Net, dropout: float, *inputs):
    if dropout <= 0.0 or not model.training:
        return model(*inputs)
    z = F.dropout(model.encode_features(*inputs), p=dropout * 0.5, training=True)
    for layer in model.body:
        z = layer(z)
        if isinstance(layer, torch.nn.ReLU):
            z = F.dropout(z, p=dropout, training=True)
    return model.predictions(z, inputs[spec.INPUTS.index("player")])


def build_model(
    arch: str,
    sizes: dict[str, int],
    *,
    dim: int,
    hidden: int,
    body: int,
    loop_hidden: int,
    steps: int,
    dropout: float,
) -> Net:
    if arch == "tiny-loop":
        return CompactLoopNet(sizes, dim=dim, hidden=hidden, body=body, loop_hidden=loop_hidden, steps=steps, dropout=dropout)
    if arch == "tiny-untied":
        return CompactUntiedNet(sizes, dim=dim, hidden=hidden, body=body, block_hidden=loop_hidden, steps=steps, dropout=dropout)
    if arch == "tiny-flat":
        return Net(sizes, dim=dim, hidden=hidden, body=body)
    if arch == "big-flat":
        return Net(sizes)
    raise LearnError(f"unknown arch {arch}: expected tiny-loop, tiny-untied, tiny-flat, or big-flat")


def deep_step_weights(k_steps: int) -> list[float]:
    if k_steps <= 1:
        return [1.0]
    # Geometric ramp ending at 1.0 so final step dominates while earlier steps remain calibrated.
    raw = [0.4 ** (k_steps - 1 - k) for k in range(k_steps)]
    s = sum(raw)
    return [w / s for w in raw]


@script.command()
def main(
    list_: Annotated[str, typer.Option("--list", help="PREFIX for PREFIX-logs.txt and PREFIX-recs.txt")],
    name: Annotated[str, typer.Option(help="the net's name")],
    encoder: Annotated[str, typer.Option(help="encoder command")],
    arch: Annotated[str, typer.Option("--arch", help="tiny-loop | tiny-untied | tiny-flat | big-flat")] = "tiny-loop",
    out: Annotated[str | None, typer.Option(help="output JSON path (also writes .json.gz)")] = None,
    distill_c: Annotated[str | None, typer.Option("--distill-c", help="optional teacher combat net (.json/.json.gz) for soft distillation")] = None,
    distill_weight: Annotated[float, typer.Option("--distill-weight", help="weight of soft teacher distillation vs real labels (0..1)")] = 0.85,
    asc_upsample: Annotated[int, typer.Option("--asc-upsample", help="post-split train upsampling factor for ascension>0 samples")] = 1,
    eval_list: Annotated[str | None, typer.Option("--eval-list", help="fixed external eval list prefix")] = None,
    max_runs: Annotated[int, typer.Option("--max-runs", help="optional cap on unique runs from --list (0=all)")] = 0,
    dim: int = 24,
    hidden: int = 48,
    body: int = 128,
    loop_hidden: int = 192,
    steps: int = 4,
    aux_weight: float = 0.25,
    deep_sup: bool = True,
    seed: int = 0,
    workers: int = 0,
    max_epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1e-3,
    min_lr: float = 2e-5,
    weight_decay: float = 1e-2,
    dropout: float = 0.15,
    ema_decay: float = 0.995,
    eval_ks: Annotated[str, typer.Option("--eval-ks", help="comma-separated test-time K values for tiny-loop")] = "1,2,3,4,6,8",
    export_extra_k: Annotated[int, typer.Option("--export-extra-k", help="if >0 and tiny-loop, also export same weights unrolled to this K")] = 0,
) -> None:
    t0 = time.perf_counter()
    out_file = out_path(name, out)
    torch.manual_seed(seed)
    random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    logger.info("arch={} device={}", arch, torch.cuda.get_device_name(0) if device == "cuda" else device)

    is_stepped = arch in ("tiny-loop", "tiny-untied")
    dyn_steps = steps if (is_stepped and aux_weight > 0.0) else 0

    reader = common.Encoder(encoder)
    if reader.hello["lags"] != spec.LAGS:
        raise LearnError(f"encoder lags {reader.hello['lags']} != net {spec.LAGS}")
    samples, skipped = data.read(*common.train_lists(list_), reader, workers, dynamics_steps=dyn_steps)
    if max_runs > 0:
        keep_keys = sorted({s["key"] for s in samples})[:max_runs]
        keep_set = set(keep_keys)
        samples = [s for s in samples if s["key"] in keep_set]
    train = [s for s in samples if not data.held_out(s["run"])]
    test = [s for s in samples if data.held_out(s["run"])]
    test_a10 = [s for s in test if s.get("ascension", 0) > 0]
    if asc_upsample > 1:
        a10_tr = [s for s in train if s.get("ascension", 0) > 0]
        if a10_tr:
            train = train + a10_tr * (asc_upsample - 1)
            logger.info("upsampled {} A10 train samples {}x -> train={}, test_a10={}", len(a10_tr), asc_upsample, len(train), len(test_a10))
    if not train or not test:
        raise LearnError(f"{len(train)} train and {len(test)} held-out samples: too few runs")
    logger.info(
        "{} round starts from {} runs ({} skipped); train={}, valid={}",
        len(samples), len({s["key"] for s in samples}), skipped, len(train), len(test),
    )

    eval_samples = None
    if eval_list:
        eval_samples, e_skip = data.read(*common.lists(eval_list), reader, workers)
        logger.info("external eval_list: {} samples from {} runs ({} skipped)", len(eval_samples), len({s["key"] for s in eval_samples}), e_skip)
    reader.close()

    tables = game_ids.combat_tables()
    sizes = {t: len(ids) for t, ids in tables.items()}
    index = {t: {i: k for k, i in enumerate(ids)} for t, ids in tables.items()}
    build = functools.partial(Batch, index=index, device="cpu")

    def batches(part, shuffle):
        order = random.sample(range(len(part)), len(part)) if shuffle else list(range(len(part)))
        parts = ([part[k] for k in order[i : i + batch_size]] for i in range(0, len(order), batch_size))
        yield from built(build, parts, device, workers)

    teacher_c = None
    teacher_c_name = None
    group_mat = build_group_matrix(torch.device(device))
    if distill_c:
        tp = Path(distill_c)
        raw_t = gzip.decompress(tp.read_bytes()) if tp.suffix == ".gz" else tp.read_bytes()
        t_meta = json.loads(raw_t.decode("utf-8"))
        if t_meta["vocab"] != tables:
            raise LearnError(f"--distill-c {distill_c} vocab mismatch")
        ts = t_meta.get("trained", {}).get("settings", {})
        teacher_c = Net(sizes, dim=ts.get("dim"), hidden=ts.get("hidden"), body=ts.get("body"))
        teacher_c.load_state_dict(export.weights(t_meta, teacher_c), strict=True)
        teacher_c.eval().to(device)
        for p in teacher_c.parameters():
            p.requires_grad_(False)
        teacher_c_name = t_meta["name"]
        logger.info("loaded distill teacher C: {} (params={:,}, weight={})", teacher_c_name, sum(p.numel() for p in teacher_c.parameters()), distill_weight)

    def eval_losses(m, part):
        m.eval()
        tot_h = 0.0
        tot_d = 0.0
        with torch.no_grad():
            for b in batches(part, False):
                inp = b.inputs()
                out_m = m(*inp)
                tot_h += float(hard_loss(out_m, b).sum())
                if teacher_c is not None:
                    tl, tp_l = teacher_c(*inp)
                    t_pr = torch.softmax(tl, dim=1)
                    t_pp = torch.sigmoid(tp_l)
                    t_gw = t_pr @ group_mat
                    tot_d += float(combat_distill_loss(out_m, t_pr, t_pp, t_gw, b).sum())
        n = len(part)
        return tot_h / n, (tot_d / n if teacher_c is not None else 0.0)

    def eval_hard_loss(m, part):
        return eval_losses(m, part)[0]

    if teacher_c is not None:
        t_valid_h, t_valid_ent = eval_losses(teacher_c, test)
        t_msg = f"TEACHER C ({teacher_c_name}) valid hard={t_valid_h:.4f} self_ent={t_valid_ent:.4f}"
        if eval_samples is not None:
            t_ext_h, _ = eval_losses(teacher_c, eval_samples)
            t_msg += f" | ext hard={t_ext_h:.4f}"
        logger.info(t_msg)

    model = build_model(arch, sizes, dim=dim, hidden=hidden, body=body, loop_hidden=loop_hidden, steps=steps, dropout=dropout).to(device)
    pinfo = param_breakdown(model)
    logger.info("params: total={:,} (core={:,}, embeddings={:,})", pinfo["total"], pinfo["core"], pinfo["embeddings"])

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    trainable = list(model.parameters())
    dyn_head = None
    if dyn_steps > 0:
        # Shared per-step dynamics probe: training only, excluded from ONNX export.
        dyn_head = torch.nn.Linear(model.body_dim, 4).to(device)
        trainable.extend(dyn_head.parameters())

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train) / batch_size)
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 15))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (min_lr / lr) + (1.0 - min_lr / lr) * cosine

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    step_weights = deep_step_weights(steps) if (is_stepped and deep_sup) else None

    best, best_state, best_tag = math.inf, None, ""
    global_step = 0
    player_idx = spec.INPUTS.index("player")
    for epoch in range(max_epochs):
        model.train()
        order = random.sample(range(len(train)), len(train))
        for i in range(0, len(order), batch_size):
            chunk = [train[k] for k in order[i : i + batch_size]]
            b = Batch(chunk, index, device)
            inp = b.inputs()
            player = b.tensors[player_idx]
            t_pr = t_pp = t_gw = None
            if teacher_c is not None and distill_weight > 0.0:
                with torch.no_grad():
                    tl, tp_l = teacher_c(*inp)
                    t_pr = torch.softmax(tl, dim=1)
                    t_pp = torch.sigmoid(tp_l)
                    t_gw = t_pr @ group_mat

            def step_obj(out_pred):
                hl = hard_loss(out_pred, b)
                if t_pr is not None:
                    dl = combat_distill_loss(out_pred, t_pr, t_pp, t_gw, b)
                    return (1.0 - distill_weight) * hl + distill_weight * dl
                return hl

            if is_stepped:
                h_list = model.encode_steps(*inp)
                if step_weights is not None:
                    per_s = sum(w * step_obj(model.predictions(h_k, player)) for w, h_k in zip(step_weights, h_list, strict=True))
                else:
                    per_s = step_obj(model.predictions(h_list[-1], player))
                if dyn_head is not None:
                    dyn_preds = [dyn_head(h_k) for h_k in h_list]
                    per_s = per_s + aux_weight * dynamics_step_loss(dyn_preds, chunk)
            else:
                out_preds = flat_forward_with_dropout(model, dropout, *inp)
                per_s = step_obj(out_preds)

            step_loss = per_s.mean()
            opt.zero_grad()
            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            global_step += 1

            d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm, alpha=1.0 - d)

        raw_loss, raw_dist = eval_losses(model, test)
        ema_loss, ema_dist = eval_losses(ema_model, test)
        raw_sel = (1.0 - distill_weight) * raw_loss + distill_weight * raw_dist if teacher_c is not None else raw_loss
        ema_sel = (1.0 - distill_weight) * ema_loss + distill_weight * ema_dist if teacher_c is not None else ema_loss
        dist_msg = f" (dist raw={raw_dist:.4f} ema={ema_dist:.4f})" if teacher_c is not None else ""
        ext_msg = ""
        if eval_samples is not None:
            er = eval_hard_loss(model, eval_samples)
            ee = eval_hard_loss(ema_model, eval_samples)
            ext_msg = f" | ext raw={er:.4f} ema={ee:.4f}"
        if test_a10:
            a10_h, a10_d = eval_losses(ema_model, test_a10)
            ext_msg += f" | a10 hard={a10_h:.4f} dist={a10_d:.4f}"
        logger.info("epoch {:2d} (lr={:.2e}): valid raw={:.4f} ema={:.4f}{}{}", epoch, sched.get_last_lr()[0], raw_loss, ema_loss, dist_msg, ext_msg)

        for tag, cand, val in (("raw", model, raw_sel), ("ema", ema_model, ema_sel)):
            if val < best - 1e-4:
                best = val
                best_tag = f"e{epoch}-{tag}"
                best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}

    logger.info("selected best checkpoint {} with valid loss {:.4f}", best_tag, best)
    model.load_state_dict(best_state)
    model.eval()
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0

    envs = [e for e in ENVS if any(s["env"] == e for s in samples)]
    env = "+".join(envs)

    fit = {
        "env": env,
        "runs": len({s["key"] for s in samples}),
        "held_out_runs": len({s["key"] for s in test}),
        "samples": len(samples),
        "held_out_samples": len(test),
        "vocab": sizes,
        "params": pinfo,
        "peak_vram_mib": round(peak_vram_mib, 2),
        "train_seconds": round(time.perf_counter() - t0, 2),
        **report.summary(model, test, batches(test, False), train),
        "held_out_loss_by_env": {e: eval_hard_loss(model, [s for s in test if s["env"] == e]) for e in envs},
    }

    if eval_samples is not None:
        esum = report.summary(model, eval_samples, batches(eval_samples, False), train)
        fit["external_eval"] = {
            "runs": len({s["key"] for s in eval_samples}),
            "samples": len(eval_samples),
            "loss": eval_hard_loss(model, eval_samples),
            "all": esum["held_out"],
            "by_room": esum["by_room"],
            "by_hp": esum["by_hp"],
        }
        ho = esum["held_out"]
        br = esum["by_room"]
        logger.info(
            "EXT EVAL | loss={:.4f} | CE={:.4f} | Monster={:.4f} Elite={:.4f} Boss={:.4f} (auc={:.3f} rank={:.3f})",
            fit["external_eval"]["loss"], ho["ce"],
            br["Monster"]["ce"], br["Elite"]["ce"], br["Boss"]["ce"],
            br["Boss"]["auc_death"], br["Boss"]["rank_lost"],
        )

    # Test-time compute scaling sweep for tiny-loop
    if arch == "tiny-loop" and eval_samples is not None and eval_ks:
        ks = [int(x.strip()) for x in eval_ks.split(",") if x.strip()]
        scaling = {}
        orig_k = model.steps
        for k in ks:
            model.steps = k
            k_loss = eval_hard_loss(model, eval_samples)
            ksum = report.summary(model, eval_samples, batches(eval_samples, False), train)
            kbr = ksum["by_room"]
            scaling[str(k)] = {
                "loss": round(k_loss, 5),
                "ce": round(ksum["held_out"]["ce"], 5),
                "monster_ce": round(kbr["Monster"]["ce"], 5),
                "elite_ce": round(kbr["Elite"]["ce"], 5),
                "boss_ce": round(kbr["Boss"]["ce"], 5),
                "boss_auc": round(kbr["Boss"]["auc_death"], 4),
                "boss_rank": round(kbr["Boss"]["rank_lost"], 4),
            }
            logger.info(
                "TEST-TIME K={} | loss={:.4f} | CE={:.4f} | M={:.4f} E={:.4f} B={:.4f} (auc={:.3f} rank={:.3f})",
                k, k_loss, ksum["held_out"]["ce"],
                kbr["Monster"]["ce"], kbr["Elite"]["ce"], kbr["Boss"]["ce"],
                kbr["Boss"]["auc_death"], kbr["Boss"]["rank_lost"],
            )
        model.steps = orig_k
        fit["test_time_scaling"] = scaling

    kept = [s for s in test if "obs" in s]
    if not kept:
        raise LearnError("no held-out samples kept obs for simulator self-tests")

    settings = {
        "arch": arch, "epochs": max_epochs, "batch": batch_size, "lr": lr, "min_lr": min_lr,
        "weight_decay": weight_decay, "dropout": dropout, "ema_decay": ema_decay,
        "best_tag": best_tag, "potion_weight": POTION_WEIGHT,
        "dim": model.dim, "hidden": model.hidden, "body": model.body_dim,
        "steps": steps if is_stepped else 1, "loop_hidden": loop_hidden if is_stepped else 0,
        "aux_weight": aux_weight if dyn_steps > 0 else 0.0, "deep_sup": deep_sup if is_stepped else False,
        "distill_c": teacher_c_name, "distill_weight": distill_weight if teacher_c is not None else 0.0,
        "max_runs": max_runs,
    }
    trained = common.trained(list_, None, seed, max_epochs, settings, reader)

    def write_net(net_model, net_name: str, target_path: Path, extra_settings: dict | None = None):
        tr = copy.deepcopy(trained)
        if extra_settings:
            tr["settings"].update(extra_settings)
        nf = export.net_file(net_name, env, tables, net_model, kept, fit, seed, tr)
        onnx.checker.check_model(onnx.load_from_string(base64.b64decode(nf["onnx"])))
        # Verify weights round-trip
        reloaded = export.weights(nf, net_model)
        for k_name, p_val in net_model.named_parameters():
            if not torch.allclose(p_val.detach().cpu(), reloaded[k_name], atol=1e-6):
                raise LearnError(f"ONNX weight round-trip mismatch on {k_name}")
        payload = (json.dumps(nf) + "\n").encode("utf-8")
        gz_payload = gzip.compress(payload, compresslevel=6, mtime=0)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(payload)
        gz_path = target_path.with_name(target_path.name + ".gz")
        gz_path.write_bytes(gz_payload)
        logger.info(
            "wrote {} ({:.2f} MB raw, {:.2f} MB gz, {} tests, peak VRAM {:.1f} MiB)",
            target_path, len(payload) / 1e6, len(gz_payload) / 1e6, len(nf["tests"]), peak_vram_mib,
        )
        return len(payload), len(gz_payload)

    raw_b, gz_b = write_net(model, name, out_file)
    fit["size_bytes"] = {"raw": raw_b, "gz": gz_b}
    if arch == "tiny-loop" and export_extra_k > 0 and export_extra_k != steps:
        model.steps = export_extra_k
        extra_name = f"{name}-k{export_extra_k}"
        extra_path = out_file.with_name(f"{out_file.stem}-k{export_extra_k}.json")
        write_net(model, extra_name, extra_path, {"steps": export_extra_k, "trained_steps": steps})
        model.steps = steps

    summary_out = {k: v for k, v in fit.items() if k not in ("by_encounter", "by_potion")}
    out_file.with_suffix(".summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    common.run(script)
