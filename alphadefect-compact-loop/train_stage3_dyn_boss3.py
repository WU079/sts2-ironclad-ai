"""Stage 3 Trainer: Dynamic Loop (K=3->4) + Candidate-Action Feedback Loop + Targeted Act 3 Boss #1 Reinforcement.

Warm-starts seamlessly (zero-init invariance <4e-6) from our Stage-2 57.0% CompactLoopADNet checkpoint:
  1. Candidate-Action Feedback Loop inside Loop 4 (fb_a/fb_b/fb_c/fb_p): feeds Loop 3's draft
     probabilities, margins, entropy, and |v_3 - v_2| back into token hidden states & candidates.
  2. Dynamic Loop Escalation (esc_head + 3-signal rule on H_3, margin_3, |v_3 - v_2|): trained
     to identify hard frames where Loop 3 erred or had high KL; Loop 4 gets 2.0x hard-focus weight
     specifically on those frames!
  3. Targeted Act 3 Boss #1 Reinforcement:
     - Harvests real Act 3 Boss #1 snapshots (especially student-loss snapshots!) during full A10 DAgger runs.
     - Runs dedicated back-to-back Act 3 Double-Boss Arena Drills (`mode="combat"`, `mode_as=MODE_RUN`)
       every single cycle, combining Teacher GPU Soft-KL correction + gentle self-play outcome reinforcement
       on winning Boss #1 survival lines!
     - Also upweights Act 3 Boss #1 (3.0x) and Act 2 Pre-Boss (2.0x) frames inside the full-run DAgger loss.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO115 = ROOT / "AlphaDefect-Public" / "game-v0.115.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO115 / "python"))

from sts2env import EngineError, VecEnv  # noqa: E402
from sts2rl.actor import MODE_RUN  # noqa: E402
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, macro_rows  # noqa: E402
from sts2rl.model import packed_meta, use_tf32  # noqa: E402

from collect_distill_data import load_seeds, load_teacher, teacher_label_ragged  # noqa: E402
from compact_loop_ad import CompactLoopADNet, load_student, save_student  # noqa: E402
from train_compact_ad import extract_cand_slice, load_bundle, update_ema  # noqa: E402


class RichChunkPool:
    """Bounded FIFO ring buffer supporting stage-aware weighting + optional RL win-action bonus."""

    def __init__(
        self,
        max_frames: int,
        macro_w: float = 2.5,
        disagree_w: float = 2.0,
        act2_pre_w: float = 2.0,
        act3_b1_w: float = 3.0,
    ):
        self.max_frames = max_frames
        self.macro_w = macro_w
        self.disagree_w = disagree_w
        self.act2_pre_w = act2_pre_w
        self.act3_b1_w = act3_b1_w
        self.chunks: deque[dict] = deque()
        self.total_frames = 0

    def add(
        self,
        rg: Ragged,
        tlog: np.ndarray,
        tval: np.ndarray,
        stag: np.ndarray,
        *,
        taken_act: np.ndarray | None = None,
        rl_bonus_w: np.ndarray | None = None,
        is_boss3_arena: bool = False,
    ) -> None:
        n = len(rg)
        if n == 0:
            return
        mac = macro_rows(rg.header, rg.modes())
        act = rg.header[:, 6]
        floor = rg.header[:, 7]
        in_comb = rg.header[:, 11] > 0
        boss_won = rg.header[:, 24]

        w = np.ones(n, dtype=np.float32)
        w[mac] *= self.macro_w
        w[stag == 2] *= self.disagree_w
        if is_boss3_arena:
            # Arena frames are pure Act 3 Double-Boss; emphasize Boss #1 stage (boss_won == 0)
            b1_mask = (boss_won == 0)
            w[b1_mask] *= 1.5
        else:
            act2_pre = (act == 1) & in_comb & (floor <= 31)
            act3_b1 = (act == 2) & in_comb & (floor >= 47) & (boss_won == 0)
            w[act2_pre] *= self.act2_pre_w
            w[act3_b1] *= self.act3_b1_w

        sp = np.sqrt(w).astype(np.float64)
        sp /= sp.sum()
        eff_w = (w / (sp * n)).astype(np.float32)

        if taken_act is None:
            taken_act = np.zeros(n, dtype=np.int32)
        if rl_bonus_w is None:
            rl_bonus_w = np.zeros(n, dtype=np.float32)

        self.chunks.append({
            "rg": rg,
            "tlog": tlog,
            "tval": tval,
            "stag": stag,
            "eff_w": eff_w,
            "sp": sp,
            "taken_act": taken_act.astype(np.int32),
            "rl_bonus_w": rl_bonus_w.astype(np.float32),
            "n": n,
        })
        self.total_frames += n
        while len(self.chunks) > 1 and self.total_frames > self.max_frames:
            old = self.chunks.popleft()
            self.total_frames -= old["n"]

    def sample_batch_cpu(self, batch_size: int, rng: np.random.Generator, use_packed: bool):
        ns = np.array([c["n"] for c in self.chunks], dtype=np.float64)
        probs = ns / ns.sum()
        counts = rng.multinomial(batch_size, probs)
        rgs, tls, tvs, sws, tacts, rlw = [], [], [], [], [], []
        for c, k in zip(self.chunks, counts):
            if k <= 0:
                continue
            k = min(int(k), c["n"])
            idx = rng.choice(c["n"], size=k, replace=False, p=c["sp"])
            idx.sort()
            rgs.append(c["rg"].select(idx))
            tls.append(extract_cand_slice(c["tlog"], c["rg"].cand_off, idx).astype(np.float32))
            tvs.append(c["tval"][idx].astype(np.float32))
            sws.append(c["eff_w"][idx].astype(np.float32))
            tacts.append(c["taken_act"][idx])
            rlw.append(c["rl_bonus_w"][idx])
        rg_b = Ragged.concat(rgs) if len(rgs) > 1 else rgs[0]
        bt = collate_ragged(rg_b, attend=False)
        pm = packed_meta(bt.core_idx, bt.core_mask) if use_packed else {}
        return bt, pm, np.concatenate(tls), np.concatenate(tvs), np.concatenate(sws), np.concatenate(tacts), np.concatenate(rlw)


@torch.no_grad()
def collect_full_wave_with_snaps(
    env: VecEnv,
    actor_net: CompactLoopADNet,
    teacher,
    seeds: list[str],
    vocab: list[str],
    dev: torch.device,
    temp: float = 0.0,
    rng: np.random.Generator | None = None,
):
    """Collect full A10 runs while harvesting real Act 3 Boss #1 snapshots (tagging Boss #1 losses!)."""
    actor_net.eval()
    task_idx = 0
    obs_buf = []
    student_acts = []
    harvested_snaps: list[dict] = []

    wins = 0
    done_runs = 0
    stuck_runs = 0
    b3_entries = 0
    b3_b1_deaths = 0
    floors = []
    steps = {}
    fight0 = {}
    snap_of = {}
    b3_snap_of = {}
    cur_obs = {}
    t0 = time.time()

    def launch(i: int):
        nonlocal task_idx
        if task_idx >= len(seeds):
            return
        sd = seeds[task_idx]
        task_idx += 1
        steps[i] = 0
        fight0[i] = 0
        snap_of.pop(i, None)
        b3_snap_of.pop(i, None)
        env.send(i, {
            "op": "reset",
            "mode": "run",
            "character": "IRONCLAD",
            "ascension": 10,
            "seed": sd,
            "snapshots": True,
            "obs_format": 28,
            "route_summary": True,
            "loop_cut": True,
            "stall_turns": 20,
        })

    def finish_run(i: int, won: bool, stuck: bool, flr: int, act: int, boss_won: int):
        nonlocal wins, done_runs, stuck_runs, b3_b1_deaths
        done_runs += 1
        if won:
            wins += 1
        if stuck:
            stuck_runs += 1
        floors.append(flr)
        b3 = b3_snap_of.pop(i, None)
        if b3 is not None:
            died_b1 = (not won) and (act == 2) and (boss_won == 0)
            if died_b1:
                b3_b1_deaths += 1
            b3["died_b1"] = died_b1
            b3["won_run"] = won
            harvested_snaps.append(b3)
        launch(i)

    def handle_obs(i: int, o):
        nonlocal b3_entries
        if isinstance(o, EngineError):
            finish_run(i, False, True, 0, 0, 0)
            return
        if o.extra:
            if "snapshot" in o.extra:
                snap_of[i] = o.extra["snapshot"]
            if "combat" in o.extra:
                c = o.extra["combat"]
                if c.get("room") == "Boss" and c.get("act") == 2 and i not in b3_snap_of and snap_of.get(i):
                    nxt_id = int(o.header[17])
                    if 0 < nxt_id < len(vocab):
                        b3_entries += 1
                        b3_snap_of[i] = {
                            "encounter": c["encounter"],
                            "next_encounter": vocab[nxt_id],
                            "snap": snap_of[i],
                            "hp": c.get("hp", 0),
                            "max_hp": c.get("max_hp", 80),
                        }
        if o.done or o.stuck or o.num_actions == 0:
            finish_run(i, bool(o.victory), bool(o.stuck), int(o.floor), int(o.act), int(o.header[24]))
            return
        steps[i] += 1
        if not o.in_combat:
            fight0[i] = steps[i]
        elif steps[i] - fight0[i] > 800 or steps[i] > 10000:
            finish_run(i, False, True, int(o.floor), int(o.act), int(o.header[24]))
            return
        cur_obs[i] = o

    for i in range(len(env)):
        launch(i)

    while env.pending or cur_obs:
        for i, o in env.recv_ready(timeout=1.0):
            handle_obs(i, o)
        deadline = time.time() + 0.002
        while cur_obs and env.pending and time.time() < deadline:
            for i, o in env.recv_ready(timeout=max(0.0, deadline - time.time())):
                handle_obs(i, o)
        if not cur_obs:
            continue
        ids = list(cur_obs)
        batch_obs = [cur_obs.pop(i) for i in ids]
        rg_step = Ragged.from_obs(batch_obs, np.full(len(ids), MODE_RUN, dtype=np.int64))
        bt = collate_ragged(rg_step, attend=False)
        b = bt.to(dev)
        if dev.type == "cuda":
            b.update({k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v)
                      for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg, _ = actor_net.forward_infer(b)
        lg_np = lg.float().cpu().numpy()
        for k, (i, o) in enumerate(zip(ids, batch_obs)):
            m = o.num_actions
            row = lg_np[k, :m]
            greedy_act = int(np.argmax(row))
            if temp > 0 and m > 1 and rng is not None:
                sh = (row - np.max(row)) / temp
                pr = np.exp(sh)
                pr /= pr.sum()
                act = int(rng.choice(m, p=pr))
            else:
                act = greedy_act
            if m >= 2:
                obs_buf.append(o)
                student_acts.append(greedy_act)
            env.send_step(i, act)

    dt_roll = time.time() - t0
    rg_all = Ragged.from_obs(obs_buf, np.full(len(obs_buf), MODE_RUN, dtype=np.int64))
    del obs_buf

    t_lbl = time.time()
    t_cand_logits, t_vals = teacher_label_ragged(teacher, rg_all, dev, batch_size=256)
    s_acts = np.asarray(student_acts, dtype=np.int32)
    stag = np.ones(len(rg_all), dtype=np.uint8)
    for idx in range(len(rg_all)):
        c0, c1 = int(rg_all.cand_off[idx]), int(rg_all.cand_off[idx + 1])
        if s_acts[idx] != int(np.argmax(t_cand_logits[c0:c1])):
            stag[idx] = 2
    dt_lbl = time.time() - t_lbl
    stats = {
        "runs": done_runs,
        "wins": wins,
        "win_rate": round(100.0 * wins / max(1, done_runs), 2),
        "avg_floor": round(float(np.mean(floors)), 2) if floors else 0.0,
        "b3_entries": b3_entries,
        "b3_b1_deaths": b3_b1_deaths,
        "frames": len(rg_all),
        "disagree_pct": round(100.0 * float((stag == 2).mean()), 2),
        "roll_s": round(dt_roll, 1),
        "label_s": round(dt_lbl, 1),
    }
    return rg_all, t_cand_logits, t_vals, stag, harvested_snaps, stats


@torch.no_grad()
def collect_boss3_arena(
    env: VecEnv,
    actor_net: CompactLoopADNet,
    teacher,
    snaps: list[dict],
    cyc_id: int,
    dev: torch.device,
    temp: float = 0.25,
    rng: np.random.Generator | None = None,
):
    """Dedicated Act 3 Double-Boss Arena Drills with Teacher Soft-KL + Winning-Line Self-Play Bonus."""
    actor_net.eval()
    task_idx = 0
    obs_buf = []
    taken_acts = []
    greedy_acts = []
    rl_bonus_w = []  # >0 on winning Boss #1 survival trajectories!

    per_env_obs = {i: [] for i in range(len(env))}
    per_env_taken = {i: [] for i in range(len(env))}
    per_env_greedy = {i: [] for i in range(len(env))}
    per_env_stage2 = {i: False for i in range(len(env))}
    per_env_steps = {i: 0 for i in range(len(env))}
    cur_obs = {}

    done_fights = 0
    beat_b1 = 0
    beat_both = 0
    t0 = time.time()

    def launch(i: int):
        nonlocal task_idx
        if task_idx >= len(snaps):
            return
        sp = snaps[task_idx]
        k = task_idx
        task_idx += 1
        per_env_obs[i] = []
        per_env_taken[i] = []
        per_env_greedy[i] = []
        per_env_stage2[i] = False
        per_env_steps[i] = 0
        spec = {
            "character": "IRONCLAD",
            "ascension": 10,
            "seed": f"B3C{cyc_id:02d}_{k:04d}",
            "act": 2,
            "encounter": sp["encounter"],
            "room": "Boss",
            "next_encounter": sp["next_encounter"],
            "player_snapshot": sp["snap"],
        }
        env.send(i, {
            "op": "reset",
            "mode": "combat",
            "spec": spec,
            "obs_format": 28,
            "loop_cut": True,
            "stall_turns": 20,
        })

    def flush_env(i: int, won_both: bool, beat_first: bool):
        nonlocal done_fights, beat_b1, beat_both
        done_fights += 1
        if beat_first:
            beat_b1 += 1
        if won_both:
            beat_both += 1
        # Assign gentle outcome reinforcement weight for winning lines (especially Boss #1 survival + full double-boss clear!)
        w_out = 0.20 if won_both else (0.10 if beat_first else 0.0)
        n_f = len(per_env_obs[i])
        if n_f > 0:
            obs_buf.extend(per_env_obs[i])
            taken_acts.extend(per_env_taken[i])
            greedy_acts.extend(per_env_greedy[i])
            rl_bonus_w.extend([w_out] * n_f)
        launch(i)

    def handle_obs(i: int, o):
        if isinstance(o, EngineError):
            flush_env(i, False, per_env_stage2[i])
            return
        if len(o.header) > 23 and int(o.header[23]) >= 1:
            per_env_stage2[i] = True
        if o.done or o.stuck or o.num_actions == 0:
            won_both = bool(o.victory)
            beat_first = won_both or per_env_stage2[i]
            flush_env(i, won_both, beat_first)
            return
        per_env_steps[i] += 1
        if per_env_steps[i] > 800:
            flush_env(i, False, per_env_stage2[i])
            return
        cur_obs[i] = o

    for i in range(len(env)):
        launch(i)

    while env.pending or cur_obs:
        for i, o in env.recv_ready(timeout=1.0):
            handle_obs(i, o)
        deadline = time.time() + 0.002
        while cur_obs and env.pending and time.time() < deadline:
            for i, o in env.recv_ready(timeout=max(0.0, deadline - time.time())):
                handle_obs(i, o)
        if not cur_obs:
            continue
        ids = list(cur_obs)
        batch_obs = [cur_obs.pop(i) for i in ids]
        # CRITICAL: feed MODE_RUN so policy/value sees exact full-run mode embedding!
        rg_step = Ragged.from_obs(batch_obs, np.full(len(ids), MODE_RUN, dtype=np.int64))
        bt = collate_ragged(rg_step, attend=False)
        b = bt.to(dev)
        if dev.type == "cuda":
            b.update({k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v)
                      for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg, _ = actor_net.forward_infer(b)
        lg_np = lg.float().cpu().numpy()
        for k, (i, o) in enumerate(zip(ids, batch_obs)):
            m = o.num_actions
            row = lg_np[k, :m]
            g_act = int(np.argmax(row))
            if temp > 0 and m > 1 and rng is not None:
                sh = (row - np.max(row)) / temp
                pr = np.exp(sh)
                pr /= pr.sum()
                act = int(rng.choice(m, p=pr))
            else:
                act = g_act
            if m >= 2:
                per_env_obs[i].append(o)
                per_env_taken[i].append(act)
                per_env_greedy[i].append(g_act)
            env.send_step(i, act)

    dt_roll = time.time() - t0
    if not obs_buf:
        return None
    rg_all = Ragged.from_obs(obs_buf, np.full(len(obs_buf), MODE_RUN, dtype=np.int64))
    del obs_buf

    t_lbl = time.time()
    t_cand_logits, t_vals = teacher_label_ragged(teacher, rg_all, dev, batch_size=256)
    g_arr = np.asarray(greedy_acts, dtype=np.int32)
    t_arr = np.asarray(taken_acts, dtype=np.int32)
    rl_arr = np.asarray(rl_bonus_w, dtype=np.float32)
    stag = np.ones(len(rg_all), dtype=np.uint8)
    for idx in range(len(rg_all)):
        c0, c1 = int(rg_all.cand_off[idx]), int(rg_all.cand_off[idx + 1])
        t_top = int(np.argmax(t_cand_logits[c0:c1]))
        if g_arr[idx] != t_top:
            stag[idx] = 2
        # Only keep RL outcome bonus where student took a winning action (either agreeing or beating teacher!)
        if rl_arr[idx] > 0 and t_arr[idx] == t_top:
            # Already reinforced by teacher KL; keep half weight to avoid over-sharpening
            rl_arr[idx] *= 0.25
    dt_lbl = time.time() - t_lbl
    stats = {
        "fights": done_fights,
        "beat_b1": beat_b1,
        "beat_b1_pct": round(100.0 * beat_b1 / max(1, done_fights), 1),
        "beat_both": beat_both,
        "beat_both_pct": round(100.0 * beat_both / max(1, done_fights), 1),
        "frames": len(rg_all),
        "disagree_pct": round(100.0 * float((stag == 2).mean()), 2),
        "roll_s": round(dt_roll, 1),
        "label_s": round(dt_lbl, 1),
    }
    return rg_all, t_cand_logits, t_vals, stag, t_arr, rl_arr, stats


def step_distill_loss(
    s_logits: torch.Tensor,
    s_val: torch.Tensor,
    t_logits: torch.Tensor,
    t_val: torch.Tensor,
    sample_w: torch.Tensor,
    soft_temp: float = 2.0,
    soft_w: float = 0.25,
    val_w: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    sl = s_logits.float()
    tl = t_logits.float()
    valid = torch.isfinite(tl)
    t_lp1 = F.log_softmax(tl, dim=-1)
    t_p1 = torch.where(valid, t_lp1.exp(), torch.zeros_like(tl))
    s_lp1 = F.log_softmax(sl, dim=-1)
    kl1 = torch.where(valid, t_p1 * (t_lp1 - s_lp1), torch.zeros_like(tl)).sum(-1)
    if soft_w > 0 and soft_temp > 1.0:
        t_lpT = F.log_softmax(tl / soft_temp, dim=-1)
        t_pT = torch.where(valid, t_lpT.exp(), torch.zeros_like(tl))
        s_lpT = F.log_softmax(sl / soft_temp, dim=-1)
        klT = torch.where(valid, t_pT * (t_lpT - s_lpT), torch.zeros_like(tl)).sum(-1) * (soft_temp * soft_temp)
        kl = kl1 + soft_w * klT
    else:
        kl = kl1
    lv = F.smooth_l1_loss(s_val.float(), t_val.float(), reduction="none")
    w = sample_w / sample_w.mean().clamp(min=1e-6)
    return (w * (kl + val_w * lv)).mean(), kl1.detach()


@torch.no_grad()
def evaluate_val_v2(net: CompactLoopADNet, val_rg: Ragged, val_tlog: np.ndarray, val_tval: np.ndarray, dev: torch.device, batch_size: int = 512, max_n: int = 16384):
    """Evaluate K=3, K=4+Feedback, K3->K4 Error Correction (Fixed vs Broken), and Dynamic Loop stats on val."""
    net.eval()
    n = min(len(val_rg), max_n)
    idx_all = np.linspace(0, len(val_rg) - 1, n, dtype=np.int64)
    k3_kl, k4_kl, k3_ag, k4_ag, v4_mae, macs = [], [], [], [], [], []
    fixed_cnt, broken_cnt, k3_err_cnt = 0, 0, 0
    rule_esc_cnt, rule_ag = 0, []
    lrn_esc_cnt, lrn_ag = 0, []
    for s in range(0, n, batch_size):
        idx = idx_all[s : s + batch_size]
        sub = val_rg.select(idx)
        bt = collate_ragged(sub, attend=False)
        b = bt.to(dev)
        if dev.type == "cuda":
            b.update({k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v)
                      for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
        B = len(idx)
        tl_flat = torch.from_numpy(extract_cand_slice(val_tlog, val_rg.cand_off, idx).astype(np.float32)).to(dev)
        t_lg = torch.full((B, b["width"]), float("-inf"), dtype=torch.float32, device=dev)
        t_lg.index_put_((b["cand_step"], b["cand_slot"]), tl_flat)
        t_v = torch.from_numpy(val_tval[idx].astype(np.float32)).to(dev)
        valid = torch.isfinite(t_lg)
        t_lp = F.log_softmax(t_lg, -1)
        t_p = torch.where(valid, t_lp.exp(), torch.zeros_like(t_lg))
        t_top = t_lg.argmax(-1)

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            res = net.forward_full(b, run_k4=True, dynamic_exit=False)
        lg3, _ = res["k3"]
        lg4, v4 = res["k4"]
        sig = res["signals"]
        s3_lp = F.log_softmax(lg3.float(), -1)
        s4_lp = F.log_softmax(lg4.float(), -1)
        kl3 = torch.where(valid, t_p * (t_lp - s3_lp), torch.zeros_like(t_lg)).sum(-1)
        kl4 = torch.where(valid, t_p * (t_lp - s4_lp), torch.zeros_like(t_lg)).sum(-1)
        p3_top = lg3.float().argmax(-1)
        p4_top = lg4.float().argmax(-1)
        ag3 = (p3_top == t_top)
        ag4 = (p4_top == t_top)

        k3_err_cnt += int((~ag3).sum().item())
        fixed_cnt += int(((~ag3) & ag4).sum().item())
        broken_cnt += int((ag3 & (~ag4)).sum().item())

        # Dynamic Loop simulation (3-signal rule AND learned esc_head)
        esc_rule = (sig["ent"] > net.cfg.dyn_ent_thr) | (sig["margin"] < net.cfg.dyn_margin_thr) | (sig["abs_dv"] > net.cfg.dyn_vdelta_thr)
        rule_esc_cnt += int(esc_rule.sum().item())
        rule_ag.append(torch.where(esc_rule, ag4, ag3).float().cpu())
        if "esc_logit" in sig:
            esc_lrn = torch.sigmoid(sig["esc_logit"].float()) > net.cfg.dyn_esc_thr
            lrn_esc_cnt += int(esc_lrn.sum().item())
            lrn_ag.append(torch.where(esc_lrn, ag4, ag3).float().cpu())

        k3_kl.append(kl3.cpu()); k4_kl.append(kl4.cpu())
        k3_ag.append(ag3.float().cpu()); k4_ag.append(ag4.float().cpu())
        v4_mae.append((v4.float() - t_v).abs().cpu()); macs.append(b["macro"].cpu())

    k3_kl = torch.cat(k3_kl); k4_kl = torch.cat(k4_kl)
    k3_ag = torch.cat(k3_ag); k4_ag = torch.cat(k4_ag)
    v4_mae = torch.cat(v4_mae); mac = torch.cat(macs); comb = ~mac
    return {
        "K3_kl": round(float(k3_kl.mean()), 5),
        "K4_kl": round(float(k4_kl.mean()), 5),
        "K3_top1": round(float(k3_ag.mean()), 4),
        "K4_top1": round(float(k4_ag.mean()), 4),
        "K4_combat": round(float(k4_ag[comb].mean()), 4),
        "K4_macro": round(float(k4_ag[mac].mean()), 4),
        "vMAE": round(float(v4_mae.mean()), 4),
        "k3_err": k3_err_cnt,
        "fixed": fixed_cnt,
        "broken": broken_cnt,
        "net_fix": fixed_cnt - broken_cnt,
        "dyn_rule_esc_pct": round(100.0 * rule_esc_cnt / n, 1),
        "dyn_rule_top1": round(float(torch.cat(rule_ag).mean()), 4),
        "dyn_lrn_esc_pct": round(100.0 * lrn_esc_cnt / n, 1) if lrn_ag else 0.0,
        "dyn_lrn_top1": round(float(torch.cat(lrn_ag).mean()), 4) if lrn_ag else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--anchor", nargs="+", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--seeds-file", required=True)
    ap.add_argument("--seed-start", type=int, default=2350)
    ap.add_argument("--cycles", type=int, default=16)
    ap.add_argument("--runs-per-cycle", type=int, default=80)
    ap.add_argument("--boss3-per-cycle", type=int, default=80)
    ap.add_argument("--steps-per-cycle", type=int, default=600)
    ap.add_argument("--dagger-cap", type=int, default=420000)
    ap.add_argument("--boss3-cap", type=int, default=160000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--fb-lr-mult", type=float, default=3.0, help="Higher LR on new zero-init fb_*/esc_head layers")
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--k3-weight", type=float, default=0.20)
    ap.add_argument("--k4-hard-mult", type=float, default=2.0, help="Extra weight on Loop 4 for frames where Loop 3 erred/uncertain")
    ap.add_argument("--esc-loss-w", type=float, default=0.06)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-fp16", required=True)
    ap.add_argument("--seed", type=int, default=300)
    a = ap.parse_args()

    use_tf32()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Catalog().vocab

    print("=== Loading Teacher & Warm-Starting CompactLoopADNet v2 (cand_feedback=True) ===", flush=True)
    teacher = load_teacher(a.teacher, dev)
    net, _ = load_student(a.init_ckpt, device=dev, eval_loops=4, enable_cand_feedback=True, dynamic_loop=False)
    net.fast = (dev.type == "cuda")
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    br = net.param_breakdown()
    print(f"Student v2: {br['total']:,} params ({br['total']*2/1024/1024:.2f} MiB FP16) | breakdown={br}", flush=True)

    print("=== Loading Anchor Buffer & Val Set ===", flush=True)
    anc_rg, anc_tlog, anc_tval, anc_stag = load_bundle(a.anchor)
    anchor_pool = RichChunkPool(max_frames=10_000_000)
    anchor_pool.add(anc_rg, anc_tlog, anc_tval, anc_stag)
    dagger_pool = RichChunkPool(max_frames=a.dagger_cap)
    boss3_pool = RichChunkPool(max_frames=a.boss3_cap)
    va_rg, va_tlog, va_tval, _ = load_bundle([a.val])

    # Rolling pool of real Act 3 Boss #1 snapshots (separate priority deque for student-loss Boss #1!)
    b3_loss_snaps: deque[dict] = deque(maxlen=250)
    b3_all_snaps: deque[dict] = deque(maxlen=350)

    total_seeds = a.cycles * a.runs_per_cycle
    all_seeds = load_seeds(a.seeds_file, a.seed_start, total_seeds)
    assert len(all_seeds) == total_seeds

    # Parameter groups: higher LR on new zero-init fb_*/esc_head layers so feedback kicks in quickly!
    base_decay, base_nodecay, new_params = [], [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("fb_", "esc_head.")):
            new_params.append(p)
        elif p.ndim >= 2 and "emb" not in name and "vocab_base" not in name:
            base_decay.append(p)
        else:
            base_nodecay.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": base_decay, "weight_decay": a.wd, "lr": a.lr, "lr_mult": 1.0},
            {"params": base_nodecay, "weight_decay": 0.0, "lr": a.lr, "lr_mult": 1.0},
            {"params": new_params, "weight_decay": 1e-4, "lr": a.lr * a.fb_lr_mult, "lr_mult": a.fb_lr_mult},
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    v0 = evaluate_val_v2(ema_net, va_rg, va_tlog, va_tval, dev)
    best_kl = v0["K4_kl"]
    print(f"Init VAL(EMA): {v0}", flush=True)

    total_steps = a.cycles * a.steps_per_cycle
    global_step = 0
    k4_w = 1.0 - a.k3_weight
    history = [{"cycle": 0, "val": v0}]
    t_all = time.time()

    with VecEnv(a.envs) as env, ThreadPoolExecutor(max_workers=2) as pool:
        for cyc in range(1, a.cycles + 1):
            wave_seeds = all_seeds[(cyc - 1) * a.runs_per_cycle : cyc * a.runs_per_cycle]
            wave_temp = 0.20 if (cyc % 2 == 1 and cyc < a.cycles) else 0.0
            rg_w, tl_w, tv_w, st_w, new_snaps, wstats = collect_full_wave_with_snaps(
                env, ema_net, teacher, wave_seeds, vocab, dev, temp=wave_temp, rng=rng
            )
            dagger_pool.add(rg_w, tl_w, tv_w, st_w)
            for sp in new_snaps:
                b3_all_snaps.append(sp)
                if sp.get("died_b1"):
                    b3_loss_snaps.append(sp)
            mode_s = "GREEDY" if wave_temp == 0.0 else f"temp={wave_temp}"
            print(
                f"\n[Cycle {cyc:2d}/{a.cycles} | Full {mode_s}] Live A10: {wstats['wins']}/{wstats['runs']} ({wstats['win_rate']:5.1f}%) "
                f"AvgFlr={wstats['avg_floor']:5.2f} | B3_ent={wstats['b3_entries']} B1_died={wstats['b3_b1_deaths']} | "
                f"+{wstats['frames']:,}f (dis={wstats['disagree_pct']:.1f}%) | roll={wstats['roll_s']}s lbl={wstats['label_s']}s",
                flush=True,
            )

            # Wave B: Dedicated Act 3 Boss #1 Arena Drills (65% student-loss snapshots + 35% general snapshots!)
            arena_stats = None
            if len(b3_all_snaps) > 0 and a.boss3_per_cycle > 0:
                drill_snaps = []
                loss_list = list(b3_loss_snaps)
                all_list = list(b3_all_snaps)
                for _ in range(a.boss3_per_cycle):
                    if loss_list and rng.random() < 0.65:
                        drill_snaps.append(loss_list[int(rng.integers(0, len(loss_list)))])
                    else:
                        drill_snaps.append(all_list[int(rng.integers(0, len(all_list)))])
                b3_res = collect_boss3_arena(env, ema_net, teacher, drill_snaps, cyc, dev, temp=0.25, rng=rng)
                if b3_res is not None:
                    rg_b, tl_b, tv_b, st_b, ta_b, rl_b, arena_stats = b3_res
                    boss3_pool.add(rg_b, tl_b, tv_b, st_b, taken_act=ta_b, rl_bonus_w=rl_b, is_boss3_arena=True)
                    print(
                        f"  [Act3 Boss#1 Arena] {arena_stats['fights']} drills: BeatB1={arena_stats['beat_b1']} ({arena_stats['beat_b1_pct']}%) "
                        f"BeatBoth={arena_stats['beat_both']} ({arena_stats['beat_both_pct']}%) | +{arena_stats['frames']:,}f "
                        f"(dis={arena_stats['disagree_pct']:.1f}%) | SnapPool={len(b3_loss_snaps)}loss/{len(b3_all_snaps)}all | "
                        f"roll={arena_stats['roll_s']}s lbl={arena_stats['label_s']}s",
                        flush=True,
                    )

            # Mix sub-batches: 20% Anchor Teacher + 55% Full DAgger + 25% Act3 Boss#1 Arena
            has_b3 = boss3_pool.total_frames >= 512
            if has_b3:
                mix_spec = [(0.20, anchor_pool), (0.55, dagger_pool), (0.25, boss3_pool)]
            else:
                mix_spec = [(0.30, anchor_pool), (0.70, dagger_pool)]
            use_pk = (dev.type == "cuda")

            def prep_mixed(job_seed: int):
                jrng = np.random.default_rng(job_seed)
                out_subs = []
                rem = a.batch
                for idx_m, (frac, pl) in enumerate(mix_spec):
                    bs = rem if idx_m == len(mix_spec) - 1 else max(16, int(round(a.batch * frac)))
                    rem -= bs
                    out_subs.append((frac, pl.sample_batch_cpu(bs, jrng, use_pk)))
                return out_subs

            futs = [pool.submit(prep_mixed, int(rng.integers(0, 2**31))) for _ in range(3)]
            t_tr = time.time()
            kl3_acc, kl4_acc = [], []
            for s in range(1, a.steps_per_cycle + 1):
                global_step += 1
                if global_step <= 250:
                    base_lr = a.lr * (global_step / 250.0)
                else:
                    prog = (global_step - 250) / max(1, total_steps - 250)
                    base_lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * prog))
                for g in opt.param_groups:
                    g["lr"] = base_lr * g["lr_mult"]

                subs = futs.pop(0).result()
                if s + len(futs) < a.steps_per_cycle:
                    futs.append(pool.submit(prep_mixed, int(rng.integers(0, 2**31))))

                net.train()
                opt.zero_grad(set_to_none=True)
                for frac, (bt, pm, tl_np, tv_np, sw_np, ta_np, rlw_np) in subs:
                    b = bt.to(dev)
                    if dev.type == "cuda":
                        b.update({k: (torch.from_numpy(v).to(dev, non_blocking=True) if isinstance(v, np.ndarray) else v) for k, v in pm.items()})
                    B = len(tv_np)
                    tl_flat = torch.from_numpy(tl_np).to(dev, non_blocking=True)
                    t_lg = torch.full((B, b["width"]), float("-inf"), dtype=torch.float32, device=dev)
                    t_lg.index_put_((b["cand_step"], b["cand_slot"]), tl_flat)
                    t_v = torch.from_numpy(tv_np).to(dev, non_blocking=True)
                    sw = torch.from_numpy(sw_np).to(dev, non_blocking=True)
                    ta = torch.from_numpy(ta_np).to(dev, non_blocking=True).long()
                    rlw = torch.from_numpy(rlw_np).to(dev, non_blocking=True)

                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        res = net.forward_full(b, run_k4=True, dynamic_exit=False)
                        lg3, v3 = res["k3"]
                        lg4, v4 = res["k4"]
                        esc_logit = res["signals"]["esc_logit"]

                        l3, kl3_vec = step_distill_loss(lg3, v3, t_lg, t_v, sw)
                        with torch.no_grad():
                            k3_wrong = (lg3.float().argmax(-1) != t_lg.argmax(-1))
                            hard_k3 = k3_wrong | (kl3_vec > 0.12)
                            w4 = sw * torch.where(hard_k3, a.k4_hard_mult, 1.0)
                        l4, kl4_vec = step_distill_loss(lg4, v4, t_lg, t_v, w4)
                        l_esc = F.binary_cross_entropy_with_logits(esc_logit.float(), hard_k3.float())

                        # Optional winning-line RL outcome reinforcement on Act 3 Boss #1 Arena wins!
                        l_rl = 0.0
                        if (rlw > 0).any():
                            lp4 = F.log_softmax(lg4.float(), dim=-1)
                            ta_clamped = ta.clamp(0, lp4.shape[1] - 1)
                            picked_lp = lp4.gather(1, ta_clamped[:, None]).squeeze(-1)
                            # Guard against -inf
                            picked_lp = torch.where(torch.isfinite(picked_lp), picked_lp, torch.zeros_like(picked_lp))
                            l_rl = -(rlw * picked_lp).mean()

                        loss = frac * (a.k3_weight * l3 + k4_w * l4 + a.esc_loss_w * l_esc + l_rl)
                    loss.backward()
                    if frac >= 0.5:
                        kl3_acc.append(float(kl3_vec.mean()))
                        kl4_acc.append(float(kl4_vec.mean()))

                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                update_ema(ema_net, net, a.ema_decay)

            dt_tr = time.time() - t_tr
            val_res = evaluate_val_v2(ema_net, va_rg, va_tlog, va_tval, dev)
            print(
                f"  Train {a.steps_per_cycle}s ({dt_tr:.1f}s, lr={base_lr:.2e}, dag_kl3={np.mean(kl3_acc):.4f}->kl4={np.mean(kl4_acc):.4f}) |\n"
                f"  VAL(EMA): K3 KL={val_res['K3_kl']:.4f} Top1={100*val_res['K3_top1']:.2f}% -> "
                f"K4+FB KL={val_res['K4_kl']:.4f} Top1={100*val_res['K4_top1']:.2f}% (C={100*val_res['K4_combat']:.2f}% M={100*val_res['K4_macro']:.2f}%) "
                f"vMAE={val_res['vMAE']:.4f} | Fix/Brk=+{val_res['fixed']}/-{val_res['broken']} (net={val_res['net_fix']:+d}) | "
                f"DynRule({val_res['dyn_rule_esc_pct']}% esc)={100*val_res['dyn_rule_top1']:.2f}% "
                f"DynLrn({val_res['dyn_lrn_esc_pct']}% esc)={100*val_res['dyn_lrn_top1']:.2f}% | total={(time.time()-t_all)/60:.1f}m",
                flush=True,
            )
            history.append({"cycle": cyc, "global_step": global_step, "wave": wstats, "arena": arena_stats, "val": val_res})

            meta = {"cycles_done": cyc, "global_step": global_step, "best_val_k4_kl": min(best_kl, val_res["K4_kl"]), "history": history, "params": br}
            if val_res["K4_kl"] < best_kl:
                best_kl = val_res["K4_kl"]
                save_student(a.out, ema_net, meta=meta, fp16=False)
                save_student(a.out_fp16, ema_net, meta=meta, fp16=True)
                print(f"  *** NEW BEST K4+FB VAL KL={best_kl:.5f} -> saved {Path(a.out_fp16).name} ***", flush=True)

    final_fp16 = Path(a.out_fp16).with_name(Path(a.out_fp16).stem + "_final.pt")
    final_meta = {"cycles_done": a.cycles, "global_step": global_step, "best_val_k4_kl": best_kl, "history": history, "params": br}
    save_student(final_fp16, ema_net, meta=final_meta, fp16=True)
    if not Path(a.out_fp16).exists():
        save_student(a.out, ema_net, meta=final_meta, fp16=False)
        save_student(a.out_fp16, ema_net, meta=final_meta, fp16=True)
    print(f"\n=== STAGE 3 COMPLETE! Best K4+FB val KL={best_kl:.5f} ===", flush=True)


if __name__ == "__main__":
    main()
