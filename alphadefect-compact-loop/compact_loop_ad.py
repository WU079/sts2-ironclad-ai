"""CompactLoop AlphaDefect Student v2: 2-Layer Gated Looped Transformer with Dynamic Loop & Candidate Feedback.

Architecture highlights (~1.85M params / 3.60 MiB FP16 — 20.8x smaller than 78.4 MB AlphaDefect):
  - Shared factorized vocabulary (2624x64 + 10 role projections) + low-rank content prior.
  - 2 distinct Pre-RMSNorm + QK-Norm + SwiGLU Transformer layers looped K=3 (6 eff layers) or K=4 (8 eff layers).
  - Value delta monitoring: taps cheap public value v_2 after Loop 2 and (logits_3, v_3) after Loop 3.
  - Dynamic Loop Exit (K=3 -> K=4): uses policy entropy H_3, Top1-Top2 candidate margin (p1 - p2),
    and value prediction delta |v_3 - v_2| (via interpretable 3-signal thresholds OR learned esc_head)
    to decide per-step whether Loop 4 is needed.
  - Candidate-Action Feedback Loop inside Loop 4 (cand_feedback=True): scatters Loop 3's draft
    candidate probabilities, log-probs, logit gaps, Top-1 flag, entropy, margin, and |v_3 - v_2|
    back into the referenced token hidden states (cand_a, cand_b), summary pools, and candidate
    embeddings via zero-initialized linear adapters before executing Loop 4!
    -> Zero-init guarantees bit-identical warm-start from existing Stage-2 57.0% checkpoints!
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO115_PY = Path(__file__).resolve().parent / "AlphaDefect-Public" / "game-v0.115.0" / "python"
if str(_REPO115_PY) not in sys.path:
    sys.path.insert(0, str(_REPO115_PY))

from sts2rl.content import content_table  # noqa: E402
from sts2rl.features import N_POOLS  # noqa: E402
from sts2rl.model import (  # noqa: E402
    BUY,
    COMBAT_STAT,
    MINIGAME_CELL,
    POWER,
    RCY_C,
    RCY_S,
    _split,
    _split_v11,
    _split_v13,
    _split_v14,
    _split_v15,
    _split_v16,
    _split_v17,
    _split_v18,
    _split_v19,
)

FB_C_DIM = 7   # [p3, lp3/8, (z3-zmax)/8, is_top1, H3, margin3, |v3-v2|]
FB_S_DIM = 6   # [H3, p1_3, margin3, log(ncand)/3, v3-v2, |v3-v2|]
ESC_DIM = 8    # [H3, p1_3, margin3, zgap3/8, |v3-v2|, v3-v2, log(ncand)/3, is_macro]


@dataclass
class CompactLoopADConfig:
    vocab_size: int = 2624
    embed_rank: int = 64
    d: int = 192
    layers: int = 2
    max_loops: int = 4
    eval_loops: int = 4
    heads: int = 4
    ff_dim: int = 384
    cand_hidden: int = 256
    val_hidden: int = 128
    n_kinds: int = 16
    n_zones: int = 19
    n_actions: int = 32
    n_decisions: int = 16
    n_modes: int = 4
    content_enchant: bool = True
    content_upgrade: bool = True
    obs_v16: bool = True
    obs_v17: bool = True
    obs_v18: bool = True
    obs_v19: bool = True
    obs_v26: bool = True
    obs_v27: bool = True
    macro_attend: bool = False
    recycle: bool = False
    # v2 upgrades: Candidate-Action Feedback Loop inside Loop 4 + Dynamic Loop Escalation
    cand_feedback: bool = False
    dynamic_loop: bool = False
    dyn_mode: str = "rule"          # "rule" (H3/margin/|dv| thresholds) or "learned" (esc_head)
    dyn_ent_thr: float = 0.35       # escalate to Loop 4 if policy entropy H_3 > dyn_ent_thr
    dyn_margin_thr: float = 0.60    # escalate to Loop 4 if Top1-Top2 prob margin < dyn_margin_thr
    dyn_vdelta_thr: float = 0.15    # escalate to Loop 4 if |v_3 - v_2| > dyn_vdelta_thr
    dyn_esc_thr: float = 0.35       # escalate to Loop 4 if sigmoid(esc_logit) > dyn_esc_thr (dyn_mode="learned")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class LoopTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm and SwiGLU FFN."""

    def __init__(self, d: int, heads: int, ff_dim: int):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=True)
        self.q_norm = RMSNorm(self.dh)
        self.k_norm = RMSNorm(self.dh)
        self.out_proj = nn.Linear(d, d, bias=True)
        self.norm2 = RMSNorm(d)
        self.w12 = nn.Linear(d, 2 * ff_dim, bias=False)
        self.w3 = nn.Linear(ff_dim, d, bias=False)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)

    def forward_padded(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        gate_a: torch.Tensor,
        gate_f: torch.Tensor,
    ) -> torch.Tensor:
        B, L, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.heads, self.dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = (~pad_mask)[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).contiguous().view(B, L, d)
        x = x + gate_a * self.out_proj(o)
        x = x + gate_f * self._ffn(x)
        return x

    def forward_packed(
        self,
        x: torch.Tensor,
        offsets: torch.Tensor,
        max_len: int | None,
        gate_a: torch.Tensor,
        gate_f: torch.Tensor,
    ) -> torch.Tensor:
        T, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(T, 3, self.heads, self.dh)
        q = self.q_norm(qkv[:, 0])
        k = self.k_norm(qkv[:, 1])
        v = qkv[:, 2]
        min_l = N_POOLS if max_len else None
        qj = torch.nested.nested_tensor_from_jagged(q, offsets, min_seqlen=min_l, max_seqlen=max_len).transpose(1, 2)
        kj = torch.nested.nested_tensor_from_jagged(k, offsets, min_seqlen=min_l, max_seqlen=max_len).transpose(1, 2)
        vj = torch.nested.nested_tensor_from_jagged(v, offsets, min_seqlen=min_l, max_seqlen=max_len).transpose(1, 2)
        o = F.scaled_dot_product_attention(qj, kj, vj).transpose(1, 2).values().reshape(T, d)
        x = x + gate_a * self.out_proj(o)
        x = x + gate_f * self._ffn(x)
        return x


class CompactLoopADNet(nn.Module):
    """2-Layer Gated Looped Transformer with Dynamic Loop Exit & Candidate-Action Feedback."""

    def __init__(self, cfg: CompactLoopADConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        r = cfg.embed_rank
        vs = cfg.vocab_size

        # 1. Shared factorized vocabulary embedding + role projections
        self.vocab_base = nn.Embedding(vs, r, padding_idx=0)
        self.proj_id = nn.Linear(r, d, bias=False)
        self.proj_aux = nn.Linear(r, d, bias=False)
        self.proj_cand = nn.Linear(r, d, bias=False)
        self.proj_boss = nn.Linear(r, d, bias=False)
        self.proj_boss2 = nn.Linear(r, d, bias=False)
        self.proj_hist_n = nn.Linear(r, d, bias=False)
        self.proj_hist_e = nn.Linear(r, d, bias=False)
        self.proj_enc_next = nn.Linear(r, d, bias=False)
        self.proj_enc_bag = nn.Linear(r, d, bias=False)
        self.proj_enc_seen = nn.Linear(r, d, bias=False)

        names, table = content_table(vs, enchant=cfg.content_enchant, upgrade=cfg.content_upgrade)
        self.content_names = tuple(names)
        self.register_buffer("content_table", torch.from_numpy(table), persistent=False)
        self.content_down = nn.Linear(len(names), r, bias=False)
        self.content_up = nn.Linear(r, d, bias=False)

        # 2. Exact obs_format=28 token & global feature encoders
        self.kind_emb = nn.Embedding(cfg.n_kinds, d)
        self.zone_emb = nn.Embedding(cfg.n_zones, d)
        self.feat = nn.Linear(16, d)
        self.feat_x = nn.Linear(4, d, bias=False)
        self.feat_c = nn.Linear(4, d, bias=False)
        self.feat_v11 = nn.Linear(20, d, bias=False)
        self.feat_v13 = nn.Linear(20, d, bias=False)
        self.feat_v14 = nn.Linear(20, d, bias=False)
        self.feat_v15 = nn.Linear(20, d, bias=False)
        self.hist_lin = nn.Linear(3, d, bias=False)
        self.stage_lin = nn.Linear(2, d, bias=False)
        if cfg.obs_v16:
            self.draw_lin = nn.Linear(2, d, bias=False)
            self.feat_v16 = nn.Linear(3, d, bias=False)
            self.cand_feat_v16 = nn.Linear(4, d, bias=False)
            self.gain_gate = nn.Parameter(torch.ones(d) * 0.1)
        if cfg.obs_v17:
            self.shop_lin = nn.Linear(2, d, bias=False)
            self.pw_order = nn.Linear(1, d, bias=False)
            self.ret_gate = nn.Parameter(torch.ones(d) * 0.1)
        if cfg.obs_v18:
            self.v18_lin = nn.Linear(2, d, bias=False)
            self.map_v18 = nn.Linear(3, d, bias=False)
            self.bridge_gate = nn.Parameter(torch.ones(d) * 0.1)
        if cfg.obs_v19:
            self.cand_v19 = nn.Linear(4, d, bias=False)
            self.v19_lin = nn.Linear(2, d, bias=False)
            self.shop_gate = nn.Parameter(torch.ones(d) * 0.1)
            self.feat_v19 = nn.Linear(8, d, bias=False)
        if cfg.obs_v26:
            self.cand_v26 = nn.Linear(2, d, bias=False)
        if cfg.obs_v27:
            self.feat_v27 = nn.Linear(2, d, bias=False)

        self.move_in = nn.Linear(d, d)
        self.move_out = nn.Linear(d, d)
        self.bind_pw_in = nn.Linear(d, d)
        self.bind_pw_out = nn.Linear(d, d)
        self.bind_pool_in = nn.Linear(d, d)
        self.bind_pool_out = nn.Linear(d, d)
        self.pool_emb = nn.Parameter(torch.zeros(N_POOLS, d))
        self.pool_n = nn.Parameter(torch.zeros(N_POOLS, d))

        # 3. 2-Layer Weight-Tied Gated Looped Transformer
        self.blocks = nn.ModuleList([
            LoopTransformerBlock(d, cfg.heads, cfg.ff_dim) for _ in range(cfg.layers)
        ])
        self.step_emb = nn.Parameter(torch.zeros(cfg.max_loops, d))
        nn.init.normal_(self.step_emb, std=0.02)
        self.in_gate = nn.Parameter(torch.full((max(1, cfg.max_loops - 1), d), 0.15))
        self.step_gates = nn.Parameter(torch.ones(cfg.max_loops, cfg.layers, 2, d))
        self.norm = RMSNorm(d)
        self.dec_emb = nn.Embedding(cfg.n_decisions, d)
        self.mode_emb = nn.Embedding(cfg.n_modes, d)

        # 4. Candidate pointer scoring heads & public value heads
        self.act_emb = nn.Embedding(cfg.n_actions, d)
        self.cand_feat = nn.Linear(4, d)
        self.cand_feat_x = nn.Linear(4, d, bias=False)
        self.cand_feat_v15 = nn.Linear(4, d, bias=False)
        self.none_ref = nn.Parameter(torch.zeros(d))
        self.cand_mlp = nn.Sequential(nn.Linear(4 * d, cfg.cand_hidden), nn.GELU(), nn.Linear(cfg.cand_hidden, 1))
        self.cand_mlp_m = nn.Sequential(nn.Linear(4 * d, cfg.cand_hidden), nn.GELU(), nn.Linear(cfg.cand_hidden, 1))
        self.value_mlp = nn.Sequential(nn.Linear(d, cfg.val_hidden), nn.GELU(), nn.Linear(cfg.val_hidden, 1))
        self.value_mlp_m = nn.Sequential(nn.Linear(d, cfg.val_hidden), nn.GELU(), nn.Linear(cfg.val_hidden, 1))

        # 5. Candidate-Action Feedback Loop (zero-initialized -> exact warm-start from v1!)
        if cfg.cand_feedback:
            self.fb_a = nn.Linear(FB_C_DIM, d)
            self.fb_b = nn.Linear(FB_C_DIM, d)
            self.fb_c = nn.Linear(FB_C_DIM, d)
            self.fb_p = nn.Linear(FB_S_DIM, d)
            for m in (self.fb_a, self.fb_b, self.fb_c, self.fb_p):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
            # Learned dynamic escalation head predicting whether K=3 needs Loop 4
            self.esc_head = nn.Sequential(nn.Linear(ESC_DIM, 32), nn.GELU(), nn.Linear(32, 1))

        if cfg.recycle:
            self.rcy_a = nn.Linear(RCY_C, d)
            self.rcy_b = nn.Linear(RCY_C, d)
            self.rcy_c = nn.Linear(RCY_C, d)
            self.rcy_p = nn.Linear(RCY_S, d)
            for m in (self.rcy_a, self.rcy_b, self.rcy_c, self.rcy_p):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

        self.fast = False
        # Runtime counters for Dynamic Loop telemetry
        self.dyn_stats = {"total_steps": 0, "multi_steps": 0, "escalated_steps": 0}

    def reset_dyn_stats(self) -> None:
        self.dyn_stats = {"total_steps": 0, "multi_steps": 0, "escalated_steps": 0}

    def _take(self, t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.index_select(t, 0, idx) if self.fast else t[idx]

    def _vocab(self, idx: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
        return proj(self.vocab_base(idx.clamp(0, self.cfg.vocab_size - 1)))

    def _content(self) -> torch.Tensor:
        w1, w2 = self.content_down.weight, self.content_up.weight
        if torch.is_grad_enabled():
            return self.content_up(self.content_down(self.content_table.to(w1.dtype)))
        key = (w1.data_ptr(), w1._version, w2.data_ptr(), w2._version, w1.dtype, w1.device)
        if getattr(self, "_content_key", None) != key:
            self._content_cache = self.content_up(self.content_down(self.content_table.to(w1.dtype)))
            self._content_key = key
        return self._content_cache

    def _feat_tail(self, tf: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        x = tf[:, 16:20]
        cr = (kind == 2)[:, None].to(x.dtype)
        return self.feat_x(x * (1 - cr)) + self.feat_c(x * cr)

    def _cand_tail(self, x: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        mg = (act == MINIGAME_CELL)[:, None].to(x.dtype)
        if not self.cfg.obs_v16:
            return self.cand_feat_x(x * (1 - mg)) + self.cand_feat_v15(x * mg)
        buy = (act == BUY)[:, None].to(x.dtype)
        return self.cand_feat_x(x * (1 - mg - buy)) + self.cand_feat_v15(x * mg) + self.cand_feat_v16(x * buy)

    def _embed_inputs(self, b: dict, rec: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        ti = b["tok_ints"]
        kind, ids, zone, _owner, aux = ti.unbind(-1)
        vs = self.cfg.vocab_size
        tf, tf27 = b["tok_feats"][:, :20], b["tok_feats"][:, 20:22]
        tf, tf15 = _split_v15(tf, kind)
        if self.cfg.obs_v16:
            tf, tf16 = _split_v16(tf, kind)
        if self.cfg.obs_v17:
            tf, tf17 = _split_v17(tf, kind)
        if self.cfg.obs_v18:
            tf, tf18 = _split_v18(tf, kind)
        tf, tf19 = _split_v19(tf, kind)
        tf, tf14 = _split_v14(tf, kind)
        tf, tf13 = _split_v13(tf, kind)
        tf, tf_new = _split_v11(tf, kind)

        content = self._content()
        id_c = ids.clamp(0, vs - 1)
        aux_c = aux.clamp(0, vs - 1)
        e = (
            self.proj_id(self.vocab_base(id_c))
            + self.proj_aux(self.vocab_base(aux_c))
            + self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1))
            + self.zone_emb(zone.clamp(0, self.cfg.n_zones - 1))
            + self.feat(tf[:, :16])
            + self._feat_tail(tf, kind)
            + (F.embedding(id_c, content) + F.embedding(aux_c, content)).to(tf.dtype)
        )
        v11 = self.feat_v11(tf_new).to(e.dtype)
        e = torch.where((kind == COMBAT_STAT)[:, None], v11 + self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1)).to(e.dtype), e + v11)
        e = e + self.feat_v13(tf13).to(e.dtype) + self.feat_v14(tf14).to(e.dtype) + self.feat_v15(tf15).to(e.dtype)
        if self.cfg.obs_v16:
            e = e + self.feat_v16(tf16[:, 12:15]).to(e.dtype)
            if b.get("gain_tok") is not None and b["gain_tok"].numel():
                e = e.index_add(0, b["gain_tok"], (self._vocab(b["gain_id"], self.proj_aux) * self.gain_gate).to(e.dtype))
        if self.cfg.obs_v17:
            e = e + self.pw_order(tf17[:, 7:8]).to(e.dtype)
        if self.cfg.obs_v18:
            e = e + self.map_v18(tf18[:, 16:19]).to(e.dtype)
        if self.cfg.obs_v19:
            e = e + self.feat_v19(torch.cat([tf19[:, 8:12], tf19[:, 16:20]], -1)).to(e.dtype)
        if self.cfg.obs_v27 and tf27.shape[1] == 2:
            e = e + self.feat_v27(tf27).to(e.dtype)

        gb = b["glob_boss"].clamp(0, vs - 1)
        gl = b["glob_last"].clamp(0, vs - 1)
        boss_sum = self._vocab(gb[:, 0], self.proj_boss) + self._vocab(gb[:, 1], self.proj_boss) + self._vocab(gb[:, 1], self.proj_boss2)
        g_add = (
            boss_sum
            + self.hist_lin(b["glob_hist"])
            + self._vocab(gl[:, 0], self.proj_hist_n)
            + self._vocab(gl[:, 1], self.proj_hist_e)
            + self.stage_lin(b["glob_stage"])
            + (self.draw_lin(b["glob_draw"]) if self.cfg.obs_v16 else 0)
            + (self.shop_lin(b["glob_shop"]) if self.cfg.obs_v17 else 0)
            + (self.v18_lin(b["glob_v18"]) if self.cfg.obs_v18 else 0)
            + (self.v19_lin(b["glob_v19"]) if self.cfg.obs_v19 and b.get("glob_v19") is not None else 0)
        )
        e = e.index_add(0, b["glob_tok"], g_add.to(e.dtype))

        if b.get("enc_src") is not None and b["enc_src"].numel():
            es = b["enc_src"]
            eid = ids[es].clamp(0, vs - 1)
            ef = b["tok_feats"][es]
            eb = self.vocab_base(eid)
            e_add = self.proj_enc_next(eb) * ef[:, 5:6] + self.proj_enc_bag(eb) * ef[:, 4:5] + self.proj_enc_seen(eb) * ef[:, 3:4]
            e = e.index_add(0, b["enc_dst"], e_add.to(e.dtype))

        d = e.shape[1]
        B = b["core_idx"].shape[0]
        mv = self.move_out(F.gelu(self.move_in(self._take(e, b["mv_src"])))).to(e.dtype)
        pw = self._take(e, b["pw_src"])
        pw = pw + self.bind_pw_out(F.gelu(self.bind_pw_in(pw))).to(e.dtype)
        ps = b["pw_src"]
        if self.cfg.obs_v17:
            ret = (kind[ps] == POWER) & (b["tok_feats"][ps, 19] > 0)
            pw = torch.where(ret[:, None], pw * self.ret_gate.to(pw.dtype), pw)
        if self.cfg.obs_v18:
            bridge = (kind[ps] == POWER) & (b["tok_feats"][ps, 18] > 0)
            pw = torch.where(bridge[:, None], pw * self.bridge_gate.to(pw.dtype), pw)
        locked = (kind[ps] == POWER) & (b["tok_feats"][ps, 17] > 0)
        pw = torch.where(locked[:, None], pw * self.shop_gate.to(pw.dtype) if self.cfg.obs_v19 else torch.zeros_like(pw), pw)
        e = e.index_add(0, b["pw_dst"], pw).index_add(0, b["mv_dst"], mv)
        if rec is not None:
            e = e.index_add(0, rec["tok"], rec["tok_add"].to(e.dtype))

        pt = self._take(e, b["pool_tok"])
        pt = pt + self.bind_pool_out(F.gelu(self.bind_pool_in(pt))).to(e.dtype)
        sums = e.new_zeros(B * N_POOLS, d).index_add_(0, b["pool_dst"], pt).view(B, N_POOLS, d)
        pools = (
            sums / b["pool_cnt"][..., None].clamp(min=1)
            + self.pool_emb
            + (torch.log1p(b["pool_cnt"])[..., None] * self.pool_n).to(sums.dtype)
        )
        if rec is not None:
            pools = pools + rec["pool"][:, None, :].to(pools.dtype)
        return e, pools

    def _build_loop3_signals_and_feedback(
        self,
        b: dict,
        S: int,
        logits_3: torch.Tensor,
        v_2: torch.Tensor,
        v_3: torch.Tensor,
        dtype: torch.dtype,
    ) -> dict:
        """Compute Dynamic Loop signals (H_3, margin_3, |v_3 - v_2|) and Candidate-Action Feedback tensors."""
        with torch.no_grad():
            lg = logits_3.float()
            valid = torch.isfinite(lg)
            lp = torch.log_softmax(lg, dim=-1)
            p = torch.where(valid, lp.exp(), torch.zeros_like(lg))
            ent = -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1)  # [B]
            top_p = p.topk(min(2, p.shape[1]), dim=-1).values
            p1 = top_p[:, 0]
            p2 = top_p[:, 1] if top_p.shape[1] > 1 else torch.zeros_like(p1)
            margin = p1 - p2
            # Top1-Top2 logit gap (masked -inf -> -1e9)
            lg_safe = torch.where(valid, lg, torch.full_like(lg, -1e9))
            top_z = lg_safe.topk(min(2, lg.shape[1]), dim=-1).values
            z_gap = ((top_z[:, 0] - (top_z[:, 1] if top_z.shape[1] > 1 else top_z[:, 0])).clamp(0.0, 40.0)) / 8.0
            ncand = valid.sum(-1).clamp(min=1).float()
            log_ncand = torch.log(ncand) / 3.0
            dv = (v_3.float() - v_2.float()).clamp(-5.0, 5.0)
            abs_dv = dv.abs()

            # Per-step global feedback & escalation feature vectors
            fs = torch.stack([ent, p1, margin, log_ncand, dv, abs_dv], dim=-1)  # [B, 6]
            esc_x = torch.stack([ent, p1, margin, z_gap, abs_dv, dv, log_ncand, b["macro"].float()], dim=-1)  # [B, 8]

            # Per-candidate feedback features
            cs, sl = b["cand_step"], b["cand_slot"]
            pc = p[cs, sl]
            lpc = lp[cs, sl].clamp(min=-20.0) / 8.0
            z_rel = (lg[cs, sl] - lg_safe.max(-1).values[cs]).clamp(min=-20.0) / 8.0
            is_top1 = (pc >= p1[cs] - 1e-6).float()
            fc = torch.stack([pc, lpc, z_rel, is_top1, ent[cs], margin[cs], abs_dv[cs]], dim=-1)  # [C, 7]

            a, bb = b["cand_a"], b["cand_b"]
            va = (a >= 0)[:, None].to(dtype)
            vb = (bb >= 0)[:, None].to(dtype)
            tok_a = torch.where(a >= 0, a % S, torch.zeros_like(a))
            tok_b = torch.where(bb >= 0, bb % S, torch.zeros_like(bb))

        out = {
            "ent": ent,
            "margin": margin,
            "abs_dv": abs_dv,
            "ncand": ncand,
            "esc_x": esc_x,
        }
        if self.cfg.cand_feedback:
            fc_t = fc.to(dtype)
            fs_t = fs.to(dtype)
            tok_fb = torch.zeros((S, self.cfg.d), dtype=dtype, device=logits_3.device)
            tok_fb = tok_fb.index_add(0, tok_a, self.fb_a(fc_t) * va)
            tok_fb = tok_fb.index_add(0, tok_b, self.fb_b(fc_t) * vb)
            out["tok_fb"] = tok_fb
            out["pool_fb"] = self.fb_p(fs_t)   # [B, d]
            out["cand_fb"] = self.fb_c(fc_t)   # [C, d]
            out["esc_logit"] = self.esc_head(esc_x.to(self.esc_head[0].weight.dtype)).squeeze(-1)
        return out

    def _compute_escalate_mask(self, sig: dict) -> torch.Tensor:
        """Boolean mask [B]: True where Loop 4 should be executed."""
        multi = sig["ncand"] > 1.5
        if self.cfg.dyn_mode == "learned" and "esc_logit" in sig:
            need = torch.sigmoid(sig["esc_logit"].float()) > self.cfg.dyn_esc_thr
        else:
            need = (
                (sig["ent"] > self.cfg.dyn_ent_thr)
                | (sig["margin"] < self.cfg.dyn_margin_thr)
                | (sig["abs_dv"] > self.cfg.dyn_vdelta_thr)
            )
        return multi & need

    def _score(
        self,
        b: dict,
        e: torch.Tensor,
        ctx: torch.Tensor,
        g: torch.Tensor,
        cand_add: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = b["core_idx"].shape[0]
        ref_table = torch.cat([ctx.to(e.dtype), e], 0)
        def gather_ref(idx):
            return torch.where((idx >= 0)[:, None], self._take(ref_table, idx.clamp(min=0)), self.none_ref.to(e.dtype))
        ci = b["cand_ints"]
        ha, hb = gather_ref(b["cand_a"]), gather_ref(b["cand_b"])
        act = (
            self.act_emb(ci[:, 0].clamp(0, self.cfg.n_actions - 1))
            + self._vocab(ci[:, 3], self.proj_cand)
            + self.cand_feat(b["cand_feats"][:, :4])
            + self._cand_tail(b["cand_feats"][:, 4:8], ci[:, 0])
        )
        if self.cfg.obs_v19 and b["cand_feats"].shape[1] >= 12:
            act = act + self.cand_v19(b["cand_feats"][:, 8:12])
        if self.cfg.obs_v26 and b["cand_feats"].shape[1] >= 14:
            act = act + self.cand_v26(b["cand_feats"][:, 12:14])
        if cand_add is not None:
            act = act + cand_add.to(act.dtype)
        zc = torch.cat([ha, hb, act, self._take(g, b["cand_step"])], -1)
        cmac = b["macro"][b["cand_step"]]
        score = _split(self.cand_mlp, self.cand_mlp_m, zc, cmac)
        logits = score.new_full((B, b["width"]), float("-inf")).index_put((b["cand_step"], b["cand_slot"]), score)
        logits = torch.where((~b["has_cand"])[:, None] & (torch.arange(logits.shape[1], device=e.device) == 0), 0.0, logits)
        value = _split(self.value_mlp, self.value_mlp_m, g, b["macro"])
        return logits, value

    def _run_step_packed(self, h: torch.Tensor, x0: torch.Tensor, t: int, offsets: torch.Tensor, max_len: int | None) -> torch.Tensor:
        if t > 0:
            h = h + self.in_gate[t - 1].to(h.dtype) * x0
        h = h + self.step_emb[t].to(h.dtype)
        for li, blk in enumerate(self.blocks):
            h = blk.forward_packed(
                h, offsets, max_len,
                gate_a=self.step_gates[t, li, 0].to(h.dtype),
                gate_f=self.step_gates[t, li, 1].to(h.dtype),
            )
        return h

    def _run_step_padded(self, h: torch.Tensor, x0: torch.Tensor, t: int, pad: torch.Tensor) -> torch.Tensor:
        if t > 0:
            h = h + self.in_gate[t - 1].to(h.dtype) * x0
        h = h + self.step_emb[t].to(h.dtype)
        for li, blk in enumerate(self.blocks):
            h = blk.forward_padded(
                h, pad,
                gate_a=self.step_gates[t, li, 0].to(h.dtype),
                gate_f=self.step_gates[t, li, 1].to(h.dtype),
            )
        return h

    def forward_full(
        self,
        b: dict,
        run_k4: bool = True,
        dynamic_exit: bool = False,
    ) -> dict:
        """Unified forward supporting:
          - Loops 0..2 (K=3), tapping cheap v_2 at Loop 2 and (logits_3, v_3) at Loop 3.
          - Dynamic Loop decision using (H_3, margin_3, |v_3 - v_2|) or learned esc_head.
          - Loop 4 (K=4) with Candidate-Action Feedback (when cfg.cand_feedback=True).
            When dynamic_exit=True, Loop 4 executes ONLY on steps needing escalation (real FLOP savings!).
        """
        rec = self._recycle(b) if self.cfg.recycle else None
        e, pools = self._embed_inputs(b, rec)
        cand_rec_add = None if rec is None else rec["cand"]
        d = e.shape[1]
        S = e.shape[0]
        B = b["core_idx"].shape[0]
        dec_mode = self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1)) + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))

        # --- Phase 1: Run Loops 0, 1, 2 (K=3 = 6 effective layers), tapping v_2 and (ctx_3, g_3) ---
        if self.fast and e.is_cuda:
            if "pk_offsets" in b:
                offsets, L, core_tok, dest_core, dest_pool, seg = (
                    b[k] for k in ("pk_offsets", "pk_len", "pk_core_tok", "pk_dest_core", "pk_dest_pool", "pk_seg")
                )
                T, max_len = b["pk_T"], b["pk_max"]
            else:
                cm = b["core_mask"]
                n = cm.sum(1)
                L = n + N_POOLS
                offsets = torch.zeros(B + 1, dtype=torch.long, device=e.device)
                offsets[1:] = torch.cumsum(L, 0)
                rows, cols = cm.nonzero(as_tuple=True)
                core_tok = b["core_idx"][rows, cols]
                dest_core = offsets[rows] + cols
                dest_pool = ((offsets[:-1] + n)[:, None] + torch.arange(N_POOLS, device=e.device)).reshape(-1)
                T, max_len = int(offsets[-1]), None
                seg = torch.repeat_interleave(torch.arange(B, device=e.device), L, output_size=T)
            x0 = (
                e.new_zeros(T, d)
                .index_copy(0, dest_core, torch.index_select(e, 0, core_tok))
                .index_copy(0, dest_pool, pools.reshape(-1, d).to(e.dtype))
            )
            h = x0
            h = self._run_step_packed(h, x0, 0, offsets, max_len)
            h = self._run_step_packed(h, x0, 1, offsets, max_len)
            # Cheap v_2 tap (mean pool -> value head, zero candidate scoring)
            hn2 = self.norm(h)
            g2 = hn2.new_zeros(B, d).index_add_(0, seg, hn2) / L[:, None].to(hn2.dtype) + dec_mode.to(hn2.dtype)
            v_2 = _split(self.value_mlp, self.value_mlp_m, g2, b["macro"])

            h = self._run_step_packed(h, x0, 2, offsets, max_len)
            hn3 = self.norm(h)
            g3 = hn3.new_zeros(B, d).index_add_(0, seg, hn3) / L[:, None].to(hn3.dtype) + dec_mode.to(hn3.dtype)
            ctx3 = hn3.new_zeros(S, d).index_copy(0, core_tok, torch.index_select(hn3, 0, dest_core))
            logits_3, v_3 = self._score(b, e, ctx3, g3, cand_rec_add)
        else:
            no_pad = torch.zeros(B, N_POOLS, dtype=torch.bool, device=e.device)
            g2 = e.new_zeros(B, d)
            g3 = e.new_zeros(B, d)
            pos3, val3 = [], []
            group_state = []
            for idx, kg in b["groups"]:
                ci, cm = b["core_idx"][idx, :kg], b["core_mask"][idx, :kg]
                x0_g = torch.cat([e[ci], pools[idx]], 1)
                pad_g = torch.cat([~cm, no_pad[idx]], 1)
                valid_g = (~pad_g).to(x0_g.dtype)[..., None]
                vsum_g = valid_g.sum(1).clamp(min=1)
                hg = self._run_step_padded(x0_g, x0_g, 0, pad_g)
                hg = self._run_step_padded(hg, x0_g, 1, pad_g)
                hn2_g = self.norm(hg)
                g2 = g2.index_put((idx,), ((hn2_g * valid_g).sum(1) / vsum_g).to(g2.dtype))
                hg = self._run_step_padded(hg, x0_g, 2, pad_g)
                hn3_g = self.norm(hg)
                pos3.append(ci[cm])
                val3.append(hn3_g[:, :kg][cm])
                g3 = g3.index_put((idx,), ((hn3_g * valid_g).sum(1) / vsum_g).to(g3.dtype))
                group_state.append((idx, kg, ci, cm, x0_g, pad_g, valid_g, vsum_g, hg))
            g2 = g2 + dec_mode.to(g2.dtype)
            v_2 = _split(self.value_mlp, self.value_mlp_m, g2, b["macro"])
            val3_cat = torch.cat(val3)
            ctx3 = val3_cat.new_zeros(S, d).index_put((torch.cat(pos3),), val3_cat)
            g3 = g3 + dec_mode.to(g3.dtype)
            logits_3, v_3 = self._score(b, e, ctx3, g3, cand_rec_add)

        out = {"k3": (logits_3, v_3), "v2": v_2}
        if not run_k4:
            return out

        # --- Phase 2: Dynamic Escalation Signals + Candidate-Action Feedback ---
        sig = self._build_loop3_signals_and_feedback(b, S, logits_3, v_2, v_3, e.dtype)
        out["signals"] = sig

        if dynamic_exit:
            esc_mask = self._compute_escalate_mask(sig)
            out["esc_mask"] = esc_mask
            self.dyn_stats["total_steps"] += B
            self.dyn_stats["multi_steps"] += int((sig["ncand"] > 1.5).sum().item())
            self.dyn_stats["escalated_steps"] += int(esc_mask.sum().item())
            if not esc_mask.any():
                # 100% of batch exited cleanly at Loop 3 — ZERO Loop 4 FLOPs!
                out["k4"] = (logits_3, v_3)
                out["final"] = (logits_3, v_3)
                return out
        else:
            esc_mask = None

        # --- Phase 3: Loop 4 (t = 3) with Candidate-Action Feedback ---
        cand_add_4 = cand_rec_add
        if self.cfg.cand_feedback:
            cand_add_4 = sig["cand_fb"] if cand_add_4 is None else (cand_add_4 + sig["cand_fb"])

        if self.fast and e.is_cuda:
            h4_in = h
            if self.cfg.cand_feedback:
                h4_in = h4_in.index_add(0, dest_core, torch.index_select(sig["tok_fb"], 0, core_tok).to(h4_in.dtype))
                pool_fb_flat = sig["pool_fb"][:, None, :].expand(B, N_POOLS, d).reshape(-1, d).to(h4_in.dtype)
                h4_in = h4_in.index_add(0, dest_pool, pool_fb_flat)

            if dynamic_exit and esc_mask is not None and not esc_mask.all():
                # True selective Loop 4 execution ONLY on escalated batch elements!
                esc_idx = esc_mask.nonzero(as_tuple=True)[0]
                tok_keep = esc_mask[seg]
                h_sub = h4_in[tok_keep]
                x0_sub = x0[tok_keep]
                L_sub = L[esc_idx]
                off_sub = torch.zeros(len(esc_idx) + 1, dtype=torch.long, device=e.device)
                off_sub[1:] = torch.cumsum(L_sub, 0)
                h_sub = self._run_step_packed(h_sub, x0_sub, 3, off_sub, int(L_sub.max().item()))
                h4_out = h4_in.clone()
                h4_out[tok_keep] = h_sub
                hn4 = self.norm(h4_out)
            else:
                h4_out = self._run_step_packed(h4_in, x0, 3, offsets, max_len)
                hn4 = self.norm(h4_out)

            g4 = hn4.new_zeros(B, d).index_add_(0, seg, hn4) / L[:, None].to(hn4.dtype) + dec_mode.to(hn4.dtype)
            ctx4 = hn4.new_zeros(S, d).index_copy(0, core_tok, torch.index_select(hn4, 0, dest_core))
            logits_4, v_4 = self._score(b, e, ctx4, g4, cand_add_4)
        else:
            g4 = e.new_zeros(B, d)
            pos4, val4 = [], []
            for idx, kg, ci, cm, x0_g, pad_g, valid_g, vsum_g, hg in group_state:
                h4_g = hg
                if self.cfg.cand_feedback:
                    tfb_g = sig["tok_fb"][ci] * cm[..., None].to(h4_g.dtype)
                    pfb_g = sig["pool_fb"][idx][:, None, :].expand(len(idx), N_POOLS, d).to(h4_g.dtype)
                    h4_g = h4_g + torch.cat([tfb_g, pfb_g], dim=1)
                if dynamic_exit and esc_mask is not None:
                    sub_m = esc_mask[idx]
                    if sub_m.any():
                        if sub_m.all():
                            h4_g = self._run_step_padded(h4_g, x0_g, 3, pad_g)
                        else:
                            h4_g = h4_g.clone()
                            h4_g[sub_m] = self._run_step_padded(h4_g[sub_m], x0_g[sub_m], 3, pad_g[sub_m])
                else:
                    h4_g = self._run_step_padded(h4_g, x0_g, 3, pad_g)
                hn4_g = self.norm(h4_g)
                pos4.append(ci[cm])
                val4.append(hn4_g[:, :kg][cm])
                g4 = g4.index_put((idx,), ((hn4_g * valid_g).sum(1) / vsum_g).to(g4.dtype))
            val4_cat = torch.cat(val4)
            ctx4 = val4_cat.new_zeros(S, d).index_put((torch.cat(pos4),), val4_cat)
            g4 = g4 + dec_mode.to(g4.dtype)
            logits_4, v_4 = self._score(b, e, ctx4, g4, cand_add_4)

        out["k4"] = (logits_4, v_4)
        if dynamic_exit and esc_mask is not None:
            final_lg = torch.where(esc_mask[:, None], logits_4, logits_3)
            final_v = torch.where(esc_mask, v_4, v_3)
            out["final"] = (final_lg, final_v)
        else:
            out["final"] = (logits_4, v_4)
        return out

    def _recycle(self, b: dict) -> dict:
        with torch.no_grad():
            res = self.forward_full(b, run_k4=False)
            lg1 = res["k3"][0]
            lg = lg1.float()
            lp = torch.log_softmax(lg, -1)
            p = lp.exp()
            ent = -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1)
            top = p.topk(min(2, p.shape[1]), -1).values
            p1 = top[:, 0]
            p2 = top[:, 1] if top.shape[1] > 1 else torch.zeros_like(p1)
            ncand = torch.isfinite(lg).sum(-1).clamp(min=1).float()
            fs = torch.stack([ent, p1, p1 - p2, torch.log(ncand) / 3], -1)
            cs, sl = b["cand_step"], b["cand_slot"]
            pc = p[cs, sl]
            fc = torch.stack([
                pc,
                lp[cs, sl].clamp(min=-20.0) / 8,
                (lg[cs, sl] - lg.max(-1).values[cs]).clamp(min=-20.0) / 8,
                (pc >= p1[cs] - 1e-6).float(),
                ent[cs],
                p1[cs],
            ], -1)
            S = b["tok_ints"].shape[0]
            a, bb = b["cand_a"], b["cand_b"]
            va, vb = (a >= 0)[:, None].float(), (bb >= 0)[:, None].float()
            tok = torch.cat([torch.where(a >= 0, a % S, torch.zeros_like(a)), torch.where(bb >= 0, bb % S, torch.zeros_like(bb))])
        add = torch.cat([self.rcy_a(fc) * va, self.rcy_b(fc) * vb])
        return {"tok": tok, "tok_add": add, "pool": self.rcy_p(fs), "cand": self.rcy_c(fc), "l1": lg1.detach()}

    def forward_multi(self, b: dict, tap_loops: tuple[int, ...] = (3, 4)) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        run_k4 = 4 in tap_loops
        res = self.forward_full(b, run_k4=run_k4, dynamic_exit=False)
        out = {}
        if 3 in tap_loops:
            out[3] = res["k3"]
        if 4 in tap_loops:
            out[4] = res["k4"]
        return out

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.dynamic_loop:
            return self.forward_full(b, run_k4=True, dynamic_exit=True)["final"]
        if self.cfg.eval_loops <= 3:
            return self.forward_full(b, run_k4=False)["k3"]
        return self.forward_full(b, run_k4=True, dynamic_exit=False)["k4"]

    def forward_infer(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(b)

    def param_breakdown(self) -> dict[str, int]:
        buckets = {"vocab_and_content": 0, "input_and_bind": 0, "loop_transformer": 0, "heads": 0, "cand_feedback_dyn": 0, "recycle": 0}
        for name, p in self.named_parameters():
            n = p.numel()
            if name.startswith(("vocab_base", "proj_", "content_")):
                buckets["vocab_and_content"] += n
            elif name.startswith(("blocks.", "step_emb", "in_gate", "step_gates", "norm.")):
                buckets["loop_transformer"] += n
            elif name.startswith(("fb_", "esc_head")):
                buckets["cand_feedback_dyn"] += n
            elif name.startswith(("cand_", "value_", "act_emb", "none_ref")):
                buckets["heads"] += n
            elif name.startswith("rcy_"):
                buckets["recycle"] += n
            else:
                buckets["input_and_bind"] += n
        buckets["total"] = sum(buckets.values())
        return buckets


def save_student(path: str | Path, net: CompactLoopADNet, meta: dict | None = None, fp16: bool = False) -> None:
    state = {k: (v.detach().cpu().half() if fp16 and v.is_floating_point() else v.detach().cpu()) for k, v in net.state_dict().items()}
    blob = {
        "format": "compact-loop-ad/v2",
        "obs_format": 28,
        "character": "IRONCLAD",
        "cfg": asdict(net.cfg),
        "content_names": list(net.content_names),
        "fp16": fp16,
        "state": state,
        "meta": meta or {},
    }
    torch.save(blob, path)


def load_student(
    path: str | Path,
    device: str | torch.device = "cpu",
    eval_loops: int | None = None,
    *,
    enable_cand_feedback: bool | None = None,
    dynamic_loop: bool | None = None,
    dyn_mode: str | None = None,
    dyn_ent_thr: float | None = None,
    dyn_margin_thr: float | None = None,
    dyn_vdelta_thr: float | None = None,
    dyn_esc_thr: float | None = None,
) -> tuple[CompactLoopADNet, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = dict(blob["cfg"])
    if eval_loops is not None:
        cfg_dict["eval_loops"] = eval_loops
    if enable_cand_feedback is not None:
        cfg_dict["cand_feedback"] = enable_cand_feedback
    if dynamic_loop is not None:
        cfg_dict["dynamic_loop"] = dynamic_loop
    if dyn_mode is not None:
        cfg_dict["dyn_mode"] = dyn_mode
    if dyn_ent_thr is not None:
        cfg_dict["dyn_ent_thr"] = dyn_ent_thr
    if dyn_margin_thr is not None:
        cfg_dict["dyn_margin_thr"] = dyn_margin_thr
    if dyn_vdelta_thr is not None:
        cfg_dict["dyn_vdelta_thr"] = dyn_vdelta_thr
    if dyn_esc_thr is not None:
        cfg_dict["dyn_esc_thr"] = dyn_esc_thr
    cfg = CompactLoopADConfig(**cfg_dict)
    net = CompactLoopADNet(cfg)
    state = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in blob["state"].items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    # Allow ONLY zero-init v2 candidate-feedback & dynamic escalation modules to be missing when warm-starting from v1
    bad_missing = [k for k in missing if not k.startswith(("fb_", "esc_head."))]
    if bad_missing or unexpected:
        raise RuntimeError(f"Incompatible checkpoint! bad_missing={bad_missing}, unexpected={unexpected}")
    net.to(device).eval()
    return net, blob
