"""Affordance-Guided Selective UMA: Single-Gate Unified Read/Write 3D Affordance Memory.

Upgrades the single-gate UMA bank with:
  1. Open-source memory primitives from MemoryVLA (`shihao1895/MemoryVLA`) & GeoMem-VLA
     (`GeoMem-VLA/GeoMem-VLA`): `TimeStampEncoder` using real frame-index deltas and
     ToMe-style cosine-similarity slot consolidation (`consolidate_closest_slot_pair`).
  2. Affordance-guided selective matching: A_tilde = s_i * A^match filters low-saliency
     background tokens before slot aggregation & memory update.
  3. Match-confidence-protected update gate: eta_k = c_k * sigma(MLP(...)) keeps unmatched
     historical slots near eta_k ≈ 0 across long horizons while preserving gradients.
  4. Slot-count-invariant cosine novelty check (`max_cos_obs < novel_cos_threshold`) +
     parameter-matched `use_uma=False` ablation (split equal depth across write/read streams).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.common.memory_primitives import TimeStampEncoder, consolidate_closest_slot_pair


@dataclass
class AffordMemoryState:
    """Compact persistent 3D Affordance Memory slots carried across an episode."""

    feats: Tensor      # [B, M, D]  4D geometry + semantic features
    aff: Tensor        # [B, M, 9]  [p_none, p_grasp, p_place, dir(3), rel_xyz(3)]
    last_step: Tensor  # [B, M]     real frame index when slot was last updated
    valid: Tensor      # [B, M]     bool active slot mask
    cur_step: float = 0.0

    def detach(self) -> AffordMemoryState:
        return AffordMemoryState(
            feats=self.feats.detach(),
            aff=self.aff.detach(),
            last_step=self.last_step.detach(),
            valid=self.valid.detach(),
            cur_step=self.cur_step,
        )

    def to(self, device: torch.device | str) -> AffordMemoryState:
        return AffordMemoryState(
            feats=self.feats.to(device),
            aff=self.aff.to(device),
            last_step=self.last_step.to(device),
            valid=self.valid.to(device),
            cur_step=self.cur_step,
        )


class BiasedCrossAttention(nn.Module):
    """Multi-head cross-attention with relative temporal bias and explicit attention weights."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        valid_mask: Tensor,
        time_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, n_q, d = queries.shape
        n_m = keys.shape[1]

        q = self.q_proj(queries).view(b, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(keys).view(b, n_m, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(values).view(b, n_m, self.num_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if time_bias is not None:
            logits = logits + time_bias.unsqueeze(1)

        mask = (~valid_mask.bool())[:, None, None, :]
        logits = logits.masked_fill(mask, -1e4)

        attn = F.softmax(logits, dim=-1)
        attn = torch.where(valid_mask[:, None, None, :], attn, torch.zeros_like(attn))
        out = torch.matmul(self.dropout(attn), v).transpose(1, 2).contiguous().view(b, n_q, d)
        return self.out_proj(out), attn.mean(dim=1)  # [B, N_q, D], [B, N_q, N_m]


class UMALayer(nn.Module):
    """Single Unified Memory Attention block: Self-Attn -> Time-Biased Cross-Attn -> FFN."""

    def __init__(self, d_model: int, num_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = BiasedCrossAttention(d_model, num_heads)
        self.norm_ffn = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(
        self,
        queries: Tensor,
        mem_kv: Tensor,
        valid_mask: Tensor,
        time_bias: Tensor | None = None,
        do_self_attn: bool = True,
    ) -> tuple[Tensor, Tensor]:
        if do_self_attn:
            q_n = self.norm_self(queries)
            sa_out, _ = self.self_attn(q_n, q_n, q_n, need_weights=False)
            queries = queries + sa_out
        ca_out, attn_weights = self.cross_attn(
            self.norm_cross(queries), mem_kv, mem_kv, valid_mask=valid_mask, time_bias=time_bias
        )
        queries = queries + ca_out
        queries = queries + self.ffn(self.norm_ffn(queries))
        return queries, attn_weights


class AffordanceUMABank(nn.Module):
    """Affordance-guided selective Unified Memory Attention over persistent memory slots."""

    def __init__(
        self,
        d_mem: int = 512,
        d_lang: int = 2048,
        num_read: int = 16,
        num_layers: int = 2,
        num_heads: int = 8,
        max_slots: int = 64,
        novel_cos_threshold: float = 0.65,
        use_uma: bool = True,
        use_afford_write: bool = True,
        aff_dim: int = 9,
    ) -> None:
        super().__init__()
        eff_heads = num_heads
        while eff_heads > 1 and d_mem % eff_heads != 0:
            eff_heads //= 2

        self.d_mem = d_mem
        self.num_read = num_read
        self.num_layers = num_layers
        self.max_slots = max_slots
        self.novel_cos_threshold = novel_cos_threshold
        self.use_uma = use_uma
        self.use_afford_write = use_afford_write
        self.aff_dim = aff_dim

        self.q_learn = nn.Parameter(torch.randn(1, num_read, d_mem) * 0.02)
        self.lang_proj = nn.Linear(d_lang, d_mem)
        self.aff_slot_proj = nn.Linear(aff_dim, d_mem)
        self.time_pe = TimeStampEncoder(d_mem, frequency_embedding_size=max(32, d_mem // 2))
        self.time_bias_proj = nn.Linear(d_mem, 1)

        if use_uma:
            self.uma_layers = nn.ModuleList(
                [UMALayer(d_mem, num_heads=eff_heads) for _ in range(num_layers)]
            )
            self.decoupled_read_layers = None
        else:
            # Parameter-matched decoupled ablation: split layer budget equally across write/read streams
            dec_layers = max(1, num_layers // 2)
            self.uma_layers = nn.ModuleList(
                [UMALayer(d_mem, num_heads=eff_heads) for _ in range(dec_layers)]
            )
            self.decoupled_read_layers = nn.ModuleList(
                [UMALayer(d_mem, num_heads=eff_heads) for _ in range(dec_layers)]
            )

        # Single learned update gate eta_k (protected by match confidence c_k)
        self.eta_mlp = nn.Sequential(
            nn.Linear(d_mem + 1 + d_mem, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        # Residual update projection zero-initialized so feature space stays aligned with q_obs
        self.feat_update_proj = nn.Linear(d_mem, d_mem)
        nn.init.zeros_(self.feat_update_proj.weight)
        nn.init.zeros_(self.feat_update_proj.bias)

    def _init_state(
        self,
        q_obs: Tensor,
        obs_aff: Tensor,
        step_idx: Tensor | None = None,
    ) -> AffordMemoryState:
        b, n_o, d = q_obs.shape
        device, dtype = q_obs.device, q_obs.dtype
        m = self.max_slots
        feats = torch.zeros(b, m, d, device=device, dtype=dtype)
        aff = torch.zeros(b, m, self.aff_dim, device=device, dtype=dtype)
        last_step = torch.zeros(b, m, device=device, dtype=dtype)
        valid = torch.zeros(b, m, device=device, dtype=torch.bool)

        init_t = (
            step_idx.to(device=device, dtype=dtype)
            if step_idx is not None
            else torch.zeros(b, device=device, dtype=dtype)
        )
        fill_n = min(n_o, m)
        feats[:, :fill_n] = q_obs[:, :fill_n]
        aff[:, :fill_n] = obs_aff[:, :fill_n]
        last_step[:, :fill_n] = init_t.unsqueeze(1)
        valid[:, :fill_n] = True
        return AffordMemoryState(
            feats=feats,
            aff=aff,
            last_step=last_step,
            valid=valid,
            cur_step=float(init_t.max().item()) if init_t.numel() > 0 else 0.0,
        )

    def step(
        self,
        state: AffordMemoryState | None,
        q_obs: Tensor,               # [B, N_o, d_mem]
        obs_aff: Tensor,             # [B, N_o, aff_dim]
        aff_score: Tensor,           # [B, N_o]
        lang_pool: Tensor,           # [B, d_lang]
        step_idx: Tensor | None = None,  # [B] real frame index
        detach_state: bool = False,
    ) -> tuple[Tensor, AffordMemoryState, dict[str, Tensor]]:
        b, n_o, _ = q_obs.shape
        device, dtype = q_obs.device, q_obs.dtype
        if state is None:
            state = self._init_state(q_obs, obs_aff, step_idx=step_idx)
            cur_t = (
                step_idx.to(device=device, dtype=dtype)
                if step_idx is not None
                else torch.zeros(b, device=device, dtype=dtype)
            )
        else:
            cur_t = (
                step_idx.to(device=device, dtype=dtype)
                if step_idx is not None
                else torch.full((b,), float(state.cur_step + 1.0), device=device, dtype=dtype)
            )

        delta_t = (cur_t.unsqueeze(1) - state.last_step).clamp_min(0.0)  # [B, M]
        rel_t_pe = self.time_pe(delta_t).to(dtype)                       # [B, M, D]

        mem_kv = state.feats + self.aff_slot_proj(state.aff) + rel_t_pe
        time_bias_col = self.time_bias_proj(rel_t_pe).squeeze(-1)        # [B, M]

        q_read = self.q_learn.expand(b, -1, -1) + self.lang_proj(lang_pool.to(dtype)).unsqueeze(1)
        q_uni = torch.cat([q_obs, q_read], dim=1)                        # [B, N_o + K, D]
        time_bias = time_bias_col.unsqueeze(1).expand(-1, n_o + self.num_read, -1)

        if self.use_uma:
            attn_weights = None
            for layer in self.uma_layers:
                q_uni, attn_weights = layer(q_uni, mem_kv, state.valid, time_bias=time_bias, do_self_attn=True)
            q_obs_out = q_uni[:, :n_o]
            q_read_out = q_uni[:, n_o:]
            a_match = attn_weights[:, :n_o, :]  # [B, N_o, M]
        else:
            assert self.decoupled_read_layers is not None
            q_obs_cur, q_read_cur = q_obs, q_read
            a_match = None
            tb_obs = time_bias[:, :n_o]
            tb_read = time_bias[:, n_o:]
            for l_obs, l_read in zip(self.uma_layers, self.decoupled_read_layers, strict=True):
                q_obs_cur, a_match = l_obs(q_obs_cur, mem_kv, state.valid, time_bias=tb_obs, do_self_attn=False)
                q_read_cur, _ = l_read(q_read_cur, mem_kv, state.valid, time_bias=tb_read, do_self_attn=True)
            q_obs_out, q_read_out = q_obs_cur, q_read_cur

        # --- Affordance-guided selective write matching ---
        a_tilde = aff_score.unsqueeze(-1) * a_match if self.use_afford_write else a_match  # [B, N_o, M]
        eps = 1e-6
        w_k = a_tilde.sum(dim=1)  # [B, M]
        denom = w_k.unsqueeze(-1) + eps
        aff_obs_agg = torch.bmm(a_tilde.transpose(1, 2), obs_aff) / denom
        h_obs_agg = torch.bmm(a_tilde.transpose(1, 2), q_obs_out) / denom

        # --- Match-confidence-protected single update gate ---
        # Compare incoming `q_obs` against stored `state.feats` (before UMA cross-attn mixes slots in)
        obs_norm = F.normalize(q_obs.float(), dim=-1, eps=1e-6)
        slot_norm = F.normalize(state.feats.float(), dim=-1, eps=1e-6)
        cos_mat = torch.bmm(obs_norm, slot_norm.transpose(1, 2))  # [B, N_o, M]
        cos_mat_masked = torch.where(state.valid[:, None, :], cos_mat, torch.full_like(cos_mat, -1.0))

        max_cos_k = cos_mat_masked.max(dim=1).values
        cos_conf_k = ((max_cos_k - 0.30) / 0.70).clamp(0.0, 1.0)
        c_k = (1.0 - torch.exp(-2.0 * w_k)) * cos_conf_k.detach().to(dtype)

        eta_in = torch.cat([h_obs_agg, w_k.unsqueeze(-1), rel_t_pe], dim=-1)
        eta_k = c_k * torch.sigmoid(self.eta_mlp(eta_in).squeeze(-1)) * state.valid.float()  # [B, M]

        h_update = h_obs_agg + self.feat_update_proj(h_obs_agg)
        aff_new = (1.0 - eta_k.unsqueeze(-1)) * state.aff + eta_k.unsqueeze(-1) * aff_obs_agg
        feats_new = (1.0 - eta_k.unsqueeze(-1)) * state.feats + eta_k.unsqueeze(-1) * h_update
        cur_t_expand = cur_t.unsqueeze(1).expand_as(state.last_step)
        last_step_new = torch.where(eta_k > 0.25, cur_t_expand, state.last_step)

        # --- Cosine novelty check + ToMe slot consolidation (adapted from MemoryVLA/GeoMem-VLA) ---
        max_cos_obs = cos_mat_masked.detach().max(dim=2).values  # [B, N_o]
        sal_gate = (aff_score > 0.5) if self.use_afford_write else torch.ones_like(aff_score, dtype=torch.bool)
        novel_mask = (max_cos_obs < self.novel_cos_threshold) & sal_gate

        feats_out = feats_new.clone()
        aff_out = aff_new.clone()
        valid_out = state.valid.clone()
        last_out = last_step_new.clone()

        for bi in range(b):
            novel_idx = torch.nonzero(novel_mask[bi], as_tuple=False).squeeze(-1)
            if novel_idx.numel() == 0:
                continue
            priority = aff_score[bi, novel_idx] if self.use_afford_write else (1.0 - max_cos_obs[bi, novel_idx])
            novel_idx = novel_idx[torch.argsort(priority, descending=True)[:2]]
            for oi in novel_idx.tolist():
                free_slots = torch.nonzero(~valid_out[bi], as_tuple=False).squeeze(-1)
                if free_slots.numel() > 0:
                    slot = int(free_slots[0].item())
                else:
                    slot = consolidate_closest_slot_pair(
                        feats_out[bi], aff_out[bi], last_out[bi], valid_out[bi]
                    )
                feats_out[bi, slot] = q_obs_out[bi, oi]
                aff_out[bi, slot] = obs_aff[bi, oi]
                valid_out[bi, slot] = True
                last_out[bi, slot] = cur_t[bi]

        next_state = AffordMemoryState(
            feats=feats_out,
            aff=aff_out,
            last_step=last_out,
            valid=valid_out,
            cur_step=float(cur_t.max().item()) if cur_t.numel() > 0 else state.cur_step + 1.0,
        )
        if detach_state:
            next_state = next_state.detach()

        aux = {
            "eta": eta_k,
            "c_k": c_k,
            "w_k": w_k,
            "a_match": a_match,
            "a_tilde": a_tilde,
            "active_slots": valid_out.float().sum(dim=1),
        }
        return q_read_out, next_state, aux


def compute_temporal_consistency_loss(
    eta: Tensor,
    prev_feats: Tensor | None,
    next_state: AffordMemoryState,
) -> Tensor:
    """Optional parameter-free static-slot consistency regularization (stop-gradient)."""
    if prev_feats is None:
        return eta.sum() * 0.0
    static_weight = (1.0 - eta.detach()) * next_state.valid.float()
    diff_sq = (next_state.feats - prev_feats.detach()).pow(2).mean(dim=-1)
    return (diff_sq * static_weight).sum() / static_weight.sum().clamp_min(1.0)
