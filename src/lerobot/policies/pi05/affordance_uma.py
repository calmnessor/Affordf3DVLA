"""Streamlined Affordance-UMA: Single-Gate Unified Read/Write 3D Affordance Memory.

Stripped of redundant auxiliary heads (no write_gate_head, no insert_mlp, no exist_gamma):
  - Single unified query Q^uni = [Q^obs (32); Q^read (16)]
  - L=4 UMALayers (Self-Attn + Relative-Time-Biased Cross-Attn + FFN)
  - Read stream:  Z^mem [B, 16, d_mem] -> GatedGeoFusion -> pi0.5
  - Write stream: A^match -> single learned update gate eta_k -> updates slot feats & affordance state f^aff
  - Simple parameter-free slot insertion/eviction: novel high-saliency observations (max A^match < tau)
    fill free slots or replace the stalest slot (smallest last_step).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


@dataclass
class AffordMemoryState:
    """Compact persistent 3D Affordance Memory slots carried across an episode."""

    feats: Tensor      # [B, M, D]  4D geometry + semantic features
    aff: Tensor        # [B, M, 6]  [p_none, p_grasp, p_place, dir_x, dir_y, dir_z]
    last_step: Tensor  # [B, M]     step index when slot was last updated
    valid: Tensor      # [B, M]     bool active slot mask
    cur_step: int = 0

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


class RelativeTimePE(nn.Module):
    """Relative temporal Fourier encoding PE_T(t - t_k^m) for length generalization."""

    def __init__(self, d_model: int, num_bands: int = 8, max_len: float = 512.0) -> None:
        super().__init__()
        freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * math.pi / max_len
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(2 * num_bands, d_model)

    def forward(self, delta_t: Tensor) -> Tensor:
        scaled = delta_t.float().clamp_min(0.0).unsqueeze(-1) * self.freqs
        enc = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        return self.proj(enc.to(self.proj.weight.dtype))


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
    """Single-gate Unified Memory Attention (UMA) over persistent 3D Affordance slots."""

    def __init__(
        self,
        d_mem: int = 768,
        d_lang: int = 2048,
        num_read: int = 16,
        num_layers: int = 4,
        num_heads: int = 8,
        max_slots: int = 64,
        novel_threshold: float = 0.15,
        use_uma: bool = True,
    ) -> None:
        super().__init__()
        self.d_mem = d_mem
        self.num_read = num_read
        self.num_layers = num_layers
        self.max_slots = max_slots
        self.novel_threshold = novel_threshold
        self.use_uma = use_uma

        self.q_learn = nn.Parameter(torch.randn(1, num_read, d_mem) * 0.02)
        self.lang_proj = nn.Linear(d_lang, d_mem)
        self.aff_slot_proj = nn.Linear(6, d_mem)
        self.time_pe = RelativeTimePE(d_mem)
        self.time_bias_proj = nn.Linear(d_mem, 1)

        self.uma_layers = nn.ModuleList(
            [UMALayer(d_mem, num_heads=num_heads) for _ in range(num_layers)]
        )
        if not use_uma:
            self.decoupled_read_layers = nn.ModuleList(
                [UMALayer(d_mem, num_heads=num_heads) for _ in range(num_layers)]
            )

        # Single learned update gate eta_k (only gating mechanism in the memory bank)
        self.eta_mlp = nn.Sequential(
            nn.Linear(d_mem + 1 + d_mem, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.feat_update_proj = nn.Linear(d_mem, d_mem)

    def _init_state(self, q_obs: Tensor, obs_aff: Tensor) -> AffordMemoryState:
        b, n_o, d = q_obs.shape
        device, dtype = q_obs.device, q_obs.dtype
        m = self.max_slots
        feats = torch.zeros(b, m, d, device=device, dtype=dtype)
        aff = torch.zeros(b, m, 6, device=device, dtype=dtype)
        last_step = torch.zeros(b, m, device=device, dtype=dtype)
        valid = torch.zeros(b, m, device=device, dtype=torch.bool)

        fill_n = min(n_o, m)
        feats[:, :fill_n] = q_obs[:, :fill_n]
        aff[:, :fill_n] = obs_aff[:, :fill_n]
        valid[:, :fill_n] = True
        return AffordMemoryState(feats=feats, aff=aff, last_step=last_step, valid=valid, cur_step=0)

    def step(
        self,
        state: AffordMemoryState | None,
        q_obs: Tensor,        # [B, N_o, d_mem]
        obs_aff: Tensor,      # [B, N_o, 6]
        aff_score: Tensor,    # [B, N_o]
        lang_pool: Tensor,    # [B, d_lang]
        detach_state: bool = False,
    ) -> tuple[Tensor, AffordMemoryState, dict[str, Tensor]]:
        b, n_o, _ = q_obs.shape
        if state is None:
            state = self._init_state(q_obs, obs_aff)

        cur_t = state.cur_step + 1
        delta_t = (cur_t - state.last_step).clamp_min(0.0)
        rel_t_pe = self.time_pe(delta_t)  # [B, M, D]

        mem_kv = state.feats + self.aff_slot_proj(state.aff) + rel_t_pe
        time_bias_col = self.time_bias_proj(rel_t_pe).squeeze(-1)  # [B, M]

        q_read = self.q_learn.expand(b, -1, -1) + self.lang_proj(lang_pool.to(q_obs.dtype)).unsqueeze(1)
        q_uni = torch.cat([q_obs, q_read], dim=1)  # [B, N_o + K, D]
        time_bias = time_bias_col.unsqueeze(1).expand(-1, n_o + self.num_read, -1)

        if self.use_uma:
            attn_weights = None
            for layer in self.uma_layers:
                q_uni, attn_weights = layer(q_uni, mem_kv, state.valid, time_bias=time_bias, do_self_attn=True)
            q_obs_out = q_uni[:, :n_o]
            q_read_out = q_uni[:, n_o:]
            a_match = attn_weights[:, :n_o, :]  # [B, N_o, M]
        else:
            q_obs_cur, q_read_cur = q_obs, q_read
            a_match = None
            tb_obs = time_bias[:, :n_o]
            tb_read = time_bias[:, n_o:]
            for l_obs, l_read in zip(self.uma_layers, self.decoupled_read_layers, strict=True):
                q_obs_cur, a_match = l_obs(q_obs_cur, mem_kv, state.valid, time_bias=tb_obs, do_self_attn=False)
                q_read_cur, _ = l_read(q_read_cur, mem_kv, state.valid, time_bias=tb_read, do_self_attn=True)
            q_obs_out, q_read_out = q_obs_cur, q_read_cur

        # --- Single-gate differentiable memory update ---
        eps = 1e-6
        w_k = a_match.sum(dim=1)  # [B, M]
        denom = w_k.unsqueeze(-1) + eps
        aff_obs_agg = torch.bmm(a_match.transpose(1, 2), obs_aff) / denom
        h_obs_agg = torch.bmm(a_match.transpose(1, 2), q_obs_out) / denom

        eta_in = torch.cat([h_obs_agg, w_k.unsqueeze(-1), rel_t_pe], dim=-1)
        eta_k = torch.sigmoid(self.eta_mlp(eta_in).squeeze(-1)) * state.valid.float()  # [B, M]

        aff_new = (1.0 - eta_k.unsqueeze(-1)) * state.aff + eta_k.unsqueeze(-1) * aff_obs_agg
        feats_new = (1.0 - eta_k.unsqueeze(-1)) * state.feats + eta_k.unsqueeze(-1) * self.feat_update_proj(h_obs_agg)
        last_step_new = torch.where(eta_k > 0.25, torch.full_like(state.last_step, float(cur_t)), state.last_step)

        # --- Parameter-free novel hotspot insertion (fill free slot or evict stalest) ---
        max_match = a_match.max(dim=2).values  # [B, N_o]
        novel_mask = (max_match < self.novel_threshold) & (aff_score > 0.5)

        feats_out = feats_new.clone()
        aff_out = aff_new.clone()
        valid_out = state.valid.clone()
        last_out = last_step_new.clone()

        for bi in range(b):
            novel_idx = torch.nonzero(novel_mask[bi], as_tuple=False).squeeze(-1)
            if novel_idx.numel() == 0:
                continue
            # Write top-2 most salient novel tokens per step to avoid slot churn
            scores = aff_score[bi, novel_idx]
            novel_idx = novel_idx[torch.argsort(scores, descending=True)[:2]]
            for oi in novel_idx.tolist():
                free_slots = torch.nonzero(~valid_out[bi], as_tuple=False).squeeze(-1)
                if free_slots.numel() > 0:
                    slot = int(free_slots[0].item())
                else:
                    slot = int(last_out[bi].argmin().item())
                feats_out[bi, slot] = q_obs_out[bi, oi]
                aff_out[bi, slot] = obs_aff[bi, oi]
                valid_out[bi, slot] = True
                last_out[bi, slot] = float(cur_t)

        next_state = AffordMemoryState(
            feats=feats_out,
            aff=aff_out,
            last_step=last_out,
            valid=valid_out,
            cur_step=cur_t,
        )
        if detach_state:
            next_state = next_state.detach()

        aux = {
            "eta": eta_k,
            "w_k": w_k,
            "a_match": a_match,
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
