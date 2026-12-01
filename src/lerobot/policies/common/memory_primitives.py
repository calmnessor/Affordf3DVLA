"""Reusable episodic memory primitives adapted directly from open-source VLA codebases.

References:
  - MemoryVLA (`shihao1895/MemoryVLA`, `vla/memory_vla.py`):
    `HistoryGate` learnable residual blending + ToMe cosine-similarity adjacent pair merging.
  - GeoMem-VLA (`GeoMem-VLA/GeoMem-VLA`, `starVLA/model/modules/memory/mem_bank.py`):
    `TimeStampEncoder` (sinusoidal + SiLU MLP) + causal ToMe consolidation (`max` timestamp).

These building blocks are pure PyTorch (zero `draccus`/backbone dependencies) so both full
LeRobot training and standalone unit/smoke tests import them cleanly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


class TimeStampEncoder(nn.Module):
    """Sinusoidal + MLP timestep encoder adapted from GeoMem-VLA / MemoryVLA."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: Tensor, dim: int, max_period: int = 10000) -> Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / max(half, 1)
        )
        args = t.reshape(-1, 1).float().clamp_min(0.0) * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: Tensor) -> Tensor:
        orig_shape = t.shape
        weight_dtype = self.mlp[0].weight.dtype
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(weight_dtype)
        out = self.mlp(t_freq)
        return out.view(*orig_shape, -1)


class HistoryGate(nn.Module):
    """Learnable blending gate adapted from MemoryVLA / GeoMem-VLA with dtype alignment."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim * 2, dim)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1e-3)
        nn.init.normal_(self.proj.bias, mean=0.0, std=1e-3)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        w_dtype = self.proj.weight.dtype
        x1 = x1.to(w_dtype)
        x2 = x2.to(w_dtype)
        scale = torch.sigmoid(self.proj(torch.cat([x1, x2], dim=-1)))
        return scale * x1 + (1.0 - scale) * x2


@torch.no_grad()
def consolidate_closest_slot_pair(
    feats: Tensor,      # [M, D] (in-place updated)
    aff: Tensor,        # [M, A] (in-place updated)
    last_step: Tensor,  # [M]    (in-place updated)
    valid: Tensor,      # [M]    bool (in-place updated)
) -> int:
    """ToMe-style cosine-similarity consolidation adapted from MemoryVLA / GeoMem-VLA.

    Finds the pair of distinct valid slots (u < v) with maximum feature cosine similarity,
    merges slot v into slot u via 0.5-averaging, preserves strict causality by keeping
    `max(last_step[u], last_step[v])`, and marks slot v invalid so it can host a new hotspot.

    Returns:
        Index of the freed slot `v` ready for insertion.
    """
    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if valid_idx.numel() < 2:
        # Fallback if fewer than 2 active slots exist
        free_idx = torch.nonzero(~valid, as_tuple=False).squeeze(-1)
        if free_idx.numel() > 0:
            return int(free_idx[0].item())
        return int(last_step.argmin().item())

    active_feats = F.normalize(feats[valid_idx].float(), dim=-1, eps=1e-6)  # [K, D]
    sim_mat = torch.matmul(active_feats, active_feats.transpose(0, 1))      # [K, K]
    k = sim_mat.shape[0]
    eye_mask = torch.eye(k, device=sim_mat.device, dtype=torch.bool)
    sim_mat = sim_mat.masked_fill(eye_mask, -2.0)

    flat_best = int(sim_mat.argmax().item())
    row = flat_best // k
    col = flat_best % k
    if row > col:
        row, col = col, row

    slot_u = int(valid_idx[row].item())
    slot_v = int(valid_idx[col].item())

    feats[slot_u] = 0.5 * (feats[slot_u] + feats[slot_v])
    aff[slot_u] = 0.5 * (aff[slot_u] + aff[slot_v])
    # Causal safety from GeoMem-VLA: merged slot carries the LATER timestamp
    last_step[slot_u] = torch.maximum(last_step[slot_u], last_step[slot_v])
    valid[slot_v] = False
    return slot_v
