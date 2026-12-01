"""Gated geometry / memory fusion modules with zero-initialized residual injection.

At initialization, output strictly matches the original base policy representations
so pretrained VLM / VLA weights (e.g., pi0.5) are not disturbed when fine-tuning starts.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GatedGeoFusion(nn.Module):
    """Cross-attention + learned sigmoid gate mixing base visual tokens and 3D memory readout."""

    def __init__(
        self,
        obs_dim: int,
        geo_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        gate_bias_init: float = 4.0,
    ) -> None:
        super().__init__()
        self.geo_proj = nn.Linear(geo_dim, obs_dim)
        self.norm_q = nn.LayerNorm(obs_dim)
        self.norm_kv = nn.LayerNorm(obs_dim)
        self.cross_attn = nn.MultiheadAttention(obs_dim, num_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(obs_dim)
        hidden = int(obs_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, obs_dim),
        )
        self.gate = nn.Linear(2 * obs_dim, obs_dim)

        # Zero-init the `h` path so h == 0 at step 0; bias gate so g ~ 0.98 -> out ~ obs_tokens.
        nn.init.zeros_(self.cross_attn.out_proj.weight)
        nn.init.zeros_(self.cross_attn.out_proj.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias_init)

    def forward(self, obs_tokens: torch.Tensor, geo_guidance: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_tokens:   [B, N_o, obs_dim]
            geo_guidance: [B, K, geo_dim]
        Returns:
            [B, N_o, obs_dim] (equals obs_tokens at initialization)
        """
        kv = self.norm_kv(self.geo_proj(geo_guidance.to(self.geo_proj.weight.dtype)))
        q = self.norm_q(obs_tokens)
        attn, _ = self.cross_attn(q, kv, kv, need_weights=False)
        h = attn + self.ffn(self.norm_ffn(attn))
        g = torch.sigmoid(self.gate(torch.cat([h, obs_tokens], dim=-1)))
        return obs_tokens + (1.0 - g) * h


class ZeroInitPrefixProjector(nn.Module):
    """Alternative injection mode: projects memory readout tokens to LLM prefix width with single zero-init scale."""

    def __init__(self, geo_dim: int, llm_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(geo_dim)
        self.proj = nn.Linear(geo_dim, llm_dim)
        # Only `scale` is zero-initialized (not proj weights) so gradients flow cleanly from step 0.
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, z_mem: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(z_mem)) * torch.tanh(self.scale)
