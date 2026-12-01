"""Streamlined Affordance Focus Head built on WNM VGGT-Omega 4D Geometry Tokens.

Takes the 32 short-horizon 4D geometry tokens G_t [B, N_g, d_mem] produced by
WNMGeometryConditioner (already fusing VGGT-Omega patch + scene/register tokens
without requiring camera calibration or DenseHead depth backprojection), and
predicts per-token interaction saliency [none, grasp, place] + 3D motion direction
supervised purely by trajectory gripper/motion labels (zero manual labels).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


class WNMAffordanceFocusEncoder(nn.Module):
    """Single lightweight Affordance Focus Head over WNM 4D geometry tokens."""

    def __init__(self, d_mem: int = 768, use_afford_focus: bool = True) -> None:
        super().__init__()
        self.d_mem = d_mem
        self.use_afford_focus = use_afford_focus

        if use_afford_focus:
            self.saliency_head = nn.Sequential(
                nn.LayerNorm(d_mem),
                nn.Linear(d_mem, 256),
                nn.GELU(),
                nn.Linear(256, 3),  # [0: none, 1: grasp, 2: place]
            )
            self.dir_head = nn.Sequential(
                nn.LayerNorm(d_mem),
                nn.Linear(d_mem, 256),
                nn.GELU(),
                nn.Linear(256, 3),
            )
            self.aff_embed = nn.Linear(6, d_mem)
            # Zero-init aff_embed residual path & small initial gate so WNM features stay stable
            nn.init.zeros_(self.aff_embed.weight)
            nn.init.zeros_(self.aff_embed.bias)
            self.focus_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, geom_tokens: Tensor) -> dict[str, Tensor]:
        """
        Args:
            geom_tokens: [B, N_g, d_mem] from WNMGeometryConditioner.
        Returns:
            dict with q_obs [B, N_g, d_mem], obs_aff [B, N_g, 6], aff_logits, aff_dir, aff_score.
        """
        b, n_g, d = geom_tokens.shape
        x = geom_tokens.float()

        if not self.use_afford_focus:
            zeros_logits = torch.zeros(b, n_g, 3, device=x.device, dtype=x.dtype)
            zeros_dir = torch.zeros(b, n_g, 3, device=x.device, dtype=x.dtype)
            ones_score = torch.ones(b, n_g, device=x.device, dtype=x.dtype)
            return {
                "q_obs": x,
                "obs_aff": torch.zeros(b, n_g, 6, device=x.device, dtype=x.dtype),
                "aff_logits": zeros_logits,
                "aff_dir": zeros_dir,
                "aff_score": ones_score,
            }

        aff_logits = self.saliency_head(x)                          # [B, N_g, 3]
        aff_probs = aff_logits.softmax(dim=-1)
        aff_dir = F.normalize(self.dir_head(x), dim=-1, eps=1e-6)   # [B, N_g, 3]
        aff_score = 1.0 - aff_probs[..., 0]                         # [B, N_g] in (0, 1)
        obs_aff = torch.cat([aff_probs, aff_dir], dim=-1)           # [B, N_g, 6]

        # Residual affordance focusing: keeps global 4D layout while amplifying interactive regions
        centered = aff_score - aff_score.mean(dim=1, keepdim=True)
        q_obs = x * (1.0 + self.focus_scale * centered.unsqueeze(-1)) + self.aff_embed(obs_aff)

        return {
            "q_obs": q_obs,
            "obs_aff": obs_aff,
            "aff_logits": aff_logits,
            "aff_dir": aff_dir,
            "aff_score": aff_score,
        }


def compute_affordance_loss(
    outputs: dict[str, Tensor],
    target_type: Tensor,
    target_dir: Tensor,
    target_valid: Tensor,
) -> dict[str, Tensor]:
    """Calibration-free 3D affordance loss from trajectory gripper & motion labels.

    Aggregates token-level predictions via attention/saliency pooling so no camera
    extrinsics or pixel projection are needed:
      - Interaction type classification (grasp vs place vs none)
      - Translation-invariant 3D motion direction alignment (cosine + L1)
    """
    aff_logits = outputs["aff_logits"]  # [B, N_g, 3]
    aff_dir = outputs["aff_dir"]        # [B, N_g, 3]
    aff_score = outputs["aff_score"]    # [B, N_g]

    valid_b = target_valid.bool() & (target_type > 0)
    if not valid_b.any():
        zero = aff_logits.sum() * 0.0
        return {"loss_aff_cls": zero, "loss_aff_dir": zero, "loss_affordance": zero}

    # Saliency-weighted pooling across the 32 4D geometry tokens
    attn_w = aff_score.clamp_min(1e-4)
    attn_w = attn_w / attn_w.sum(dim=1, keepdim=True)  # [B, N_g]

    pooled_logits = torch.sum(attn_w.unsqueeze(-1) * aff_logits, dim=1)  # [B, 3]
    pooled_dir = F.normalize(torch.sum(attn_w.unsqueeze(-1) * aff_dir, dim=1), dim=-1, eps=1e-6)  # [B, 3]

    # Also encourage peak token sharpness on active interaction frames
    cls_weights = torch.tensor([0.2, 1.0, 1.0], device=aff_logits.device, dtype=aff_logits.dtype)
    loss_cls = F.cross_entropy(pooled_logits[valid_b], target_type[valid_b].long(), weight=cls_weights)

    gt_dir = F.normalize(target_dir[valid_b].float(), dim=-1, eps=1e-6)
    pred_dir = pooled_dir[valid_b]
    cos_loss = (1.0 - (pred_dir * gt_dir).sum(dim=-1)).mean()
    l1_loss = F.l1_loss(pred_dir, gt_dir)
    loss_dir = 0.5 * cos_loss + 0.5 * l1_loss

    total = loss_cls + 0.5 * loss_dir
    return {"loss_aff_cls": loss_cls, "loss_aff_dir": loss_dir, "loss_affordance": total}
