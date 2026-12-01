"""Task-conditioned 3D Affordance Focus Head over WNM VGGT-Omega 4D Geometry Tokens.

Takes the 32 short-horizon 4D geometry tokens G_t [B, N_g, d_mem] from WNMGeometryConditioner
and pure task language tokens L_task [B, L, d_lang], performs language-conditioned geometric
filtering via Cross-Attention, and predicts:
  1. Per-token interaction type logits [none, grasp, place] -> saliency s_i = 1 - P_i(none)
  2. Per-token 3D motion direction d_i in S^2
  3. Per-token calibration-free relative 3D interaction offset delta_p_i in R^3
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


class WNMAffordanceFocusEncoder(nn.Module):
    """Language-conditioned 3D Affordance Focus Head over WNM 4D geometry tokens."""

    AFF_DIM: int = 9  # [p_none, p_grasp, p_place, dir_x, dir_y, dir_z, rel_x, rel_y, rel_z]

    def __init__(
        self,
        d_mem: int = 512,
        d_lang: int = 2048,
        num_heads: int = 8,
        use_afford_focus: bool = True,
        use_pos_head: bool = True,
    ) -> None:
        super().__init__()
        self.d_mem = d_mem
        self.d_lang = d_lang
        self.use_afford_focus = use_afford_focus
        self.use_pos_head = use_pos_head

        if use_afford_focus:
            eff_heads = num_heads
            while eff_heads > 1 and d_mem % eff_heads != 0:
                eff_heads //= 2

            # Task-conditioning Cross-Attention: G_tilde = G + CrossAttn(G, L_task, L_task)
            self.lang_proj = nn.Linear(d_lang, d_mem)
            self.lang_norm_q = nn.LayerNorm(d_mem)
            self.lang_norm_kv = nn.LayerNorm(d_mem)
            self.lang_cross_attn = nn.MultiheadAttention(d_mem, eff_heads, batch_first=True)
            nn.init.zeros_(self.lang_cross_attn.out_proj.weight)
            nn.init.zeros_(self.lang_cross_attn.out_proj.bias)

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
            self.pos_head = (
                nn.Sequential(
                    nn.LayerNorm(d_mem),
                    nn.Linear(d_mem, 256),
                    nn.GELU(),
                    nn.Linear(256, 3),
                )
                if use_pos_head
                else None
            )
            self.aff_embed = nn.Linear(self.AFF_DIM, d_mem)
            # Single zero-init residual path so WNM features stay stable at step 0 without blocking gradients
            nn.init.zeros_(self.aff_embed.weight)
            nn.init.zeros_(self.aff_embed.bias)
            self.focus_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        geom_tokens: Tensor,
        lang_tokens: Tensor | None = None,
        lang_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """
        Args:
            geom_tokens: [B, N_g, d_mem] from WNMGeometryConditioner.
            lang_tokens: optional [B, L, d_lang] or pooled [B, d_lang] pure task text embeddings.
            lang_mask:   optional [B, L] boolean mask (True = valid token).
        Returns:
            dict with q_obs [B, N_g, d_mem], obs_aff [B, N_g, 9], aff_logits, aff_dir, aff_rel_xyz, aff_score.
        """
        b, n_g, _ = geom_tokens.shape
        x = geom_tokens.float()

        if not self.use_afford_focus:
            zeros3 = torch.zeros(b, n_g, 3, device=x.device, dtype=x.dtype)
            return {
                "q_obs": x,
                "obs_aff": torch.zeros(b, n_g, self.AFF_DIM, device=x.device, dtype=x.dtype),
                "aff_logits": zeros3,
                "aff_dir": zeros3,
                "aff_rel_xyz": zeros3,
                "aff_score": torch.ones(b, n_g, device=x.device, dtype=x.dtype),
            }

        if lang_tokens is not None:
            if lang_tokens.ndim == 2:
                l_seq = lang_tokens.unsqueeze(1)
                kpm = None
            else:
                l_seq = lang_tokens
                if lang_mask is not None:
                    kpm = ~lang_mask.bool()
                    all_masked = kpm.all(dim=1, keepdim=True)
                    if all_masked.any():
                        kpm = kpm.clone()
                        kpm[:, 0] = torch.where(all_masked.squeeze(1), False, kpm[:, 0])
                else:
                    kpm = None
            kv = self.lang_norm_kv(self.lang_proj(l_seq.to(x.dtype)))
            ca_out, _ = self.lang_cross_attn(
                self.lang_norm_q(x), kv, kv, key_padding_mask=kpm, need_weights=False
            )
            x_cond = x + ca_out
        else:
            x_cond = x

        aff_logits = self.saliency_head(x_cond)                          # [B, N_g, 3]
        aff_probs = aff_logits.softmax(dim=-1)
        aff_dir = F.normalize(self.dir_head(x_cond), dim=-1, eps=1e-6)   # [B, N_g, 3]
        aff_rel_xyz = (
            self.pos_head(x_cond)
            if self.pos_head is not None
            else torch.zeros(b, n_g, 3, device=x.device, dtype=x.dtype)
        )
        aff_score = 1.0 - aff_probs[..., 0]                              # [B, N_g] in (0, 1)
        obs_aff = torch.cat([aff_probs, aff_dir, aff_rel_xyz], dim=-1)   # [B, N_g, 9]

        # Residual affordance focusing: amplifies task-relevant regions while keeping global geometry
        centered = aff_score - aff_score.mean(dim=1, keepdim=True)
        q_obs = x_cond * (1.0 + self.focus_scale * centered.unsqueeze(-1)) + self.aff_embed(obs_aff)

        return {
            "q_obs": q_obs,
            "obs_aff": obs_aff,
            "aff_logits": aff_logits,
            "aff_dir": aff_dir,
            "aff_rel_xyz": aff_rel_xyz,
            "aff_score": aff_score,
        }


def compute_affordance_loss(
    outputs: dict[str, Tensor],
    target_type: Tensor,
    target_dir: Tensor,
    target_valid: Tensor,
    target_rel_xyz: Tensor | None = None,
    target_pos_valid: Tensor | None = None,
) -> dict[str, Tensor]:
    """Calibration-free 3D affordance loss with `none` negative supervision and relative 3D offset.

    - Classification supervises all valid frames (both `none` and `grasp/place`):
      * On `none` frames (`target_type == 0`), mean-pooled logits push all tokens toward low saliency.
      * On active interaction frames (`target_type > 0`), saliency-weighted pooled logits focus
        classification on interactive tokens, plus a light sparsity prior to prevent s_i -> 1 collapse.
    - Direction (`L_dir`) and 3D relative position (`L_pos`) are supervised only on `pos_b`.
    """
    aff_logits = outputs["aff_logits"]    # [B, N_g, 3]
    aff_dir = outputs["aff_dir"]          # [B, N_g, 3]
    aff_rel_xyz = outputs["aff_rel_xyz"]  # [B, N_g, 3]
    aff_score = outputs["aff_score"]      # [B, N_g]

    zero = aff_logits.sum() * 0.0
    cls_valid = target_valid.bool()
    pos_b = (
        target_pos_valid.bool()
        if target_pos_valid is not None
        else (cls_valid & (target_type > 0))
    )

    attn_w = aff_score.clamp_min(1e-4)
    attn_w = attn_w / attn_w.sum(dim=1, keepdim=True)  # [B, N_g]

    sal_pooled_logits = torch.sum(attn_w.unsqueeze(-1) * aff_logits, dim=1)  # [B, 3]
    mean_pooled_logits = aff_logits.mean(dim=1)                              # [B, 3]
    is_pos_cls = (target_type > 0).unsqueeze(-1)
    pooled_logits = torch.where(is_pos_cls, sal_pooled_logits, mean_pooled_logits)

    if cls_valid.any():
        cls_weights = torch.tensor([0.5, 1.0, 1.0], device=aff_logits.device, dtype=aff_logits.dtype)
        loss_cls = F.cross_entropy(pooled_logits[cls_valid], target_type[cls_valid].long(), weight=cls_weights)
    else:
        loss_cls = zero

    if pos_b.any():
        pooled_dir = F.normalize(torch.sum(attn_w.unsqueeze(-1) * aff_dir, dim=1), dim=-1, eps=1e-6)
        gt_dir = F.normalize(target_dir[pos_b].float(), dim=-1, eps=1e-6)
        pred_dir = pooled_dir[pos_b]
        cos_loss = (1.0 - (pred_dir * gt_dir).sum(dim=-1)).mean()
        l1_loss = F.l1_loss(pred_dir, gt_dir)
        loss_dir = 0.5 * cos_loss + 0.5 * l1_loss

        if target_rel_xyz is not None:
            pooled_pos = torch.sum(attn_w.unsqueeze(-1) * aff_rel_xyz, dim=1)
            loss_pos = F.smooth_l1_loss(pooled_pos[pos_b], target_rel_xyz[pos_b].float(), beta=0.05)
        else:
            loss_pos = zero

        # Saliency sparsity prior prevents all 32 tokens from saturating to s_i ≈ 1
        loss_sparse = (aff_score[pos_b].mean(dim=1) - 0.35).pow(2).mean()
    else:
        loss_dir = zero
        loss_pos = zero
        loss_sparse = zero

    total = loss_cls + 0.5 * loss_dir + 0.5 * loss_pos + 0.05 * loss_sparse
    return {
        "loss_aff_cls": loss_cls,
        "loss_aff_dir": loss_dir,
        "loss_aff_pos": loss_pos,
        "loss_aff_sparse": loss_sparse,
        "loss_affordance": total,
    }
