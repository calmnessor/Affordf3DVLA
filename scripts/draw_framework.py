#!/usr/bin/env python
"""Generate publication-quality streamlined architecture diagram for AffordMem-Pi0.5.

Reflects the clean 3-module + 2-loss architecture:
  1. Reused WNM VGGT-Omega Conditioner (4-frame history, Patch + Scene Register tokens)
  2. Affordance Focus Head (saliency + 3D motion direction, calibration-free self-supervision)
  3. Single-Gate Affordance-UMA (64 persistent slots, unique eta_k) + Zero-Init GatedGeoFusion -> pi0.5
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "figures"


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#334155",
    lw: float = 1.6,
    ls: str = "-",
    r: float = 1.4,
    zorder: int = 3,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = "#334155",
    lw: float = 1.7,
    ls: str = "-",
    rad: float = 0.0,
    mutation_scale: float = 13.0,
    zorder: int = 4,
    halo: bool = False,
) -> None:
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
    if halo:
        bg = FancyArrowPatch(
            p1,
            p2,
            connectionstyle=conn,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=lw + 2.6,
            linestyle="-",
            color="#FFFFFF",
            zorder=zorder - 0.1,
        )
        ax.add_patch(bg)
    arr = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=conn,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_polyline(
    ax,
    pts: list[tuple[float, float]],
    *,
    color: str = "#334155",
    lw: float = 1.7,
    ls: str = "-",
    zorder: int = 4,
    arrow_end: bool = True,
    halo: bool = False,
) -> None:
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        if halo:
            ax.plot(xs, ys, color="#FFFFFF", linewidth=lw + 2.6, solid_capstyle="round", zorder=zorder - 0.1)
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    if arrow_end:
        draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder, halo=halo)
    else:
        xs = [p[0] for p in pts[-2:]]
        ys = [p[1] for p in pts[-2:]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)


def draw_badge(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    fc: str,
    ec: str,
    tc: str,
    fs: float = 7.4,
    w: float = 12.0,
    h: float = 2.6,
    zorder: int = 6,
) -> None:
    draw_box(ax, x - w / 2, y - h / 2, w, h, fc=fc, ec=ec, lw=1.0, r=0.8, zorder=zorder)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=zorder + 1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(18.5, 10.2), dpi=300)
    ax.set_xlim(0, 185)
    ax.set_ylim(0, 102)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # ------------------------------------------------------------------
    # Title & Legend
    # ------------------------------------------------------------------
    ax.text(
        4.5,
        98.5,
        r"$\mathbf{AffordMem\text{-}\pi_{0.5}}$: WNM 4D Geometry + Affordance-Focused Active Memory for VLA",
        fontsize=14.3,
        color="#0F172A",
        va="center",
        ha="left",
    )
    ax.text(
        4.5,
        95.3,
        "WNM VGGT-Ω (Patch + Scene)  →  Task-Conditioned 3D Affordance  →  Selective UMA (ToMe + c_k·η_k)  →  Synergistic [Z^mem; Q^obs] π0.5",
        fontsize=8.6,
        color="#475569",
        va="center",
        ha="left",
    )

    legend_items = [
        (124.5, "#F1F5F9", "#64748B", "--", "Frozen"),
        (137.5, "#FFF7ED", "#EA580C", "-", "Trainable"),
        (151.5, "#ECFDF5", "#0D9488", "-", "Innovation (Ours)"),
    ]
    for lx, lfc, lec, lls, ltxt in legend_items:
        draw_box(ax, lx, 95.8, 2.8, 2.2, fc=lfc, ec=lec, lw=1.3, ls=lls, r=0.5, zorder=5)
        ax.text(lx + 3.4, 96.9, ltxt, fontsize=8.0, color="#334155", va="center", ha="left", zorder=5)
    ax.plot([171.5, 174.7], [96.9, 96.9], color="#DC2626", lw=1.6, ls="--", zorder=5)
    ax.text(175.3, 96.9, "Loss", fontsize=8.0, color="#991B1B", va="center", ha="left", zorder=5)

    # ------------------------------------------------------------------
    # Horizontal Swimlane Backgrounds
    # ------------------------------------------------------------------
    draw_box(ax, 4.5, 74.0, 177.5, 18.5, fc="#FFFBEB", ec="#FDE68A", lw=1.1, r=2.0, zorder=1)
    ax.text(6.6, 83.25, "MEMORY\nBANK", fontsize=8.8, fontweight="bold", color="#B45309", ha="center", va="center", rotation=90, zorder=2)

    draw_box(ax, 4.5, 41.5, 177.5, 25.5, fc="#F0FDFA", ec="#CCFBF1", lw=1.1, r=2.0, zorder=1)
    ax.text(6.6, 54.25, "4D GEOMETRY\n& UMA", fontsize=8.8, fontweight="bold", color="#0F766E", ha="center", va="center", rotation=90, zorder=2)

    draw_box(ax, 4.5, 11.2, 177.5, 24.5, fc="#F8FAFC", ec="#E2E8F0", lw=1.1, r=2.0, zorder=1)
    ax.text(6.6, 23.45, "π0.5 VLA\nBACKBONE", fontsize=8.8, fontweight="bold", color="#334155", ha="center", va="center", rotation=90, zorder=2)

    # ------------------------------------------------------------------
    # BAND 1 (TOP): Trajectory Self-Supervision & 64-Slot Memory Bank
    # ------------------------------------------------------------------
    draw_box(ax, 9.5, 76.2, 58.5, 14.2, fc="#FFF1F2", ec="#E11D48", lw=1.3, ls="--", r=1.6, zorder=3)
    ax.text(38.75, 88.2, "Trajectory Self-Supervised 3D Affordance Labels (Zero Manual)", fontsize=8.0, fontweight="bold", color="#9F1239", ha="center", va="center", zorder=4)
    ax.text(
        38.75,
        83.1,
        "• Action Type  y_type ∈ {0: none, 1: grasp, 2: place} (with real negatives)\n"
        "• 3D Motion Dir  d_gt  +  Relative 3D Offset  Δp_aff = p_eef(t_ev) − p_eef(t)\n"
        "• Real Frame Indices step_idx (Δt)  &  Calibration-Free Base Coordinates",
        fontsize=7.4,
        color="#881337",
        ha="center",
        va="center",
        linespacing=1.42,
        zorder=4,
    )
    ax.text(38.75, 77.6, "Offline precomputation + FPS metadata sync (keyframe_labeler.py)", fontsize=7.2, style="italic", color="#BE123C", ha="center", va="center", zorder=4)

    draw_box(ax, 74.0, 75.8, 105.5, 15.0, fc="#FEF3C7", ec="#D97706", lw=1.8, r=1.8, zorder=3)
    ax.text(126.75, 88.6, "Persistent 3D Affordance Memory Bank  M_t   (N_m ≤ 64 slots, ToMe Consolidated)", fontsize=9.5, fontweight="bold", color="#92400E", ha="center", va="center", zorder=4)

    slot_specs = [
        (77.0, "#DBEAFE", "#2563EB", "Slot 1: Handle\nh_1, grasp, Δp_1\nt_1"),
        (96.0, "#DCFCE7", "#16A34A", "Slot 2: Bowl\nh_2, grasp, Δp_2\nt_2"),
        (115.0, "#FCE7F3", "#DB2777", "Slot 3: Plate\nh_3, place, Δp_3\nt_3"),
        (134.0, "#F3F4F6", "#6B7280", "Unmatched Slot\nc_k ≈ 0 ⇒ η_k ≈ 0\n(>95% preserved)"),
    ]
    for sx, sfc, sec, stxt in slot_specs:
        draw_box(ax, sx, 79.4, 17.2, 7.2, fc=sfc, ec=sec, lw=1.2, r=1.0, zorder=4)
        ax.text(sx + 8.6, 83.0, stxt, fontsize=7.3, color="#1E293B", ha="center", va="center", linespacing=1.25, zorder=5)
    ax.text(154.0, 83.0, "•••", fontsize=14, fontweight="bold", color="#B45309", ha="center", va="center", zorder=5)
    draw_box(ax, 157.5, 79.4, 19.2, 7.2, fc="#FFFBEB", ec="#D97706", lw=1.1, ls=":", r=1.0, zorder=4)
    ax.text(167.1, 83.0, "Cos < τ & s > 0.5\nToMe merge closest\npair (MemoryVLA)", fontsize=7.0, color="#92400E", ha="center", va="center", linespacing=1.25, zorder=5)

    ax.text(
        126.75,
        77.3,
        "Each slot stores:  (4D feature h_k ∈ ℝ^512,   Affordance f_k^aff = [p_none, p_grasp, p_place, dir, Δp_aff] ∈ ℝ^9,   frame_idx t_k^m)",
        fontsize=7.3,
        color="#78350F",
        ha="center",
        va="center",
        zorder=4,
    )

    # ------------------------------------------------------------------
    # BAND 2 (MIDDLE): 4-Frame RGB -> WNM VGGT-Omega -> Affordance Focus -> UMA
    # ------------------------------------------------------------------
    draw_box(ax, 9.5, 47.0, 14.5, 14.5, fc="#EFF6FF", ec="#3B82F6", lw=1.6, r=1.4, zorder=3)
    ax.text(16.75, 57.8, "4-Frame RGB\nHistory", fontsize=9.0, fontweight="bold", color="#1E3A8A", ha="center", va="center", zorder=4)
    ax.text(16.75, 50.8, "[B, T=4, 3, H, W]\n(Last frame → SigLIP)", fontsize=7.4, color="#1D4ED8", ha="center", va="center", linespacing=1.3, zorder=4)

    # Reused WNM VGGT-Omega Conditioner
    draw_box(ax, 27.0, 44.5, 23.5, 19.5, fc="#FFF7ED", ec="#EA580C", lw=1.7, r=1.5, zorder=3)
    ax.text(38.75, 61.3, "WNM VGGT-Ω", fontsize=9.2, fontweight="bold", color="#9A3412", ha="center", va="center", zorder=4)
    draw_badge(ax, 38.75, 58.1, "Reused Frontend", fc="#FFEDD5", ec="#EA580C", tc="#9A3412", fs=7.0, w=14.5, h=2.4)
    ax.text(
        38.75,
        51.0,
        "Frozen Aggregator\n(Patch + Scene Tokens)\n+ WNM 4D Adapter\n→ G_t [B, 32, 512]",
        fontsize=7.3,
        color="#7C2D12",
        ha="center",
        va="center",
        linespacing=1.3,
        zorder=4,
    )

    # [Novel 1] Task-Conditioned Affordance Focus Head
    draw_box(ax, 53.5, 44.5, 30.0, 19.5, fc="#CCFBF1", ec="#0D9488", lw=2.0, r=1.6, zorder=3)
    ax.text(68.5, 61.5, "Task-Cond Affordance Focus", fontsize=9.1, fontweight="bold", color="#115E59", ha="center", va="center", zorder=4)
    draw_badge(ax, 68.5, 58.3, "Innovation 1", fc="#0D9488", ec="#0F766E", tc="#FFFFFF", fs=7.2, w=11.5, h=2.4)
    ax.text(
        68.5,
        51.0,
        "G̃_t = G_t + CrossAttn(G_t, L_task)\nCls [none/grasp/place] + Dir + Δp_aff [3]\nQ^obs = G̃_t·(1+α·s̃) + Embed(f^aff∈ℝ^9)\n→ [B, 32, 512] + (obs_aff, score s_i)",
        fontsize=7.0,
        color="#134E4A",
        ha="center",
        va="center",
        linespacing=1.30,
        zorder=4,
    )

    # Concat circle
    concat_c = Circle((89.5, 54.25), radius=2.2, facecolor="#FFFFFF", edgecolor="#0F766E", linewidth=1.8, zorder=5)
    ax.add_patch(concat_c)
    ax.text(89.5, 54.25, "⊕", fontsize=14, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=6)
    ax.text(94.2, 58.0, "Q^uni\n[48, 512]", fontsize=7.0, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=5)

    # [Novel 2] Selective Affordance-UMA
    draw_box(ax, 98.5, 43.8, 51.0, 21.0, fc="#EDE9FE", ec="#7C3AED", lw=2.0, r=1.6, zorder=3)
    ax.text(124.0, 62.3, "Affordance-Guided Selective UMA  (L = 2, d = 512)", fontsize=9.1, fontweight="bold", color="#4C1D95", ha="center", va="center", zorder=4)
    draw_badge(ax, 124.0, 59.1, "Innovation 2", fc="#7C3AED", ec="#5B21B6", tc="#FFFFFF", fs=7.2, w=11.5, h=2.4)

    draw_box(ax, 100.0, 50.0, 22.0, 7.2, fc="#FFFFFF", ec="#8B5CF6", lw=1.1, r=1.0, zorder=4)
    ax.text(111.0, 53.6, "Self-Attention\nQ^obs ↔ Q^read\n(Task Queries Memory)", fontsize=7.2, color="#5B21B6", ha="center", va="center", linespacing=1.22, zorder=5)

    draw_box(ax, 123.8, 50.0, 24.2, 7.2, fc="#FFFFFF", ec="#8B5CF6", lw=1.1, r=1.0, zorder=4)
    ax.text(135.9, 53.6, "Selective Cross-Attn\nQ^uni × K_mem^T (+ TimePE)\nÃ_ik = s_i · A_ik [32×64]", fontsize=7.1, color="#5B21B6", ha="center", va="center", linespacing=1.22, zorder=5)

    draw_box(ax, 100.0, 45.0, 22.0, 4.0, fc="#DCFCE7", ec="#16A34A", lw=1.1, r=0.8, zorder=4)
    ax.text(111.0, 47.0, "Read: Z^mem [16, 512]", fontsize=7.3, fontweight="bold", color="#166534", ha="center", va="center", zorder=5)

    draw_box(ax, 123.8, 45.0, 24.2, 4.0, fc="#FAE8FF", ec="#A21CAF", lw=1.1, r=0.8, zorder=4)
    ax.text(135.9, 47.0, "Write: η_k = c_k · σ(MLP)", fontsize=7.1, fontweight="bold", color="#86198F", ha="center", va="center", zorder=5)

    # Q^read
    draw_box(ax, 78.5, 36.2, 22.0, 4.8, fc="#FEF9C3", ec="#CA8A04", lw=1.3, r=1.0, zorder=5)
    ax.text(89.5, 38.6, "Q^read [16, 512]\n(q_learn + Proj(L_task_pool))", fontsize=6.9, fontweight="bold", color="#854D0E", ha="center", va="center", linespacing=1.2, zorder=6)

    # ------------------------------------------------------------------
    # BAND 3 (BOTTOM): SigLIP -> GatedGeoFusion -> PaliGemma-3B -> Action Expert
    # ------------------------------------------------------------------
    draw_box(ax, 27.0, 21.2, 24.0, 12.0, fc="#F1F5F9", ec="#64748B", lw=1.6, ls="--", r=1.4, zorder=3)
    ax.text(39.0, 30.2, "SigLIP Vision Tower", fontsize=9.1, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=4)
    draw_badge(ax, 39.0, 26.8, "Frozen", fc="#E2E8F0", ec="#64748B", tc="#334155", fs=7.2, w=7.5, h=2.3)
    ax.text(39.0, 23.3, "2D Tokens [B, N_img, 2048]", fontsize=7.4, color="#475569", ha="center", va="center", zorder=4)

    draw_box(ax, 27.0, 12.6, 24.0, 6.6, fc="#EFF6FF", ec="#3B82F6", lw=1.4, r=1.2, zorder=3)
    ax.text(39.0, 15.9, "Language Instruction L\nTokenizer + Embed [L, 2048]", fontsize=7.4, fontweight="bold", color="#1E3A8A", ha="center", va="center", linespacing=1.25, zorder=4)

    draw_box(ax, 102.0, 19.8, 30.5, 14.2, fc="#ECFDF5", ec="#059669", lw=2.0, r=1.5, zorder=3)
    ax.text(117.25, 31.6, "GatedGeoFusion (Zero-Init)", fontsize=9.1, fontweight="bold", color="#065F46", ha="center", va="center", zorder=4)
    draw_badge(ax, 117.25, 28.5, "Non-Destructive Plug-in", fc="#059669", ec="#047857", tc="#FFFFFF", fs=7.0, w=19.0, h=2.3)
    ax.text(
        117.25,
        23.4,
        "h = FFN(CA(img_emb, [Z^mem; Q^obs]))\nout = img_emb + (1 − g) · h   (g≈0.98 at init)",
        fontsize=6.8,
        color="#064E3B",
        ha="center",
        va="center",
        linespacing=1.35,
        zorder=4,
    )

    draw_box(ax, 137.0, 14.0, 21.5, 19.8, fc="#FFF7ED", ec="#EA580C", lw=1.8, r=1.5, zorder=3)
    ax.text(147.75, 30.8, "PaliGemma-3B", fontsize=9.5, fontweight="bold", color="#9A3412", ha="center", va="center", zorder=4)
    draw_badge(ax, 147.75, 27.2, "LoRA (r=16)", fc="#FFEDD5", ec="#EA580C", tc="#9A3412", fs=7.2, w=10.5, h=2.4)
    ax.text(
        147.75,
        20.0,
        "Prefix Sequence:\n[Fused 2D; Lang]\n→ Prefix KV Cache\n(Only final step t=S−1)",
        fontsize=7.4,
        color="#7C2D12",
        ha="center",
        va="center",
        linespacing=1.32,
        zorder=4,
    )

    draw_box(ax, 162.5, 14.0, 17.5, 19.8, fc="#FFF7ED", ec="#C2410C", lw=1.8, r=1.5, zorder=3)
    ax.text(171.25, 30.8, "Action Expert\n(300M)", fontsize=9.2, fontweight="bold", color="#9A3412", ha="center", va="center", linespacing=1.15, zorder=4)
    draw_badge(ax, 171.25, 25.8, "Full Finetune", fc="#FFEDD5", ec="#C2410C", tc="#9A3412", fs=7.0, w=11.5, h=2.3)
    ax.text(
        171.25,
        19.6,
        "Flow Matching\n10-step Euler\n→ Chunk [H, 7]",
        fontsize=7.5,
        fontweight="bold",
        color="#7C2D12",
        ha="center",
        va="center",
        linespacing=1.35,
        zorder=4,
    )

    # ------------------------------------------------------------------
    # Arrows & Data Wires
    # ------------------------------------------------------------------
    draw_arrow(ax, (24.0, 54.25), (27.0, 54.25), color="#1D4ED8")
    draw_arrow(ax, (50.5, 54.25), (53.5, 54.25), color="#0F766E")
    draw_arrow(ax, (83.5, 54.25), (87.3, 54.25), color="#0F766E")
    draw_arrow(ax, (91.7, 54.25), (98.5, 54.25), color="#5B21B6")
    draw_arrow(ax, (122.0, 53.6), (123.8, 53.6), color="#6D28D9", lw=1.4)

    # 4-Frame RGB down to SigLIP
    draw_polyline(ax, [(16.75, 47.0), (16.75, 27.2), (27.0, 27.2)], color="#2563EB", lw=1.7)

    # SigLIP -> GatedGeoFusion -> PaliGemma -> Action Expert
    draw_arrow(ax, (51.0, 27.2), (102.0, 27.2), color="#475569", lw=1.7)
    draw_arrow(ax, (132.5, 27.2), (137.0, 27.2), color="#059669", lw=1.8)
    draw_arrow(ax, (158.5, 24.0), (162.5, 24.0), color="#EA580C", lw=1.8)

    # Language Tokens -> PaliGemma, -> Affordance Focus, AND -> Q^read
    draw_polyline(ax, [(51.0, 15.9), (134.0, 15.9), (137.0, 18.5)], color="#2563EB", lw=1.6)
    draw_polyline(ax, [(68.0, 15.9), (68.0, 44.5)], color="#CA8A04", lw=1.5, halo=True)
    draw_polyline(ax, [(68.0, 38.6), (78.5, 38.6)], color="#CA8A04", lw=1.5, halo=True)
    ax.text(68.0, 31.0, "Pure Task L_task", fontsize=7.0, fontweight="bold", color="#A16207", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#FDE68A", lw=0.7), zorder=6)

    draw_arrow(ax, (89.5, 41.0), (89.5, 52.05), color="#CA8A04", lw=1.6)

    # Synergistic [Z^mem; Q^obs] down from UMA + Current into GatedGeoFusion
    draw_polyline(ax, [(114.5, 45.0), (114.5, 34.0)], color="#16A34A", lw=2.0, halo=True)
    ax.text(124.5, 38.8, "[Z^mem(16); Q^obs(32)] [48, 512]", fontsize=7.2, fontweight="bold", color="#15803D", ha="center", va="center", zorder=6)

    # Read & Write arrows between Memory Bank and UMA
    draw_arrow(ax, (118.0, 75.8), (118.0, 64.8), color="#D97706", lw=2.4, mutation_scale=15.0)
    ax.text(126.2, 70.3, "Read:\nK, V + TimeEnc(Δt)", fontsize=7.4, fontweight="bold", color="#B45309", ha="center", va="center", linespacing=1.2, zorder=6)

    draw_arrow(ax, (137.5, 64.8), (137.5, 75.8), color="#9333EA", lw=2.4, mutation_scale=15.0)
    ax.text(158.0, 70.3, "Selective Write (Ã = s·A → c_k·η_k):\nProtected Update | ToMe Merge", fontsize=7.4, fontweight="bold", color="#7E22CE", ha="center", va="center", linespacing=1.25, zorder=6)

    # ------------------------------------------------------------------
    # Clean 2-Loss Supervision Callouts
    # ------------------------------------------------------------------
    draw_badge(ax, 68.5, 70.3, "L_aff (Cls w/ none + Dir + Δp_aff)", fc="#FEF2F2", ec="#DC2626", tc="#991B1B", fs=7.0, w=28.0, h=2.8)
    draw_arrow(ax, (48.0, 76.2), (62.0, 71.7), color="#DC2626", lw=1.3, ls="--", mutation_scale=10.0)
    draw_arrow(ax, (68.5, 64.0), (68.5, 68.9), color="#DC2626", lw=1.3, ls="--", mutation_scale=9.5)

    draw_badge(ax, 171.25, 38.2, "L_flow_action (MSE)", fc="#FEF2F2", ec="#DC2626", tc="#991B1B", fs=7.2, w=17.5, h=2.8)
    draw_arrow(ax, (171.25, 33.8), (171.25, 36.8), color="#DC2626", lw=1.3, ls="--", mutation_scale=9.5)

    # ------------------------------------------------------------------
    # Footer Bar
    # ------------------------------------------------------------------
    draw_box(ax, 4.5, 2.0, 177.5, 7.2, fc="#F8FAFC", ec="#CBD5E1", lw=1.2, r=1.4, zorder=2)
    ax.text(
        93.25,
        6.7,
        "Objective:  L = L_flow + λ_a (L_cls(none+pos) + 0.5 L_dir + 0.5 L_pos + 0.05 L_sparse)    (+ optional stop-grad L_temporal)",
        fontsize=9.1,
        fontweight="bold",
        color="#0F172A",
        ha="center",
        va="center",
        zorder=3,
    )
    ax.text(
        93.25,
        3.7,
        "Training & Eval Alignment:  Official pi0.5 Preprocessor + Dynamic Dataset FPS + Per-Step WNM Queue;  "
        "History steps (0..S−2) run WNM + Affordance-UMA only.",
        fontsize=8.1,
        color="#475569",
        ha="center",
        va="center",
        zorder=3,
    )

    for ext in ("png", "pdf", "svg"):
        out_path = OUT_DIR / f"affordmem_pi05_framework.{ext}"
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"Saved streamlined framework figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
