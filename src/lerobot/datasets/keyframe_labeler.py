"""Rule-based keyframe & self-supervised 3D affordance labeling for episodes.

Adapted from GeoMem-VLA (`keyframe_labeler.py`) and extended with automatic
3D affordance extraction (`aff_xyz`, `aff_type`, `aff_dir`, `aff_valid`) from
demonstration trajectories without any manual annotation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_PRIORITY = {"gripper": 3, "last": 2, "bottleneck": 1, "turn": 1}


@dataclass
class KeyframeConfig:
    """Thresholds tuned on LIBERO (delta-xyz actions, binary gripper)."""

    gripper_cols: tuple[int, ...] = (-1,)
    eef_cols: tuple[int, ...] = (0, 1, 2)
    rot_cols: tuple[int, ...] | None = None
    vel_quantile: float = 0.15
    bottleneck_min_run: int = 2
    turn_angle_deg: float = 60.0
    turn_min_speed: float = 0.5
    min_interval: int = 12
    include_last: bool = True
    warmup: int = 2
    soft_sigma: float = 3.0


@dataclass
class KeyframeResult:
    keyframe: np.ndarray
    reason: list[tuple[int, str]] = field(default_factory=list)
    raw_counts: dict[str, int] = field(default_factory=dict)
    prior: np.ndarray | None = None


def proximity_prior(keyframe: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth Gaussian proximity prior around discrete keyframes for BCE write supervision."""
    T = len(keyframe)
    idx = np.nonzero(keyframe)[0]
    if T == 0 or idx.size == 0 or sigma <= 0:
        return keyframe.astype(np.float32)
    dist = np.abs(np.arange(T)[:, None] - idx[None, :]).min(axis=1)
    return np.exp(-(dist.astype(np.float64) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def compute_keyframes(
    state: np.ndarray,
    action: np.ndarray,
    cfg: KeyframeConfig | None = None,
    pos: np.ndarray | None = None,
) -> KeyframeResult:
    """Detect gripper transitions, pause bottlenecks, direction turns, and completion."""
    cfg = cfg or KeyframeConfig()
    state = np.asarray(state, dtype=np.float64)
    action = np.asarray(action, dtype=np.float64)
    pos_src = state if pos is None else np.asarray(pos, dtype=np.float64)
    if state.ndim != 2 or action.ndim != 2 or pos_src.ndim != 2:
        raise ValueError(f"state/action/pos must be 2-D, got {state.shape}, {action.shape}, {pos_src.shape}")
    T = len(state)
    if len(action) != T or len(pos_src) != T:
        raise ValueError(f"Length mismatch: state={T}, action={len(action)}, pos={len(pos_src)}")
    if T == 0:
        return KeyframeResult(keyframe=np.zeros(0, dtype=bool))

    candidates: list[tuple[int, str]] = []

    # 1) Gripper transitions
    for col in cfg.gripper_cols:
        grip = action[:, col]
        for t in np.nonzero(np.diff(grip) != 0)[0] + 2:
            if t < T:
                candidates.append((int(t), "gripper"))

    # 2) Bottleneck poses
    eef = pos_src[:, list(cfg.eef_cols)]
    step = np.diff(eef, axis=0)
    speed = np.concatenate([[0.0], np.linalg.norm(step, axis=1)])
    moving = speed[speed > 0]
    med = float(np.median(moving)) if moving.size else 0.0
    if med > 0:
        at_rest = speed < cfg.vel_quantile * med
        at_rest[: cfg.warmup] = False
        t = cfg.warmup
        while t < T:
            if not at_rest[t]:
                t += 1
                continue
            run_end = t
            while run_end < T and at_rest[run_end]:
                run_end += 1
            if (run_end - t) >= cfg.bottleneck_min_run and t > 0 and not at_rest[t - 1]:
                candidates.append((int(t), "bottleneck"))
            t = run_end

        # 3) Direction changepoints
        norms = np.linalg.norm(step, axis=1)
        cos_lim = np.cos(np.deg2rad(cfg.turn_angle_deg))
        for i in range(1, len(step)):
            a, b = norms[i - 1], norms[i]
            if a < cfg.turn_min_speed * med or b < cfg.turn_min_speed * med:
                continue
            cos = float(np.dot(step[i - 1], step[i]) / (a * b))
            if cos < cos_lim:
                candidates.append((int(i + 1), "turn"))

    # 4) Task completion
    if cfg.include_last and T > 0:
        candidates.append((T - 1, "last"))

    raw_counts: dict[str, int] = {}
    for _, r in candidates:
        raw_counts[r] = raw_counts.get(r, 0) + 1

    # 5) Priority-aware NMS
    candidates.sort(key=lambda c: (-_PRIORITY.get(c[1], 0), c[0]))
    kept: list[tuple[int, str]] = []
    for t, reason in candidates:
        if all(abs(t - k) >= cfg.min_interval for k, _ in kept):
            kept.append((t, reason))
    kept.sort()

    mask = np.zeros(T, dtype=bool)
    for t, _ in kept:
        mask[t] = True
    return KeyframeResult(
        keyframe=mask,
        reason=kept,
        raw_counts=raw_counts,
        prior=proximity_prior(mask, cfg.soft_sigma),
    )


def extract_episode_affordance_labels(
    state: np.ndarray,
    action: np.ndarray,
    cfg: KeyframeConfig | None = None,
    pos: np.ndarray | None = None,
    motion_horizon: int = 10,
    max_lookahead: int = 40,
) -> dict[str, np.ndarray]:
    """Derive self-supervised 3D affordance targets from a single episode trajectory.

    Returns dict of numpy arrays:
        event_prior:   [T] float32 in [0, 1]
        is_keyframe:   [T] bool
        aff_xyz:       [T, 3] float32 (upcoming interaction 3D position in base frame)
        aff_rel_xyz:   [T, 3] float32 (eef[t_ev] - eef[t], relative 3D displacement)
        aff_type:      [T] int64 (0=none, 1=grasp, 2=place)
        aff_dir:       [T, 3] float32 (normalized post-interaction motion vector)
        aff_valid:     [T] bool (True for all trajectory frames including `none` negatives)
        aff_pos_valid: [T] bool (True where upcoming interaction exists for dir/pos losses)
    """
    cfg = cfg or KeyframeConfig()
    res = compute_keyframes(state, action, cfg=cfg, pos=pos)
    pos_src = np.asarray(state if pos is None else pos, dtype=np.float32)
    act_arr = np.asarray(action, dtype=np.float32)
    T = len(pos_src)
    eef = pos_src[:, list(cfg.eef_cols)]

    # Identify gripper open->close (grasp=1) and close->open (place=2) events
    events: list[tuple[int, int]] = []
    for col in cfg.gripper_cols:
        grip = act_arr[:, col]
        diffs = np.diff(grip)
        for idx in np.nonzero(diffs != 0)[0]:
            t_ev = min(int(idx + 1), T - 1)
            # LIBERO convention: +1 = close (grasp), -1 = open (place)
            ev_type = 1 if diffs[idx] > 0 else 2
            events.append((t_ev, ev_type))

    # Fallback: if no gripper transitions exist, use bottlenecks as generic grasp/interaction targets
    if not events:
        for t_kf, r in res.reason:
            if r != "last":
                events.append((t_kf, 1))
    events.sort(key=lambda x: x[0])

    aff_xyz = np.zeros((T, 3), dtype=np.float32)
    aff_rel_xyz = np.zeros((T, 3), dtype=np.float32)
    aff_type = np.zeros(T, dtype=np.int64)
    aff_dir = np.zeros((T, 3), dtype=np.float32)
    # Every trajectory frame has a valid class label (either grasp/place within lookahead or `none` negative)
    aff_valid = np.ones(T, dtype=bool)
    aff_pos_valid = np.zeros(T, dtype=bool)

    ev_ptr = 0
    for t in range(T):
        while ev_ptr < len(events) and events[ev_ptr][0] < t:
            ev_ptr += 1
        if ev_ptr < len(events):
            t_ev, ev_type = events[ev_ptr]
            if (t_ev - t) <= max_lookahead:
                aff_xyz[t] = eef[t_ev]
                aff_rel_xyz[t] = eef[t_ev] - eef[t]
                aff_type[t] = ev_type
                t_future = min(t_ev + motion_horizon, T - 1)
                delta = eef[t_future] - eef[t_ev]
                norm = float(np.linalg.norm(delta))
                if norm > 1e-5:
                    aff_dir[t] = delta / norm
                else:
                    # Use approach direction if stationary after contact
                    t_prev = max(t_ev - motion_horizon, 0)
                    d_in = eef[t_ev] - eef[t_prev]
                    n_in = float(np.linalg.norm(d_in))
                    aff_dir[t] = (d_in / n_in) if n_in > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
                aff_pos_valid[t] = True

    return {
        "event_prior": res.prior if res.prior is not None else res.keyframe.astype(np.float32),
        "is_keyframe": res.keyframe,
        "aff_xyz": aff_xyz,
        "aff_rel_xyz": aff_rel_xyz,
        "aff_type": aff_type,
        "aff_dir": aff_dir,
        "aff_valid": aff_valid,
        "aff_pos_valid": aff_pos_valid,
    }
