#!/usr/bin/env python
"""Offline self-supervised keyframe & 3D affordance cache generator for LeRobot datasets.

Fast-path reads state/action columns directly from local parquet files via `pyarrow.parquet`
(bypassing video decoding & HF torch transforms), falling back to `LeRobotDataset` when needed.

Usage:
    python scripts/precompute_affordance_labels.py \
        --repo-id HuggingFaceVLA/libero \
        --root /path/to/libero \
        --output-dir data/afford_cache/libero \
        --eef-cols 0 1 2 --gripper-cols -1
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from lerobot.datasets.keyframe_labeler import KeyframeConfig, extract_episode_affordance_labels


def _arrow_col_to_2d_float32(col) -> np.ndarray:
    """Convert a PyArrow ChunkedArray (list or fixed_size_list) into [N, D] float32 ndarray."""
    import pyarrow as pa

    arr = col.combine_chunks()
    if pa.types.is_fixed_size_list(arr.type):
        return np.asarray(arr.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(
            len(arr), arr.type.list_size
        )
    return np.asarray(arr.to_pylist(), dtype=np.float32)


def _load_episodes_from_parquet(
    root: Path,
    state_key: str,
    action_key: str,
) -> dict[int, tuple[np.ndarray, np.ndarray]] | None:
    """Fast-path: load per-episode (state, action) arrays directly from `root/data/**/*.parquet`."""
    data_dir = root / "data"
    if not data_dir.is_dir():
        return None
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    if not parquet_files:
        return None

    import pyarrow.parquet as pq

    ep_chunks: dict[int, list[tuple[np.ndarray | None, np.ndarray, np.ndarray]]] = defaultdict(list)
    for pf in parquet_files:
        schema_names = set(pq.read_schema(pf).names)
        if not {"episode_index", state_key, action_key}.issubset(schema_names):
            continue
        has_frame_idx = "frame_index" in schema_names
        cols = ["episode_index", state_key, action_key] + (["frame_index"] if has_frame_idx else [])
        table = pq.read_table(pf, columns=cols)

        ep_ids = np.asarray(table["episode_index"].combine_chunks().to_numpy(zero_copy_only=False), dtype=np.int64)
        states = _arrow_col_to_2d_float32(table[state_key])
        actions = _arrow_col_to_2d_float32(table[action_key])
        frame_ids = (
            np.asarray(table["frame_index"].combine_chunks().to_numpy(zero_copy_only=False), dtype=np.int64)
            if has_frame_idx
            else None
        )

        # Split runs of identical episode_index efficiently (usually contiguous in parquet)
        change_idx = np.flatnonzero(ep_ids[1:] != ep_ids[:-1]) + 1
        bounds = np.concatenate(([0], change_idx, [len(ep_ids)]))
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            ep_id = int(ep_ids[start])
            f_slice = frame_ids[start:end] if frame_ids is not None else None
            ep_chunks[ep_id].append((f_slice, states[start:end], actions[start:end]))

    if not ep_chunks:
        return None

    episodes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ep_id, parts in ep_chunks.items():
        ep_state = np.concatenate([p[1] for p in parts], axis=0)
        ep_action = np.concatenate([p[2] for p in parts], axis=0)
        if parts[0][0] is not None:
            ep_frame = np.concatenate([p[0] for p in parts], axis=0)
            if len(ep_frame) > 1 and np.any(ep_frame[1:] < ep_frame[:-1]):
                order = np.argsort(ep_frame, kind="stable")
                ep_state = ep_state[order]
                ep_action = ep_action[order]
        episodes[ep_id] = (ep_state, ep_action)
    return episodes


def _load_episodes_from_lerobot(
    repo_id: str,
    root: str | None,
    state_key: str,
    action_key: str,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    hf = ds.hf_dataset
    ep_col = hf["episode_index"]
    states = hf[state_key]
    actions = hf[action_key]

    ep_rows: dict[int, list[int]] = defaultdict(list)
    for idx, ep in enumerate(ep_col):
        ep_rows[int(ep)].append(idx)

    episodes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ep_id, rows in ep_rows.items():
        episodes[ep_id] = (
            np.asarray([states[r] for r in rows], dtype=np.float32),
            np.asarray([actions[r] for r in rows], dtype=np.float32),
        )
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute 3D affordance & keyframe labels.")
    parser.add_argument("--repo-id", type=str, required=True, help="LeRobot dataset repo_id or local path.")
    parser.add_argument("--root", type=str, default=None, help="Optional local dataset root.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save ep_XXXXXX.pt files.")
    parser.add_argument("--state-key", type=str, default="observation.state")
    parser.add_argument("--action-key", type=str, default="action")
    parser.add_argument("--eef-cols", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gripper-cols", type=int, nargs="+", default=[-1])
    parser.add_argument("--motion-horizon", type=int, default=10)
    parser.add_argument("--max-lookahead", type=int, default=40)
    parser.add_argument("--soft-sigma", type=float, default=3.0)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = None
    if args.root is not None:
        episodes = _load_episodes_from_parquet(Path(args.root), args.state_key, args.action_key)
        if episodes is not None:
            print(f"[fast-parquet] Loaded {len(episodes)} episodes directly from {Path(args.root) / 'data'}", flush=True)
    if episodes is None:
        episodes = _load_episodes_from_lerobot(args.repo_id, args.root, args.state_key, args.action_key)

    cfg = KeyframeConfig(
        eef_cols=tuple(args.eef_cols),
        gripper_cols=tuple(args.gripper_cols),
        soft_sigma=args.soft_sigma,
    )

    total_kf = 0
    total_frames = 0
    total_none = 0
    total_grasp = 0
    total_place = 0

    for idx_ep, (ep_id, (ep_state, ep_action)) in enumerate(sorted(episodes.items()), start=1):
        labels = extract_episode_affordance_labels(
            ep_state,
            ep_action,
            cfg=cfg,
            motion_horizon=args.motion_horizon,
            max_lookahead=args.max_lookahead,
        )
        tensor_dict = {k: torch.from_numpy(v) for k, v in labels.items()}
        torch.save(tensor_dict, out_dir / f"ep_{ep_id:06d}.pt")

        total_frames += len(ep_state)
        total_kf += int(labels["is_keyframe"].sum())
        total_none += int((labels["aff_type"] == 0).sum())
        total_grasp += int((labels["aff_type"] == 1).sum())
        total_place += int((labels["aff_type"] == 2).sum())

        if idx_ep % 250 == 0:
            print(f"Processed {idx_ep}/{len(episodes)} episodes...", flush=True)

    num_eps = max(len(episodes), 1)
    denom = max(total_frames, 1)
    print(
        f"Saved {len(episodes)} episodes ({total_frames} frames) to {out_dir} | "
        f"avg keyframes/ep={total_kf / num_eps:.2f} | "
        f"none ratio={total_none / denom:.2%} | "
        f"grasp ratio={total_grasp / denom:.2%} | "
        f"place ratio={total_place / denom:.2%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
