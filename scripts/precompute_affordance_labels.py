#!/usr/bin/env python
"""Offline self-supervised keyframe & 3D affordance cache generator for LeRobot datasets.

Usage:
    python scripts/precompute_affordance_labels.py \
        --repo-id HuggingFaceVLA/libero \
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
from lerobot.datasets.lerobot_dataset import LeRobotDataset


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

    ds = LeRobotDataset(args.repo_id, root=args.root)
    hf = ds.hf_dataset
    ep_col = hf["episode_index"]
    states = hf[args.state_key]
    actions = hf[args.action_key]

    ep_rows: dict[int, list[int]] = defaultdict(list)
    for idx, ep in enumerate(ep_col):
        ep_rows[int(ep)].append(idx)

    cfg = KeyframeConfig(
        eef_cols=tuple(args.eef_cols),
        gripper_cols=tuple(args.gripper_cols),
        soft_sigma=args.soft_sigma,
    )

    total_kf = 0
    total_frames = 0
    total_grasp = 0
    total_place = 0

    for ep_id, rows in sorted(ep_rows.items()):
        ep_state = np.asarray([states[r] for r in rows], dtype=np.float32)
        ep_action = np.asarray([actions[r] for r in rows], dtype=np.float32)
        labels = extract_episode_affordance_labels(
            ep_state,
            ep_action,
            cfg=cfg,
            motion_horizon=args.motion_horizon,
            max_lookahead=args.max_lookahead,
        )
        tensor_dict = {k: torch.from_numpy(v) for k, v in labels.items()}
        torch.save(tensor_dict, out_dir / f"ep_{ep_id:06d}.pt")

        total_frames += len(rows)
        total_kf += int(labels["is_keyframe"].sum())
        total_grasp += int((labels["aff_type"] == 1).sum())
        total_place += int((labels["aff_type"] == 2).sum())

    num_eps = max(len(ep_rows), 1)
    print(
        f"Saved {len(ep_rows)} episodes to {out_dir} | "
        f"avg keyframes/ep={total_kf / num_eps:.2f} | "
        f"grasp ratio={total_grasp / max(total_frames, 1):.2%} | "
        f"place ratio={total_place / max(total_frames, 1):.2%}"
    )


if __name__ == "__main__":
    main()
