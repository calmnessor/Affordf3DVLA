"""Episode-aware sparse history window dataset for AffordMem-Pi05 training.

Each item yields:
  - Current-frame multi-view images (for SigLIP) + language tokens + action chunk
  - wnm_geometry_history: [S, T_wnm, 3, H, W] (for each of the S selected episode steps,
    supplies the preceding T_wnm consecutive frames needed by WNMGeometryConditioner)
  - Self-supervised affordance targets (aff_type, aff_dir, aff_valid) per step
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class EpisodeWindowDataset(Dataset):
    """Wraps a frame-level LeRobotDataset to yield ordered S-step episode windows + WNM history."""

    def __init__(
        self,
        base_dataset: Any,
        window_size: int = 6,
        wnm_history: int = 4,
        wnm_image_key: str | None = None,
        afford_cache_dir: str | Path | None = None,
        image_keys: list[str] | None = None,
        action_key: str = "action",
        state_key: str = "observation.state",
        lang_token_key: str = "observation.language.tokens",
        lang_mask_key: str = "observation.language.attention_mask",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.base = base_dataset
        self.window_size = max(1, window_size)
        self.wnm_history = max(1, wnm_history)
        self.wnm_image_key = wnm_image_key
        self.cache_dir = Path(afford_cache_dir) if afford_cache_dir else None
        self.image_keys = image_keys
        self.action_key = action_key
        self.state_key = state_key
        self.lang_token_key = lang_token_key
        self.lang_mask_key = lang_mask_key
        self.rng = np.random.default_rng(seed)

        self.episode_to_indices: dict[int, list[int]] = {}
        self.index_to_ep_pos: list[tuple[int, int]] = []
        self._build_episode_index()
        self._cache_mem: dict[int, dict[str, torch.Tensor]] = {}

    def _build_episode_index(self) -> None:
        if hasattr(self.base, "hf_dataset") and "episode_index" in self.base.hf_dataset.column_names:
            ep_ids = self.base.hf_dataset["episode_index"]
        elif hasattr(self.base, "episode_indices"):
            ep_ids = self.base.episode_indices
        else:
            ep_ids = [int(self.base[i]["episode_index"]) for i in range(len(self.base))]

        for global_idx, ep in enumerate(ep_ids):
            ep_int = int(ep.item() if hasattr(ep, "item") else ep)
            if ep_int not in self.episode_to_indices:
                self.episode_to_indices[ep_int] = []
            local_pos = len(self.episode_to_indices[ep_int])
            self.episode_to_indices[ep_int].append(global_idx)
            self.index_to_ep_pos.append((ep_int, local_pos))

    def _load_episode_cache(self, ep_id: int) -> dict[str, torch.Tensor] | None:
        if self.cache_dir is None:
            return None
        if ep_id in self._cache_mem:
            return self._cache_mem[ep_id]
        path = self.cache_dir / f"ep_{ep_id:06d}.pt"
        if not path.is_file():
            return None
        data = torch.load(path, map_location="cpu", weights_only=True)
        self._cache_mem[ep_id] = data
        return data

    def _sample_window_positions(self, local_cur: int, cache: dict[str, torch.Tensor] | None) -> list[int]:
        s = self.window_size
        if s == 1:
            return [local_cur]
        if local_cur == 0:
            return [0] * s

        selected: set[int] = {0, local_cur}
        if cache is not None and "is_keyframe" in cache:
            kf_mask = cache["is_keyframe"][:local_cur].numpy()
            kf_pos = np.nonzero(kf_mask)[0]
            if len(kf_pos) > 0:
                take_k = min(len(kf_pos), max(1, (s - 2) // 2 + 1))
                selected.update(int(x) for x in kf_pos[-take_k:])

        if len(selected) < s:
            pool = [i for i in range(local_cur) if i not in selected]
            need = s - len(selected)
            if len(pool) >= need:
                lin_idx = np.linspace(0, len(pool) - 1, num=need, dtype=int)
                for li in lin_idx:
                    selected.add(pool[int(li)])
            else:
                selected.update(pool)

        ordered = sorted(selected)
        if len(ordered) > s:
            ordered = [ordered[0]] + ordered[-(s - 1) :]
        while len(ordered) < s:
            ordered.insert(0, ordered[0])
        return ordered

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_id, local_cur = self.index_to_ep_pos[idx]
        ep_indices = self.episode_to_indices[ep_id]
        cache = self._load_episode_cache(ep_id)
        local_positions = self._sample_window_positions(local_cur, cache)

        cur_frame = self.base[ep_indices[local_positions[-1]]]
        img_keys = self.image_keys or [k for k in cur_frame if k.startswith("observation.images.")]
        wnm_key = self.wnm_image_key if (self.wnm_image_key and self.wnm_image_key in cur_frame) else img_keys[0]

        out: dict[str, Any] = {}
        # Current frame images for SigLIP (only final step runs PaliGemma + Action Expert)
        for k in img_keys:
            out[k] = cur_frame[k]

        # Build [S, T_wnm, 3, H, W] short-horizon WNM histories for each sampled memory step
        step_histories = []
        for pos in local_positions:
            hist_frames = []
            for dt in range(-self.wnm_history + 1, 1):
                p_clamped = max(0, pos + dt)
                f_hist = self.base[ep_indices[p_clamped]]
                hist_frames.append(f_hist[wnm_key])
            step_histories.append(torch.stack(hist_frames, dim=0))
        out["wnm_geometry_history"] = torch.stack(step_histories, dim=0)  # [S, T_wnm, 3, H, W]

        if self.state_key in cur_frame:
            out[self.state_key] = cur_frame[self.state_key]
        if self.action_key in cur_frame:
            out[self.action_key] = cur_frame[self.action_key]

        for lk in (self.lang_token_key, self.lang_mask_key):
            if lk in cur_frame:
                out[lk] = cur_frame[lk]
        if "task" in cur_frame:
            out["task"] = cur_frame["task"]
        out["step_frame_indices"] = torch.tensor(local_positions, dtype=torch.float32)

        target_keys = ("aff_type", "aff_dir", "aff_rel_xyz", "aff_xyz", "aff_valid", "aff_pos_valid")
        if cache is not None:
            pos_t = torch.tensor(local_positions, dtype=torch.long)
            for ck in target_keys:
                if ck in cache:
                    out[ck] = cache[ck][pos_t]
        else:
            for ck in target_keys:
                if ck in cur_frame:
                    out[ck] = torch.stack([torch.as_tensor(self.base[ep_indices[p]][ck]) for p in local_positions], dim=0)

        # Backwards compatibility with older precomputed caches missing negative/relative-3D fields
        if "aff_type" in out:
            if "aff_pos_valid" not in out:
                base_valid = out["aff_valid"].bool() if "aff_valid" in out else torch.ones_like(out["aff_type"], dtype=torch.bool)
                out["aff_pos_valid"] = base_valid & (out["aff_type"] > 0)
            if "aff_rel_xyz" not in out:
                out["aff_rel_xyz"] = torch.zeros(len(local_positions), 3, dtype=torch.float32)
            out["aff_valid"] = torch.ones_like(out["aff_type"], dtype=torch.bool)

        return out
