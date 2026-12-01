#!/usr/bin/env python
"""End-to-end unit tests for Streamlined AffordMem-Pi0.5 (WNM VGGT-Omega + Affordance Focus + Single-Gate UMA)."""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _ensure_standalone_namespace() -> bool:
    try:
        import draccus  # noqa: F401
        return True
    except ImportError:
        for pkg_name, pkg_dir in [
            ("lerobot", SRC_ROOT / "lerobot"),
            ("lerobot.datasets", SRC_ROOT / "lerobot/datasets"),
            ("lerobot.policies", SRC_ROOT / "lerobot/policies"),
            ("lerobot.policies.common", SRC_ROOT / "lerobot/policies/common"),
            ("lerobot.policies.pi05", SRC_ROOT / "lerobot/policies/pi05"),
        ]:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(pkg_dir)]
            sys.modules[pkg_name] = pkg
        return False


_HAS_FULL_LEROBOT = _ensure_standalone_namespace()

from lerobot.datasets.episode_window_dataset import EpisodeWindowDataset  # noqa: E402
from lerobot.datasets.keyframe_labeler import KeyframeConfig, extract_episode_affordance_labels  # noqa: E402
from lerobot.policies.common.gated_geo_fusion import GatedGeoFusion, ZeroInitPrefixProjector  # noqa: E402
from lerobot.policies.common.wnm_geometry_conditioner import MockWNMGeometryConditioner  # noqa: E402
from lerobot.policies.pi05.affordance_encoder import WNMAffordanceFocusEncoder, compute_affordance_loss  # noqa: E402
from lerobot.policies.pi05.affordance_uma import AffordanceUMABank, compute_temporal_consistency_loss  # noqa: E402


def test_zero_init_fusion_invariance() -> None:
    torch.manual_seed(0)
    obs = torch.randn(2, 64, 2048)
    z_mem = torch.randn(2, 16, 768)

    fusion = GatedGeoFusion(obs_dim=2048, geo_dim=768, num_heads=8, gate_bias_init=4.0)
    out = fusion(obs, z_mem)
    assert out.shape == obs.shape
    diff = (out - obs).abs().max().item()
    assert diff < 1e-5, f"Expected exact residual zero-init, got max diff={diff}"

    proj = ZeroInitPrefixProjector(geo_dim=768, llm_dim=2048)
    assert proj(z_mem).abs().max().item() < 1e-6


def test_wnm_affordance_focus_and_loss() -> None:
    torch.manual_seed(1)
    wnm = MockWNMGeometryConditioner(output_dim=768, history_len=4, target_grid=(2, 4, 4), resolution=224)
    enc = WNMAffordanceFocusEncoder(d_mem=768, use_afford_focus=True)

    hist = torch.rand(2, 4, 3, 224, 224)
    g_tok = wnm(hist)
    assert g_tok.shape == (2, 32, 768)

    out = enc(g_tok)
    assert out["q_obs"].shape == (2, 32, 768)
    assert out["obs_aff"].shape == (2, 32, 6)
    assert out["aff_score"].shape == (2, 32)

    losses = compute_affordance_loss(
        out,
        target_type=torch.tensor([1, 2], dtype=torch.long),
        target_dir=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        target_valid=torch.tensor([True, True]),
    )
    losses["loss_affordance"].backward()
    assert enc.saliency_head[-1].weight.grad is not None
    assert enc.dir_head[-1].weight.grad is not None


def test_streamlined_uma_multi_step_and_gradients() -> None:
    torch.manual_seed(2)
    wnm = MockWNMGeometryConditioner(output_dim=256, history_len=4, target_grid=(2, 4, 4), resolution=128)
    enc = WNMAffordanceFocusEncoder(d_mem=256, use_afford_focus=True)
    uma = AffordanceUMABank(d_mem=256, d_lang=512, num_read=16, num_layers=2, num_heads=4, max_slots=64, use_uma=True)

    b = 2
    lang_pool = torch.randn(b, 512)
    state = None
    temp_losses = []
    aff_losses = []

    for step in range(6):
        keep_grad = step >= 4
        hist = torch.rand(b, 4, 3, 128, 128)
        with torch.set_grad_enabled(keep_grad):
            g_tok = wnm(hist)
            eo = enc(g_tok)
            prev_feats = state.feats if state is not None else None
            z_mem, state, aux = uma.step(
                state, eo["q_obs"], eo["obs_aff"], eo["aff_score"], lang_pool, detach_state=not keep_grad
            )
            if keep_grad:
                al = compute_affordance_loss(
                    eo,
                    target_type=torch.tensor([1, 2], dtype=torch.long),
                    target_dir=torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
                    target_valid=torch.tensor([True, True]),
                )
                aff_losses.append(al["loss_affordance"])
                temp_losses.append(compute_temporal_consistency_loss(aux["eta"], prev_feats, state))

    assert z_mem.shape == (b, 16, 256)
    assert state is not None and state.cur_step == 6
    assert (aux["active_slots"] <= 64).all()

    action_proxy = z_mem.pow(2).mean()
    total = action_proxy + 0.5 * sum(aff_losses) + 0.1 * sum(temp_losses)
    total.backward()

    eta_grad = uma.eta_mlp[0].weight.grad
    sal_grad = enc.saliency_head[-1].weight.grad
    assert eta_grad is not None and eta_grad.abs().sum().item() > 0, "Gradient must propagate into single gate eta_mlp"
    assert sal_grad is not None and sal_grad.abs().sum().item() > 0


def test_ablation_modes_wnm_only_and_decoupled() -> None:
    torch.manual_seed(3)
    wnm = MockWNMGeometryConditioner(output_dim=128, history_len=4, target_grid=(2, 4, 4), resolution=128)
    enc_no_focus = WNMAffordanceFocusEncoder(d_mem=128, use_afford_focus=False)
    uma_decoupled = AffordanceUMABank(d_mem=128, d_lang=256, num_read=8, num_layers=2, num_heads=4, use_uma=False)

    g_tok = wnm(torch.rand(1, 4, 3, 128, 128))
    eo = enc_no_focus(g_tok)
    assert torch.allclose(eo["q_obs"], g_tok)

    z_mem, state, _ = uma_decoupled.step(None, eo["q_obs"], eo["obs_aff"], eo["aff_score"], torch.randn(1, 256))
    assert z_mem.shape == (1, 8, 128)
    assert state.valid.sum().item() >= 32


class _MockEpBase(Dataset):
    def __init__(self, n_eps: int = 2, ep_len: int = 20):
        self.episode_indices = [ep for ep in range(n_eps) for _ in range(ep_len)]
        self.rows = []
        for ep in range(n_eps):
            for t in range(ep_len):
                self.rows.append({
                    "episode_index": ep,
                    "observation.images.image": torch.rand(3, 64, 64),
                    "observation.images.wrist": torch.rand(3, 64, 64),
                    "observation.state": torch.tensor([0.05 * t, 0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),
                    "action": torch.zeros(10, 7),
                    "observation.language.tokens": torch.ones(8, dtype=torch.long),
                    "observation.language.attention_mask": torch.ones(8, dtype=torch.bool),
                })

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        return self.rows[idx]


def test_keyframe_labeler_and_wnm_window_dataset() -> None:
    T = 30
    state = np.zeros((T, 8), dtype=np.float32)
    state[:, 0] = np.linspace(0.0, 0.5, T)
    state[:, 2] = 0.3
    action = np.zeros((T, 7), dtype=np.float32)
    action[10:22, -1] = 1.0

    labels = extract_episode_affordance_labels(state, action, cfg=KeyframeConfig())
    assert (labels["aff_type"] == 1).any() and (labels["aff_type"] == 2).any()

    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        for ep in range(2):
            torch.save({k: torch.from_numpy(v[:20]) for k, v in labels.items()}, cache_dir / f"ep_{ep:06d}.pt")
        win_ds = EpisodeWindowDataset(
            _MockEpBase(n_eps=2, ep_len=20),
            window_size=6,
            wnm_history=4,
            wnm_image_key="observation.images.image",
            afford_cache_dir=cache_dir,
        )
        sample = win_ds[19]
        assert sample["observation.images.image"].shape == (3, 64, 64)
        assert sample["wnm_geometry_history"].shape == (6, 4, 3, 64, 64)
        assert sample["aff_type"].shape == (6,)
        assert sample["aff_dir"].shape == (6, 3)


def test_pi05_config_fields() -> None:
    if _HAS_FULL_LEROBOT:
        from lerobot.policies.pi05.configuration_pi05 import PI05Config

        cfg = PI05Config(use_wnm_geometry=True, use_afford_focus=True, use_long_term_uma=True)
        assert cfg.use_long_term_uma is True
    else:
        cfg_src = (SRC_ROOT / "lerobot/policies/pi05/configuration_pi05.py").read_text(encoding="utf-8")
        for f in ("use_wnm_geometry", "use_afford_focus", "use_long_term_uma", "wnm_geometry_history"):
            assert f in cfg_src, f"Missing {f} in configuration_pi05.py"


if __name__ == "__main__":
    test_zero_init_fusion_invariance()
    test_wnm_affordance_focus_and_loss()
    test_streamlined_uma_multi_step_and_gradients()
    test_ablation_modes_wnm_only_and_decoupled()
    test_keyframe_labeler_and_wnm_window_dataset()
    test_pi05_config_fields()
    print("ALL STREAMLINED AFFORDMEM-PI05 TESTS PASSED!")
