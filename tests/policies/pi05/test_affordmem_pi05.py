#!/usr/bin/env python
"""End-to-end unit tests for Upgraded AffordMem-Pi0.5.

Covers:
  - Zero-init invariance & non-zero gradient on ZeroInitPrefixProjector.scale
  - Task-conditioned 3D Affordance Focus (language Cross-Attn, `none` negative loss, 3D rel pos head)
  - Affordance-guided selective UMA (confidence gate protection across 10+ steps, cosine novelty,
    MemoryVLA/GeoMem-VLA TimeStampEncoder & ToMe slot consolidation, parameter-matched decoupled ablation)
  - Keyframe labeler (`none` negatives + `aff_rel_xyz`) & EpisodeWindowDataset (`step_frame_indices`)
"""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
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


def test_zero_init_fusion_invariance_and_prefix_grad() -> None:
    torch.manual_seed(0)
    obs = torch.randn(2, 64, 512)
    z_mem = torch.randn(2, 48, 256)

    fusion = GatedGeoFusion(obs_dim=512, geo_dim=256, num_heads=8, gate_bias_init=4.0)
    out = fusion(obs, z_mem)
    assert out.shape == obs.shape
    diff = (out - obs).abs().max().item()
    assert diff < 1e-5, f"Expected exact residual zero-init, got max diff={diff}"

    proj = ZeroInitPrefixProjector(geo_dim=256, llm_dim=512)
    pref_out = proj(z_mem)
    assert pref_out.abs().max().item() < 1e-6, "ZeroInitPrefixProjector must output zero at step 0"
    (pref_out * torch.randn_like(pref_out)).sum().backward()
    assert proj.scale.grad is not None and proj.scale.grad.abs().item() > 0.0, (
        "ZeroInitPrefixProjector.scale must receive non-zero gradient on step 0"
    )


def test_task_conditioned_affordance_focus_and_loss() -> None:
    torch.manual_seed(1)
    wnm = MockWNMGeometryConditioner(output_dim=256, history_len=4, target_grid=(2, 4, 4), resolution=128)
    enc = WNMAffordanceFocusEncoder(d_mem=256, d_lang=128, num_heads=4, use_afford_focus=True, use_pos_head=True)
    opt = torch.optim.SGD(enc.parameters(), lr=0.1)

    hist = torch.rand(3, 4, 3, 128, 128)
    g_tok = wnm(hist)
    lang_a = torch.randn(3, 6, 128)
    lang_mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, False, False],
            [True, True, False, False, False, False],
        ]
    )

    out = enc(g_tok, lang_tokens=lang_a, lang_mask=lang_mask)
    assert out["q_obs"].shape == (3, 32, 256)
    assert out["obs_aff"].shape == (3, 32, 9)
    assert out["aff_rel_xyz"].shape == (3, 32, 3)

    losses = compute_affordance_loss(
        out,
        target_type=torch.tensor([0, 1, 2], dtype=torch.long),  # exercises none + grasp + place
        target_dir=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        target_valid=torch.tensor([True, True, True]),
        target_rel_xyz=torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.1], [-0.1, 0.04, 0.02]]),
        target_pos_valid=torch.tensor([False, True, True]),
    )
    assert losses["loss_aff_cls"].item() > 0.0
    assert losses["loss_aff_dir"].item() > 0.0
    assert losses["loss_aff_pos"].item() > 0.0

    opt.zero_grad()
    losses["loss_affordance"].backward()
    assert enc.saliency_head[-1].weight.grad.abs().sum().item() > 0.0
    assert enc.dir_head[-1].weight.grad.abs().sum().item() > 0.0
    assert enc.pos_head[-1].weight.grad.abs().sum().item() > 0.0
    assert enc.lang_cross_attn.out_proj.weight.grad.abs().sum().item() > 0.0
    opt.step()

    # After 1 update step, different task language on identical geometry produces distinct outputs
    with torch.no_grad():
        lang_b = -lang_a * 2.0 + 1.5
        out_a = enc(g_tok, lang_tokens=lang_a, lang_mask=lang_mask)
        out_b = enc(g_tok, lang_tokens=lang_b, lang_mask=lang_mask)
        diff = (out_a["q_obs"] - out_b["q_obs"]).abs().max().item()
        assert diff > 1e-4, f"Expected language-conditioned change in q_obs, got max diff={diff}"


def test_selective_uma_protection_tome_and_gradients() -> None:
    torch.manual_seed(2)
    wnm = MockWNMGeometryConditioner(output_dim=256, history_len=4, target_grid=(2, 4, 4), resolution=128)
    enc = WNMAffordanceFocusEncoder(d_mem=256, d_lang=256, num_heads=4, use_afford_focus=True, use_pos_head=True)
    uma = AffordanceUMABank(d_mem=256, d_lang=256, num_read=16, num_layers=2, num_heads=4, max_slots=64, use_uma=True)

    b = 2
    lang_seq = torch.randn(b, 5, 256)
    lang_pool = lang_seq.mean(dim=1)
    frame_steps = [0.0, 4.0, 9.0, 14.0, 20.0, 25.0]
    state = None
    temp_losses = []
    aff_losses = []

    for step, f_idx in enumerate(frame_steps):
        keep_grad = step >= 4
        hist = torch.rand(b, 4, 3, 128, 128)
        with torch.set_grad_enabled(keep_grad):
            g_tok = wnm(hist)
            eo = enc(g_tok, lang_tokens=lang_seq)
            prev_feats = state.feats if state is not None else None
            z_mem, state, aux = uma.step(
                state,
                eo["q_obs"],
                eo["obs_aff"],
                eo["aff_score"],
                lang_pool,
                step_idx=torch.full((b,), f_idx),
                detach_state=not keep_grad,
            )
            if keep_grad:
                al = compute_affordance_loss(
                    eo,
                    target_type=torch.tensor([1, 0], dtype=torch.long),
                    target_dir=torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
                    target_valid=torch.tensor([True, True]),
                    target_rel_xyz=torch.tensor([[0.1, 0.0, 0.05], [0.0, 0.0, 0.0]]),
                    target_pos_valid=torch.tensor([True, False]),
                )
                aff_losses.append(al["loss_affordance"])
                temp_losses.append(compute_temporal_consistency_loss(aux["eta"], prev_feats, state))

    assert z_mem.shape == (b, 16, 256)
    assert state is not None and state.cur_step == 25.0
    assert (aux["active_slots"] <= 64).all()

    action_proxy = z_mem.pow(2).mean()
    total = action_proxy + 0.5 * sum(aff_losses) + 0.1 * sum(temp_losses)
    total.backward()

    assert uma.eta_mlp[0].weight.grad.abs().sum().item() > 0.0
    assert uma.time_pe.mlp[0].weight.grad.abs().sum().item() > 0.0
    assert enc.saliency_head[-1].weight.grad.abs().sum().item() > 0.0

    # Verify confidence protection: orthogonal/unmatched old slots remain >95% preserved over 10 unrelated steps
    with torch.no_grad():
        uma.eval()
        small_uma = AffordanceUMABank(d_mem=64, d_lang=64, num_read=4, num_layers=1, num_heads=4, max_slots=64)
        q_init = F.normalize(torch.randn(1, 32, 64), dim=-1)
        q_init[:, 0] = 0.0
        q_init[:, 0, 0] = 1.0  # unit axis-0 memory feature
        obs_aff = torch.zeros(1, 32, 9)
        obs_aff[:, :, 1] = 0.9
        aff_s = torch.full((1, 32), 0.9)
        l_p = torch.zeros(1, 64)
        _, protected_state, _ = small_uma.step(None, q_init, obs_aff, aff_s, l_p, step_idx=torch.tensor([0.0]))
        slot0_orig = protected_state.feats[:, 0].clone()

        for s in range(1, 11):
            q_other = torch.randn(1, 32, 64)
            q_other[:, :, 0] = -1.0  # non-positive cosine alignment with slot 0 -> cos_conf_k == 0
            q_other = F.normalize(q_other, dim=-1)
            _, protected_state, _ = small_uma.step(
                protected_state, q_other, obs_aff, aff_s, l_p, step_idx=torch.tensor([float(s * 5)])
            )

        sim = F.cosine_similarity(slot0_orig, protected_state.feats[:, 0], dim=-1).item()
        assert sim > 0.95, f"Unmatched historical slot decayed unexpectedly: cos_sim={sim:.4f}"

        # Verify ToMe slot consolidation when bank saturates at max_slots=36
        tome_uma = AffordanceUMABank(d_mem=64, d_lang=64, num_read=4, num_layers=1, num_heads=4, max_slots=36)
        _, tome_state, _ = tome_uma.step(None, q_init, obs_aff, aff_s, l_p, step_idx=torch.tensor([0.0]))
        for s in range(1, 6):
            q_novel = F.normalize(torch.randn(1, 32, 64), dim=-1)
            _, tome_state, _ = tome_uma.step(
                tome_state, q_novel, obs_aff, aff_s, l_p, step_idx=torch.tensor([float(s * 3)])
            )
        assert tome_state.valid.sum().item() == 36, f"Expected full compacted bank of 36 slots, got {tome_state.valid.sum().item()}"


def test_ablation_modes_and_param_matched_decoupled() -> None:
    torch.manual_seed(3)
    uma_full = AffordanceUMABank(d_mem=128, d_lang=256, num_read=8, num_layers=2, num_heads=4, use_uma=True)
    uma_decoupled = AffordanceUMABank(d_mem=128, d_lang=256, num_read=8, num_layers=2, num_heads=4, use_uma=False)
    uma_plain = AffordanceUMABank(
        d_mem=128, d_lang=256, num_read=8, num_layers=2, num_heads=4, use_uma=True, use_afford_write=False
    )

    p_full = sum(p.numel() for p in uma_full.parameters())
    p_dec = sum(p.numel() for p in uma_decoupled.parameters())
    assert p_full == p_dec, f"Expected exact parameter parity between full ({p_full}) and decoupled ({p_dec})"

    q_obs = torch.randn(1, 32, 128)
    obs_aff = torch.zeros(1, 32, 9)
    aff_s = torch.ones(1, 32)
    z_dec, state_dec, _ = uma_decoupled.step(None, q_obs, obs_aff, aff_s, torch.randn(1, 256))
    z_plain, _, aux_plain = uma_plain.step(None, q_obs, obs_aff, aff_s, torch.randn(1, 256))
    assert z_dec.shape == (1, 8, 128)
    assert z_plain.shape == (1, 8, 128)
    assert torch.allclose(aux_plain["a_tilde"], aux_plain["a_match"])
    assert state_dec.valid.sum().item() >= 32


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
    T = 80
    state = np.zeros((T, 8), dtype=np.float32)
    state[:, 0] = np.linspace(0.0, 0.8, T)
    state[:, 2] = 0.3
    action = np.zeros((T, 7), dtype=np.float32)
    action[50:65, -1] = 1.0  # t < 10 and t >= 65 fall outside max_lookahead=40 -> `none` negatives

    labels = extract_episode_affordance_labels(state, action, cfg=KeyframeConfig(), max_lookahead=40)
    assert (labels["aff_type"] == 0).any(), "Expected genuine `none` negative frames"
    assert (labels["aff_type"] == 1).any() and (labels["aff_type"] == 2).any()
    assert labels["aff_valid"].all(), "All frames including `none` must have aff_valid=True"
    assert np.array_equal(labels["aff_pos_valid"], labels["aff_type"] > 0)
    assert np.abs(labels["aff_rel_xyz"][labels["aff_pos_valid"]]).sum() > 0.0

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
        assert sample["step_frame_indices"].shape == (6,)
        assert sample["step_frame_indices"][-1].item() == 19.0
        assert sample["aff_type"].shape == (6,)
        assert sample["aff_rel_xyz"].shape == (6, 3)
        assert sample["aff_pos_valid"].shape == (6,)


def test_pi05_config_fields() -> None:
    if _HAS_FULL_LEROBOT:
        from lerobot.policies.pi05.configuration_pi05 import PI05Config

        cfg = PI05Config(use_wnm_geometry=True, use_afford_focus=True, use_long_term_uma=True)
        assert cfg.use_long_term_uma is True
        assert cfg.afford_d_mem == 512
        assert cfg.afford_uma_layers == 2
        assert cfg.afford_concat_current_geom is True
    else:
        cfg_src = (SRC_ROOT / "lerobot/policies/pi05/configuration_pi05.py").read_text(encoding="utf-8")
        for f in (
            "use_wnm_geometry",
            "use_afford_focus",
            "use_long_term_uma",
            "afford_novel_cos_threshold",
            "afford_use_pos_head",
            "afford_concat_current_geom",
        ):
            assert f in cfg_src, f"Missing {f} in configuration_pi05.py"


if __name__ == "__main__":
    test_zero_init_fusion_invariance_and_prefix_grad()
    test_task_conditioned_affordance_focus_and_loss()
    test_selective_uma_protection_tome_and_gradients()
    test_ablation_modes_and_param_matched_decoupled()
    test_keyframe_labeler_and_wnm_window_dataset()
    test_pi05_config_fields()
    print("ALL STREAMLINED AFFORDMEM-PI05 TESTS PASSED!")
