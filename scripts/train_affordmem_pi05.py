#!/usr/bin/env python
"""2xA100 DDP Training Script for Streamlined AffordMem-Pi0.5.

Five clean ablation presets:
  - baseline:             Vanilla pi0.5 fine-tuning (2D only, no memory)
  - wnm_only:             pi0.5 + user's WNM VGGT-Omega 4-frame 4D geometry
  - single_frame_afford:  + Affordance Focus Head (no long-term UMA)
  - decoupled_uma:        + Affordance Focus + decoupled read/write memory
  - full:                 Full AffordMem-Pi0.5 (WNM VGGT-Omega + Affordance Focus + Single-Gate UMA)

Smoke test (runs offline without downloading pretrained weights):
    python scripts/train_affordmem_pi05.py --smoke_test

2xA100 DDP training:
    torchrun --nproc_per_node=2 scripts/train_affordmem_pi05.py \
        --ablation full \
        --repo_id HuggingFaceVLA/libero \
        --afford_cache_dir data/afford_cache/libero \
        --wnm_checkpoint /path/to/vggt_omega.pt \
        --wnm_code_path /path/to/wnm_3d_repo \
        --use_lora \
        --output_dir outputs/affordmem_pi05_full
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from lerobot.utils.constants import (
        ACTION,
        OBS_IMAGES,
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
        OBS_STATE,
    )
except ImportError:
    ACTION = "action"
    OBS_IMAGES = "observation.images"
    OBS_LANGUAGE_ATTENTION_MASK = "observation.language.attention_mask"
    OBS_LANGUAGE_TOKENS = "observation.language.tokens"
    OBS_STATE = "observation.state"


class _SyntheticEpisodeDataset(Dataset):
    """In-memory synthetic episode dataset for fast --smoke_test verification."""

    def __init__(self, num_episodes: int = 4, ep_len: int = 12, chunk_size: int = 10, image_size: int = 224):
        self.num_episodes = num_episodes
        self.ep_len = ep_len
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.episode_indices = [ep for ep in range(num_episodes) for _ in range(ep_len)]

    def __len__(self) -> int:
        return self.num_episodes * self.ep_len

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep = idx // self.ep_len
        return {
            "episode_index": torch.tensor(ep, dtype=torch.long),
            f"{OBS_IMAGES}.image": torch.rand(3, self.image_size, self.image_size),
            f"{OBS_IMAGES}.wrist": torch.rand(3, self.image_size, self.image_size),
            OBS_STATE: torch.randn(8),
            ACTION: torch.randn(self.chunk_size, 7),
            OBS_LANGUAGE_TOKENS: torch.randint(1, 1000, (16,)),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones(16, dtype=torch.bool),
            "aff_type": torch.tensor(1 if (idx % 2 == 0) else 2, dtype=torch.long),
            "aff_dir": torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
            "aff_valid": torch.tensor(True, dtype=torch.bool),
        }


def apply_ablation_preset(cfg, ablation: str) -> int:
    """Configure PI05Config according to thesis ablation preset; returns window size S."""
    if ablation == "baseline":
        cfg.use_wnm_geometry = False
        cfg.use_afford_focus = False
        cfg.use_long_term_uma = False
        return 1
    cfg.use_wnm_geometry = True
    if ablation == "wnm_only":
        cfg.use_afford_focus = False
        cfg.use_long_term_uma = False
        return 1
    if ablation == "single_frame_afford":
        cfg.use_afford_focus = True
        cfg.use_long_term_uma = False
        return 1
    if ablation == "decoupled_uma":
        cfg.use_afford_focus = True
        cfg.use_long_term_uma = True
        cfg.afford_use_uma = False
        return 6
    if ablation == "full":
        cfg.use_afford_focus = True
        cfg.use_long_term_uma = True
        cfg.afford_use_uma = True
        return 6
    raise ValueError(f"Unknown ablation preset: {ablation}")


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        return rank, local_rank, world_size, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def maybe_apply_lora(policy, use_lora: bool, lora_r: int, lora_alpha: int) -> None:
    if not use_lora:
        return
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError("peft is required when --use_lora is set: pip install peft") from exc

    lm = policy.model.paligemma_with_expert.paligemma.model.language_model
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    policy.model.paligemma_with_expert.paligemma.model.language_model = get_peft_model(lm, lora_cfg)


def build_smoke_policy(args: argparse.Namespace, device: torch.device):
    """Build standalone streamlined AffordMem modules for offline smoke verification."""
    import importlib.util
    import types
    from dataclasses import dataclass

    def _load_submod(fullname: str, filepath: Path):
        if fullname in sys.modules:
            return sys.modules[fullname]
        spec = importlib.util.spec_from_file_location(fullname, filepath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[fullname] = mod
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    for pkg_name, pkg_dir in [
        ("lerobot", SRC_ROOT / "lerobot"),
        ("lerobot.datasets", SRC_ROOT / "lerobot/datasets"),
        ("lerobot.policies", SRC_ROOT / "lerobot/policies"),
        ("lerobot.policies.common", SRC_ROOT / "lerobot/policies/common"),
        ("lerobot.policies.pi05", SRC_ROOT / "lerobot/policies/pi05"),
    ]:
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(pkg_dir)]
            sys.modules[pkg_name] = pkg

    wnm_mod = _load_submod("lerobot.policies.common.wnm_geometry_conditioner", SRC_ROOT / "lerobot/policies/common/wnm_geometry_conditioner.py")
    fusion_mod = _load_submod("lerobot.policies.common.gated_geo_fusion", SRC_ROOT / "lerobot/policies/common/gated_geo_fusion.py")
    enc_mod = _load_submod("lerobot.policies.pi05.affordance_encoder", SRC_ROOT / "lerobot/policies/pi05/affordance_encoder.py")
    uma_mod = _load_submod("lerobot.policies.pi05.affordance_uma", SRC_ROOT / "lerobot/policies/pi05/affordance_uma.py")

    @dataclass
    class _SmokeCfg:
        use_wnm_geometry: bool = True
        use_afford_focus: bool = True
        use_long_term_uma: bool = True
        afford_use_uma: bool = True
        afford_d_mem: int = 256
        memory_bptt_steps: int = 2
        loss_weight_affordance: float = 0.5

    cfg = _SmokeCfg()
    window_size = apply_ablation_preset(cfg, args.ablation)
    MockWNMGeometryConditioner = wnm_mod.MockWNMGeometryConditioner
    WNMAffordanceFocusEncoder = enc_mod.WNMAffordanceFocusEncoder
    compute_affordance_loss = enc_mod.compute_affordance_loss
    AffordanceUMABank = uma_mod.AffordanceUMABank
    GatedGeoFusion = fusion_mod.GatedGeoFusion

    class _SmokeAffordMemModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wnm = MockWNMGeometryConditioner(output_dim=cfg.afford_d_mem, history_len=4, target_grid=(2, 4, 4), resolution=224)
            self.enc = WNMAffordanceFocusEncoder(d_mem=cfg.afford_d_mem, use_afford_focus=cfg.use_afford_focus)
            self.uma = AffordanceUMABank(d_mem=cfg.afford_d_mem, d_lang=512, num_read=16, num_layers=2, use_uma=cfg.afford_use_uma) if cfg.use_long_term_uma else None
            self.fusion = GatedGeoFusion(obs_dim=512, geo_dim=cfg.afford_d_mem, gate_bias_init=4.0)
            self.head = torch.nn.Linear(512, 7)

        def forward(self, batch):
            wnm_seq = batch["wnm_geometry_history"].to(device)  # [B, S, 4, 3, H, W]
            b, s = wnm_seq.shape[:2]
            lang_pool = torch.randn(b, 512, device=device)
            state = None
            aff_losses = []
            eta_mean = 0.0
            for t in range(s):
                keep_grad = t >= (s - cfg.memory_bptt_steps)
                with torch.set_grad_enabled(keep_grad):
                    g_tok = self.wnm(wnm_seq[:, t])
                    eo = self.enc(g_tok)
                    if self.uma is not None:
                        z_mem, state, aux = self.uma.step(
                            state, eo["q_obs"], eo["obs_aff"], eo["aff_score"], lang_pool, detach_state=not keep_grad
                        )
                        eta_mean = aux["eta"].mean().item()
                    else:
                        z_mem = eo["q_obs"]
                    if keep_grad and cfg.use_afford_focus:
                        al = compute_affordance_loss(
                            eo,
                            batch["aff_type"][:, t].to(device),
                            batch["aff_dir"][:, t].to(device),
                            batch["aff_valid"][:, t].to(device),
                        )
                        aff_losses.append(cfg.loss_weight_affordance * al["loss_affordance"])
            obs_tok = torch.randn(b, 16, 512, device=device)
            fused = self.fusion(obs_tok, z_mem)
            pred = self.head(fused.mean(dim=1))
            act_loss = torch.nn.functional.mse_loss(pred, batch[ACTION][:, -1].to(device))
            total = act_loss + (torch.stack(aff_losses).mean() if aff_losses else act_loss * 0.0)
            return total, {"loss_action": act_loss.item(), "eta_mean": eta_mean}

    return _SmokeAffordMemModule().to(device), window_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Streamlined AffordMem-Pi0.5 on 2xA100.")
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=["baseline", "wnm_only", "single_frame_afford", "decoupled_uma", "full"],
    )
    parser.add_argument("--pretrained_path", type=str, default="lerobot/pi05_base")
    parser.add_argument("--repo_id", type=str, default=None, help="LeRobot dataset repo_id (e.g., HuggingFaceVLA/libero).")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--afford_cache_dir", type=str, default=None)
    parser.add_argument("--wnm_checkpoint", type=str, default=None)
    parser.add_argument("--wnm_code_path", type=str, default=None)
    parser.add_argument("--wnm_image_key", type=str, default="observation.images.image")
    parser.add_argument("--output_dir", type=str, default="outputs/affordmem_pi05")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument("--smoke_test", action="store_true", help="Run fast synthetic training verification.")
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    if args.smoke_test:
        import importlib.util

        ep_spec = importlib.util.spec_from_file_location(
            "lerobot.datasets.episode_window_dataset",
            SRC_ROOT / "lerobot/datasets/episode_window_dataset.py",
        )
        ep_mod = importlib.util.module_from_spec(ep_spec)
        assert ep_spec.loader is not None
        ep_spec.loader.exec_module(ep_mod)
        EpisodeWindowDatasetCls = ep_mod.EpisodeWindowDataset

        model, window_size = build_smoke_policy(args, device)
        ds = EpisodeWindowDatasetCls(
            _SyntheticEpisodeDataset(),
            window_size=window_size,
            wnm_history=4,
            wnm_image_key=f"{OBS_IMAGES}.image",
        )
        loader = DataLoader(ds, batch_size=2, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for step, batch in enumerate(loader):
            if step >= 3:
                break
            opt.zero_grad(set_to_none=True)
            loss, info = model(batch)
            loss.backward()
            opt.step()
            print(f"[smoke step {step}] total={loss.item():.4f} action={info['loss_action']:.4f} eta={info['eta_mean']:.4f}")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    if not args.repo_id:
        raise ValueError("--repo_id is required unless --smoke_test is passed")

    from lerobot.datasets.episode_window_dataset import EpisodeWindowDataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    policy = PI05Policy.from_pretrained(args.pretrained_path, strict=False)
    policy.config.freeze_vision_encoder = True
    policy.config.gradient_checkpointing = True
    policy.config.wnm_geometry_checkpoint = args.wnm_checkpoint
    policy.config.wnm_geometry_code_path = args.wnm_code_path
    policy.config.wnm_geometry_image_key = args.wnm_image_key
    policy.config.use_mock_wnm = args.wnm_checkpoint is None
    window_size = apply_ablation_preset(policy.config, args.ablation)

    base_state = policy.state_dict()
    policy = PI05Policy(policy.config)
    policy.load_state_dict(base_state, strict=False)
    maybe_apply_lora(policy, args.use_lora, args.lora_r, args.lora_alpha)
    policy.to(device)

    train_model: torch.nn.Module = policy
    if world_size > 1:
        train_model = DDP(policy, device_ids=[local_rank], find_unused_parameters=True)

    base_ds = LeRobotDataset(
        args.repo_id,
        root=args.dataset_root,
        delta_timestamps={"action": [i / 20.0 for i in range(policy.config.chunk_size)]},
    )
    ds = EpisodeWindowDataset(
        base_ds,
        window_size=window_size,
        wnm_history=policy.config.wnm_geometry_history,
        wnm_image_key=args.wnm_image_key,
        afford_cache_dir=args.afford_cache_dir,
    )
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=(sampler is None), num_workers=4, pin_memory=True)

    trainable = [p for p in train_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        warmup = min(1000, max(1, args.steps // 10))
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, (step - warmup) / max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    while global_step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for micro_idx, batch in enumerate(loader):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                loss, info = train_model(batch)
                scaled_loss = loss / args.grad_accum
            scaled_loss.backward()

            if (micro_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_main and global_step % args.log_every == 0:
                    print(
                        f"[step {global_step}/{args.steps}] loss={info.get('loss', loss.item()):.4f} "
                        f"act={info.get('loss_action', 0):.4f} aff={info.get('loss_affordance', 0):.4f} "
                        f"eta={info.get('eta_mean', 0):.3f} slots={info.get('active_slots', 0):.1f}"
                    )
                if is_main and global_step % args.save_every == 0:
                    ckpt_dir = out_dir / f"step_{global_step:06d}"
                    policy.save_pretrained(ckpt_dir)
                if global_step >= args.steps:
                    break

    if is_main:
        policy.save_pretrained(out_dir / "final")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
