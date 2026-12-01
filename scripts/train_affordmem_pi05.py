#!/usr/bin/env python
"""2xA100 DDP Training Script for AffordMem-Pi0.5.

Six thesis ablation presets matching the evaluation matrix (A-F):
  A. baseline:             Vanilla pi0.5 fine-tuning (2D only, no WNM/memory)
  B. wnm_only:             pi0.5 + user's WNM VGGT-Omega 4-frame 4D geometry
  C. single_frame_afford:  + Language-Conditioned Affordance Focus (no UMA)
  D. plain_uma:            + WNM + Plain UMA (no Affordance focusing/selective write)
  E. decoupled_uma:        + Affordance Focus + parameter-matched decoupled memory
  F. full:                 Full AffordMem-Pi0.5 (WNM + Task Affordance Focus + Selective UMA)

Smoke test (runs offline without downloading pretrained weights):
    python scripts/train_affordmem_pi05.py --smoke_test --ablation full

2xA100 DDP training (uses dataset fps + official pi0.5 normalization & tokenizer):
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

AFFORDMEM_EXTRA_KEYS = (
    "wnm_geometry_history",
    "aff_type",
    "aff_dir",
    "aff_rel_xyz",
    "aff_xyz",
    "aff_valid",
    "aff_pos_valid",
    "step_frame_indices",
)


class _SyntheticEpisodeDataset(Dataset):
    """In-memory synthetic episode dataset (includes negative `none` frames + 3D rel offsets) for --smoke_test."""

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
        mod = idx % 3
        aff_type = mod  # exercises 0 (none), 1 (grasp), 2 (place)
        is_pos = aff_type > 0
        return {
            "episode_index": torch.tensor(ep, dtype=torch.long),
            f"{OBS_IMAGES}.image": torch.rand(3, self.image_size, self.image_size),
            f"{OBS_IMAGES}.wrist": torch.rand(3, self.image_size, self.image_size),
            OBS_STATE: torch.randn(8),
            ACTION: torch.randn(self.chunk_size, 7),
            OBS_LANGUAGE_TOKENS: torch.randint(1, 1000, (16,)),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones(16, dtype=torch.bool),
            "task_lang_tokens": torch.randint(1, 1000, (12,)),
            "task_lang_attention_mask": torch.ones(12, dtype=torch.bool),
            "aff_type": torch.tensor(aff_type, dtype=torch.long),
            "aff_dir": torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
            "aff_rel_xyz": torch.tensor([0.05, -0.02, 0.08] if is_pos else [0.0, 0.0, 0.0], dtype=torch.float32),
            "aff_valid": torch.tensor(True, dtype=torch.bool),
            "aff_pos_valid": torch.tensor(is_pos, dtype=torch.bool),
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
    if ablation == "plain_uma":
        cfg.use_afford_focus = False
        cfg.use_long_term_uma = True
        cfg.afford_use_uma = True
        return 6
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


def _find_tokenizer_step(preprocessor):
    for step in getattr(preprocessor, "steps", []):
        if hasattr(step, "input_tokenizer") and hasattr(step, "_tokenize_text"):
            return step
    return None


def preprocess_affordmem_batch(
    batch: dict,
    camera_keys: list[str],
    preprocessor,
    task_tokenizer,
    device: torch.device,
) -> dict:
    """Run official pi0.5 preprocessing while preserving AffordMem tensors and pure task tokens."""
    std_batch = dict(batch)
    saved_extras = {k: std_batch.pop(k) for k in AFFORDMEM_EXTRA_KEYS if k in std_batch}
    raw_tasks = std_batch.get("task")

    for cam_key in camera_keys:
        if cam_key in std_batch and std_batch[cam_key].dtype == torch.uint8:
            std_batch[cam_key] = std_batch[cam_key].to(dtype=torch.float32) / 255.0

    proc = preprocessor(std_batch)

    # Pure task instructions (without discretized robot state) for Affordance & UMA
    if raw_tasks is not None and task_tokenizer is not None:
        task_list = [raw_tasks] if isinstance(raw_tasks, str) else list(raw_tasks)
        cleaned = [f"Task: {str(t).strip().replace('_', ' ').replace(chr(10), ' ')}" for t in task_list]
        tok = task_tokenizer._tokenize_text(cleaned)
        proc["task_lang_tokens"] = tok["input_ids"].to(device)
        proc["task_lang_attention_mask"] = tok["attention_mask"].to(device=device, dtype=torch.bool)

    for k, v in saved_extras.items():
        if k == "wnm_geometry_history":
            # Keep 6D video history on CPU until forward_sequence streams step-by-step onto GPU
            proc[k] = v.float() / 255.0 if v.dtype == torch.uint8 else v
        elif isinstance(v, torch.Tensor):
            proc[k] = v.to(device)
        else:
            proc[k] = v
    return proc


def build_smoke_policy(args: argparse.Namespace, device: torch.device):
    """Build standalone AffordMem modules for offline smoke verification (no draccus needed)."""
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

    _load_submod("lerobot.policies.common.memory_primitives", SRC_ROOT / "lerobot/policies/common/memory_primitives.py")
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
            self.lang_emb = torch.nn.Embedding(1024, 512)
            self.enc = WNMAffordanceFocusEncoder(
                d_mem=cfg.afford_d_mem, d_lang=512, num_heads=4, use_afford_focus=cfg.use_afford_focus, use_pos_head=True
            )
            self.uma = (
                AffordanceUMABank(
                    d_mem=cfg.afford_d_mem,
                    d_lang=512,
                    num_read=16,
                    num_layers=2,
                    num_heads=4,
                    use_uma=cfg.afford_use_uma,
                    use_afford_write=cfg.use_afford_focus,
                )
                if cfg.use_long_term_uma
                else None
            )
            self.stream_emb = torch.nn.Parameter(torch.zeros(2, cfg.afford_d_mem))
            self.fusion = GatedGeoFusion(obs_dim=512, geo_dim=cfg.afford_d_mem, gate_bias_init=4.0)
            self.head = torch.nn.Linear(512, 7)

        def forward(self, batch):
            if not cfg.use_wnm_geometry:
                obs_tok = torch.randn(batch[ACTION].shape[0], 16, 512, device=device)
                act_loss = torch.nn.functional.mse_loss(self.head(obs_tok.mean(dim=1)), batch[ACTION][:, -1].to(device))
                return act_loss, {"loss_action": act_loss.item(), "eta_mean": 0.0, "loss_aff_pos": 0.0}

            wnm_seq = batch["wnm_geometry_history"].to(device)  # [B, S, 4, 3, H, W]
            b, s = wnm_seq.shape[:2]
            lang_seq = self.lang_emb(torch.randint(1, 1000, (b, 8), device=device))
            lang_mask = torch.ones(b, 8, dtype=torch.bool, device=device)
            lang_pool = lang_seq.mean(dim=1)
            step_indices = batch.get("step_frame_indices")

            state = None
            aff_losses = []
            aff_pos_losses = []
            eta_mean = 0.0
            last_eo = None
            z_mem = None
            for t in range(s):
                keep_grad = t >= (s - cfg.memory_bptt_steps)
                step_t = step_indices[:, t].to(device) if step_indices is not None else None
                with torch.set_grad_enabled(keep_grad):
                    g_tok = self.wnm(wnm_seq[:, t])
                    eo = self.enc(g_tok, lang_tokens=lang_seq, lang_mask=lang_mask)
                    last_eo = eo
                    if self.uma is not None:
                        z_mem, state, aux = self.uma.step(
                            state,
                            eo["q_obs"],
                            eo["obs_aff"],
                            eo["aff_score"],
                            lang_pool,
                            step_idx=step_t,
                            detach_state=not keep_grad,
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
                            target_rel_xyz=batch["aff_rel_xyz"][:, t].to(device),
                            target_pos_valid=batch["aff_pos_valid"][:, t].to(device),
                        )
                        aff_losses.append(cfg.loss_weight_affordance * al["loss_affordance"])
                        aff_pos_losses.append(al["loss_aff_pos"])
            if self.uma is not None and last_eo is not None:
                z_mem = torch.cat(
                    [z_mem + self.stream_emb[0].view(1, 1, -1), last_eo["q_obs"] + self.stream_emb[1].view(1, 1, -1)],
                    dim=1,
                )
            obs_tok = torch.randn(b, 16, 512, device=device)
            fused = self.fusion(obs_tok, z_mem)
            pred = self.head(fused.mean(dim=1))
            act_loss = torch.nn.functional.mse_loss(pred, batch[ACTION][:, -1].to(device))
            total = act_loss + (torch.stack(aff_losses).mean() if aff_losses else act_loss * 0.0)
            pos_mean = torch.stack(aff_pos_losses).mean().item() if aff_pos_losses else 0.0
            return total, {"loss_action": act_loss.item(), "eta_mean": eta_mean, "loss_aff_pos": pos_mean}

    return _SmokeAffordMemModule().to(device), window_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AffordMem-Pi0.5 on 2xA100.")
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=["baseline", "wnm_only", "single_frame_afford", "plain_uma", "decoupled_uma", "full"],
    )
    parser.add_argument("--pretrained_path", type=str, default="lerobot/pi05_base")
    parser.add_argument("--repo_id", type=str, default=None, help="LeRobot dataset repo_id (e.g., HuggingFaceVLA/libero).")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--afford_cache_dir", type=str, default=None)
    parser.add_argument("--wnm_checkpoint", type=str, default=None)
    parser.add_argument("--wnm_code_path", type=str, default=None)
    parser.add_argument("--wnm_image_key", type=str, default="observation.images.image")
    parser.add_argument("--allow_mock_wnm", action="store_true", help="Explicitly allow MockWNM for offline debugging.")
    parser.add_argument("--afford_d_mem", type=int, default=512)
    parser.add_argument("--afford_uma_layers", type=int, default=2)
    parser.add_argument("--afford_num_read_tokens", type=int, default=16)
    parser.add_argument("--afford_max_slots", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="outputs/affordmem_pi05")
    parser.add_argument("--batch_size", type=int, default=2)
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
            print(
                f"[smoke {args.ablation} step {step}] total={loss.item():.4f} "
                f"action={info['loss_action']:.4f} pos={info['loss_aff_pos']:.4f} eta={info['eta_mean']:.4f}"
            )
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    if not args.repo_id:
        raise ValueError("--repo_id is required unless --smoke_test is passed")
    if args.ablation != "baseline" and args.wnm_checkpoint is None and not args.allow_mock_wnm:
        raise ValueError(
            "Real VGGT-Omega requires --wnm_checkpoint (and --wnm_code_path); "
            "pass --allow_mock_wnm only for synthetic debugging."
        )

    from lerobot.configs import FeatureType
    from lerobot.datasets.episode_window_dataset import EpisodeWindowDataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors

    ds_meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset_root)
    fps = float(ds_meta.fps)
    features = dataset_to_policy_features(ds_meta.features)

    cfg = PI05Config.from_pretrained(args.pretrained_path)
    cfg.output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    cfg.input_features = {k: ft for k, ft in features.items() if k not in cfg.output_features}
    cfg.freeze_vision_encoder = True
    cfg.gradient_checkpointing = True
    cfg.wnm_geometry_checkpoint = args.wnm_checkpoint
    cfg.wnm_geometry_code_path = args.wnm_code_path
    cfg.wnm_geometry_image_key = args.wnm_image_key
    cfg.use_mock_wnm = args.allow_mock_wnm
    cfg.afford_d_mem = args.afford_d_mem
    cfg.afford_uma_layers = args.afford_uma_layers
    cfg.afford_num_read_tokens = args.afford_num_read_tokens
    cfg.afford_max_slots = args.afford_max_slots
    window_size = apply_ablation_preset(cfg, args.ablation)

    policy = PI05Policy.from_pretrained(args.pretrained_path, config=cfg, strict=False)
    maybe_apply_lora(policy, args.use_lora, args.lora_r, args.lora_alpha)
    policy.to(device)

    try:
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=args.pretrained_path,
            dataset_stats=ds_meta.stats,
            preprocessor_overrides={
                "device_processor": {"device": str(device)},
                "normalizer_processor": {
                    "features": {**policy.config.input_features, **policy.config.output_features},
                    "norm_map": policy.config.normalization_mapping,
                    "stats": ds_meta.stats,
                },
            },
            postprocessor_overrides={
                "unnormalizer_processor": {
                    "features": policy.config.output_features,
                    "norm_map": policy.config.normalization_mapping,
                    "stats": ds_meta.stats,
                },
            },
        )
    except Exception:
        preprocessor, postprocessor = make_pi05_pre_post_processors(
            policy.config,
            dataset_stats=ds_meta.stats,
        )
        for st in getattr(preprocessor, "steps", []):
            if hasattr(st, "device"):
                st.device = str(device)

    task_tokenizer = _find_tokenizer_step(preprocessor)

    train_model: torch.nn.Module = policy
    if world_size > 1:
        train_model = DDP(policy, device_ids=[local_rank], find_unused_parameters=True)

    base_ds = LeRobotDataset(
        args.repo_id,
        root=args.dataset_root,
        delta_timestamps={"action": [i / fps for i in range(policy.config.chunk_size)]},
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
        print(f"[AffordMem-Pi0.5] repo={args.repo_id} fps={fps} ablation={args.ablation} d_mem={cfg.afford_d_mem} uma_layers={cfg.afford_uma_layers}")

    camera_keys = list(ds_meta.camera_keys)
    global_step = 0
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    while global_step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for micro_idx, batch in enumerate(loader):
            proc_batch = preprocess_affordmem_batch(batch, camera_keys, preprocessor, task_tokenizer, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                loss, info = train_model(proc_batch)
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
                        f"(cls={info.get('loss_aff_cls', 0):.3f} dir={info.get('loss_aff_dir', 0):.3f} pos={info.get('loss_aff_pos', 0):.3f}) "
                        f"eta={info.get('eta_mean', 0):.3f} slots={info.get('active_slots', 0):.1f}"
                    )
                if is_main and global_step % args.save_every == 0:
                    ckpt_dir = out_dir / f"step_{global_step:06d}"
                    policy.save_pretrained(ckpt_dir)
                    preprocessor.save_pretrained(ckpt_dir)
                    postprocessor.save_pretrained(ckpt_dir)
                if global_step >= args.steps:
                    break

    if is_main:
        final_dir = out_dir / "final"
        policy.save_pretrained(final_dir)
        preprocessor.save_pretrained(final_dir)
        postprocessor.save_pretrained(final_dir)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
