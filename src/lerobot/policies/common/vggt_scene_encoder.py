from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class _FloatDenseHead(nn.Module):
    def __init__(self, dense_head: nn.Module):
        super().__init__()
        self.dense_head = dense_head

    def forward(self, aggregated_tokens_list, images: Tensor, patch_token_start: int):
        tokens = [None if token is None else token.float() for token in aggregated_tokens_list]
        return self.dense_head(tokens, images=images.float(), patch_token_start=patch_token_start)


def prepare_vggt_images(images: list[Tensor], resolution: int) -> Tensor:
    """Convert V camera images from [-1, 1] (or [0, 1]) to [B, V, 3, R, R] in [0, 1]."""
    if len(images) == 0:
        raise ValueError("prepare_vggt_images expects at least one camera image")
    if any(image.ndim != 4 or image.shape[1] != 3 for image in images):
        raise ValueError("Each VGGT camera image must have shape [B, 3, H, W]")
    bsize = images[0].shape[0]
    if any(image.shape[0] != bsize for image in images):
        raise ValueError("All VGGT camera images must have the same batch size")

    resized = [
        F.interpolate(image.float(), size=(resolution, resolution), mode="bicubic", align_corners=False)
        for image in images
    ]
    stacked = torch.stack(resized, dim=1)
    # PI05 images are in [-1, 1]; convert to [0, 1] if negative values exist.
    if stacked.min().item() < 0.0:
        stacked = stacked.add(1.0).div(2.0)
    return stacked.clamp(0.0, 1.0)


class FrozenVGGTSceneEncoder(nn.Module):
    """Frozen VGGT-Omega wrapper supporting multi-view register, spatial patch tokens, and dense depth."""

    output_dim = 2048

    def __init__(
        self,
        checkpoint_path: str,
        code_path: str,
        image_resolution: int = 512,
        patch_size: int = 16,
        num_register_tokens: int = 16,
        device: str = "cuda",
        enable_depth: bool = True,
    ):
        super().__init__()
        checkpoint = Path(checkpoint_path).expanduser()
        source = Path(code_path).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"VGGT checkpoint not found: {checkpoint}")
        if not (source / "vggt_omega").is_dir():
            raise FileNotFoundError(f"VGGT source package not found under: {source}")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))

        from vggt_omega.models import VGGTOmega
        from vggt_omega.models.heads import DenseHead

        model = VGGTOmega(enable_camera=False, enable_depth=False, enable_alignment=False)
        if enable_depth:
            rng_state = torch.random.get_rng_state()
            model.dense_head = DenseHead(dim_in=2 * 1024, patch_size=patch_size)
            torch.random.set_rng_state(rng_state)

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model" in state:
            state = state["model"]

        keys = set(model.state_dict())
        missing, unexpected = model.load_state_dict({k: v for k, v in state.items() if k in keys}, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"VGGT checkpoint mismatch: missing={missing}, unexpected={unexpected}")

        if enable_depth:
            model.dense_head = _FloatDenseHead(model.dense_head)

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        if device == "cpu":
            dtype = torch.float32
        model.to(device=device, dtype=dtype).eval()
        if enable_depth:
            model.dense_head.dense_head.float()
        for param in model.parameters():
            param.requires_grad = False

        self.__dict__["_model"] = model
        self.image_resolution = image_resolution
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.depth_enabled = enable_depth

    def train(self, mode: bool = True):
        super().train(mode)
        self._model.eval()
        return self

    @torch.no_grad()
    def forward(
        self,
        images: list[Tensor],
        include_depth: bool = False,
        include_patch_tokens: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        x = prepare_vggt_images(images, self.image_resolution)
        device = next(self._model.parameters()).device
        x_dev = x.to(device)

        if include_depth and not self.depth_enabled:
            raise RuntimeError("VGGT depth output was not enabled at construction")

        captured_patches: list[Tensor] = []
        hook_handle = None
        if include_patch_tokens and hasattr(self._model, "aggregator"):
            def _capture_agg(_mod, _inp, out):
                if isinstance(out, tuple) and len(out) == 2:
                    agg_list, patch_start = out
                else:
                    agg_list = out
                    patch_start = getattr(self._model.aggregator, "patch_token_start", 1 + self.num_register_tokens)
                last = agg_list[-1]
                captured_patches.append(last[:, :, patch_start:, :].detach())

            hook_handle = self._model.aggregator.register_forward_hook(_capture_agg)

        try:
            if include_depth:
                predictions = self._model(x_dev)
            else:
                dense_head = self._model.dense_head
                self._model.dense_head = None
                try:
                    predictions = self._model(x_dev)
                finally:
                    self._model.dense_head = dense_head
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        registers = predictions["camera_and_register_tokens"][:, :, 1 : 1 + self.num_register_tokens]
        b, v, r, d = registers.shape
        if r != self.num_register_tokens or d != self.output_dim:
            raise RuntimeError(f"Unexpected VGGT register shape: {tuple(registers.shape)}")
        registers_flat = registers.reshape(b, v * r, d).detach()

        if not include_depth and not include_patch_tokens:
            return registers_flat

        out: dict[str, Tensor] = {"registers": registers_flat}
        if include_patch_tokens:
            if captured_patches:
                out["patch_tokens"] = captured_patches[0]
            elif "patch_tokens" in predictions:
                out["patch_tokens"] = predictions["patch_tokens"].detach()
            else:
                raise RuntimeError("Failed to extract spatial patch_tokens from VGGT-Omega")
        if include_depth:
            out["depth"] = predictions["depth"].detach()
            out["depth_conf"] = predictions["depth_conf"].detach()
        return out


class MockVGGTSceneEncoder(nn.Module):
    """Lightweight deterministic VGGT-Omega surrogate for unit tests and CPU/GPU smoke runs."""

    output_dim = 2048

    def __init__(
        self,
        image_resolution: int = 224,
        patch_size: int = 16,
        num_register_tokens: int = 16,
        enable_depth: bool = True,
    ):
        super().__init__()
        self.image_resolution = image_resolution
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.depth_enabled = enable_depth
        grid = image_resolution // patch_size
        self.grid_hw = (grid, grid)
        self.patch_embed = nn.Conv2d(3, self.output_dim, kernel_size=patch_size, stride=patch_size)
        self.depth_head = nn.Conv2d(3, 1, kernel_size=1)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(
        self,
        images: list[Tensor],
        include_depth: bool = False,
        include_patch_tokens: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        x = prepare_vggt_images(images, self.image_resolution)
        b, v, c, h, w = x.shape
        device = self.patch_embed.weight.device
        x_flat = x.reshape(b * v, c, h, w).to(device=device, dtype=self.patch_embed.weight.dtype)

        patch_map = self.patch_embed(x_flat)  # [B*V, 2048, gh, gw]
        gh, gw = patch_map.shape[-2:]
        patch_tokens = patch_map.flatten(2).transpose(1, 2).reshape(b, v, gh * gw, self.output_dim)
        # Pool patches into register-like global tokens
        registers = patch_tokens.mean(dim=2, keepdim=True).expand(b, v, self.num_register_tokens, self.output_dim)
        registers_flat = registers.reshape(b, v * self.num_register_tokens, self.output_dim)

        if not include_depth and not include_patch_tokens:
            return registers_flat

        out: dict[str, Tensor] = {"registers": registers_flat}
        if include_patch_tokens:
            out["patch_tokens"] = patch_tokens
        if include_depth:
            # Positive metric-like synthetic depth in [0.5, 2.5] m
            raw_d = self.depth_head(x_flat).squeeze(1)  # [B*V, H, W]
            depth = (0.5 + 2.0 * torch.sigmoid(raw_d)).reshape(b, v, h, w)
            depth_conf = torch.ones_like(depth)
            out["depth"] = depth
            out["depth_conf"] = depth_conf
        return out
