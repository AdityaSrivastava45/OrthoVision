"""Official Meta DINOv2-S/14 encoder for three-channel MRI inputs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

log = logging.getLogger("orthovision.models.dinov2_encoder")


@dataclass
class DINOv2Config:
    variant: str = "dinov2_vits14"
    pretrained_path: str | None = None
    freeze_backbone: bool = True
    unfreeze_last_n_blocks: int = 0
    img_size: int = 224
    patch_size: int = 14
    in_chans: int = 3
    embed_dim: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    drop_path_rate: float = 0.0


def create_dinov2_encoder(config: DINOv2Config, *, load_pretrained: bool = True) -> nn.Module:
    """Load official pretrained Meta DINOv2-S/14; random initialization is forbidden."""
    if config.variant != "dinov2_vits14":
        raise ValueError(f"Unsupported DINOv2 variant: {config.variant}")
    if (config.img_size, config.patch_size, config.in_chans, config.embed_dim) != (224, 14, 3, 384):
        raise ValueError("dinov2_vits14 requires img_size=224, patch_size=14, in_chans=3, embed_dim=384")

    if load_pretrained and config.pretrained_path:
        checkpoint_path = Path(config.pretrained_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Pretrained DINOv2 weights not found: {checkpoint_path}")
        model = torch.hub.load("facebookresearch/dinov2", config.variant, source="github", pretrained=False)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            for wrapper in ("teacher", "model"):
                if wrapper in state and isinstance(state[wrapper], dict):
                    state = state[wrapper]
                    break
        if not isinstance(state, dict):
            raise ValueError(f"Unsupported DINOv2 checkpoint format: {checkpoint_path}")
        state = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
    else:
        model = torch.hub.load("facebookresearch/dinov2", config.variant, source="github", pretrained=load_pretrained)
    model.embed_dim = 384
    return model


class DINOv2Encoder(nn.Module):
    """Input [B,3,H,W], output official DINOv2 class-token features [B,384]."""

    def __init__(self, config: DINOv2Config, *, load_pretrained: bool = True):
        super().__init__()
        self.config = config
        self.backbone = create_dinov2_encoder(config, load_pretrained=load_pretrained)
        self.embed_dim = config.embed_dim
        self._apply_freezing()

    def _apply_freezing(self) -> None:
        if self.config.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            if self.config.unfreeze_last_n_blocks:
                blocks = getattr(self.backbone, "blocks", None)
                if blocks is None:
                    raise RuntimeError("Official DINOv2 backbone exposes no transformer blocks")
                for block in list(blocks)[-self.config.unfreeze_last_n_blocks:]:
                    for parameter in block.parameters():
                        parameter.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def train(self, mode: bool = True) -> "DINOv2Encoder":
        super().train(mode)
        if self.config.freeze_backbone:
            self.backbone.eval()
        return self
