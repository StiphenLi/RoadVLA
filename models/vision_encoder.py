"""Open-source SigLIP vision tower and compact offline alternative."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from models.revisions import REVISIONS
from utils.config import VisionConfig
from utils.device import enable_activation_checkpointing


@dataclass
class VisionEncoderOutput:
    tokens: torch.Tensor
    mask: torch.Tensor
    pooled: torch.Tensor


class TinyVisionEncoder(nn.Module):
    def __init__(self, output_dim: int = 128) -> None:
        super().__init__()
        widths = [32, 64, 96, output_dim]
        layers: list[nn.Module] = []
        input_channels = 3
        for index, width in enumerate(widths):
            layers.extend(
                [
                    nn.Conv2d(input_channels, width, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(8, width), num_channels=width),
                    nn.GELU(),
                ]
            )
            if index >= 1:
                layers.append(ResidualConvBlock(width))
            input_channels = width
        self.network = nn.Sequential(*layers)
        self.output_dim = output_dim
        self.apply(_initialize_module)

    def forward(self, pixel_values: torch.Tensor) -> VisionEncoderOutput:
        if pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
            raise ValueError(
                f"pixel_values must have shape [B, 3, H, W], got {tuple(pixel_values.shape)}"
            )
        features = self.network(pixel_values)
        tokens = features.flatten(2).transpose(1, 2)
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return VisionEncoderOutput(tokens=tokens, mask=mask, pooled=tokens.mean(dim=1))


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
        )
        self.activation = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(inputs + self.block(inputs))


class SiglipVisionEncoder(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        try:
            from transformers import SiglipVisionModel
        except ImportError as error:
            raise RuntimeError("transformers with SigLIP support is required") from error
        self.model = SiglipVisionModel.from_pretrained(config.name, revision=REVISIONS.get(config.name, 'main'))
        self.output_dim = int(self.model.config.hidden_size)
        if self.output_dim != config.output_dim:
            raise ValueError(
                f"Configured vision.output_dim={config.output_dim}, but {config.name} exposes "
                f"hidden_size={self.output_dim}"
            )
        self._configure_trainability(config)
        if config.gradient_checkpointing and (
            hasattr(self.model, "activation_checkpointing_enable")
            or hasattr(self.model, "gradient_checkpointing_enable")
        ):
            enable_activation_checkpointing(self.model)

    def _configure_trainability(self, config: VisionConfig) -> None:
        for parameter in self.model.parameters():
            parameter.requires_grad = config.trainable
        # Transformers 4 wraps the tower in .vision_model; Transformers 5 exposes it directly.
        tower = getattr(self.model, "vision_model", self.model)
        if config.unfreeze_last_n_layers > 0:
            encoder = getattr(tower, "encoder", None)
            layers = getattr(encoder, "layers", None)
            if layers is None:
                raise RuntimeError("Could not locate SigLIP encoder layers for selective unfreezing")
            for layer in layers[-config.unfreeze_last_n_layers :]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
            for module_name in ("post_layernorm",):
                module = getattr(tower, module_name, None)
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad = True
        # Planning consumes patch tokens; the pooling head is only diagnostic and has no loss.
        # Keeping its parameters trainable would break DDP's default unused-parameter contract.
        head = getattr(tower, "head", None)
        if head is not None:
            head.requires_grad_(False)

    def forward(self, pixel_values: torch.Tensor) -> VisionEncoderOutput:
        outputs = self.model(pixel_values=pixel_values, return_dict=True)
        tokens = outputs.last_hidden_state
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        pooled = outputs.pooler_output if outputs.pooler_output is not None else tokens.mean(dim=1)
        return VisionEncoderOutput(tokens=tokens, mask=mask, pooled=pooled)


def _initialize_module(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_vision_encoder(config: VisionConfig) -> nn.Module:
    if config.backend == "tiny":
        return TinyVisionEncoder(output_dim=config.output_dim)
    if config.backend == "siglip":
        return SiglipVisionEncoder(config)
    raise ValueError(f"Unsupported vision backend: {config.backend}")
