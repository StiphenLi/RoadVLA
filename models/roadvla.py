"""End-to-end RoadVLA policy: image + navigation command -> ego plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from models.action_head import TrajectoryActionHead
from models.fusion import MultiModalPerceiverFusion
from models.language_encoder import build_language_encoder
from models.vision_encoder import build_vision_encoder
from utils.config import ExperimentConfig


@dataclass
class RoadVLAOutput:
    trajectory: torch.Tensor
    yaw: torch.Tensor
    speed: torch.Tensor
    log_std: torch.Tensor | None
    controls: torch.Tensor | None
    deltas: torch.Tensor
    scene_embedding: torch.Tensor
    scene_tokens: torch.Tensor
    auxiliary: dict[str, torch.Tensor]

    def as_dict(self, detach: bool = False) -> dict[str, Any]:
        values: dict[str, Any] = {
            "trajectory": self.trajectory,
            "yaw": self.yaw,
            "speed": self.speed,
            "log_std": self.log_std,
            "controls": self.controls,
            "deltas": self.deltas,
            "scene_embedding": self.scene_embedding,
        }
        if detach:
            return {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in values.items()
            }
        return values


class RoadVLA(nn.Module):
    """A modular VLA policy for command-conditioned open-loop ego planning.

    The language model is used as an encoder: the final Qwen hidden states are fused with
    SigLIP patch tokens. This avoids autoregressively emitting numeric strings and preserves a
    differentiable continuous action space. The action head predicts incremental ego motion,
    integrates it to positions, and optionally estimates aleatoric uncertainty and controls.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.experiment_config = config
        self.vision_encoder = build_vision_encoder(config.model.vision)
        self.language_encoder = build_language_encoder(config.model.language)
        self.fusion = MultiModalPerceiverFusion(
            vision_dim=config.model.vision.output_dim,
            language_dim=config.model.language.output_dim,
            config=config.model.fusion,
        )
        self.action_head = TrajectoryActionHead(
            config.model.action_head,
            waypoint_interval=config.data.waypoint_interval,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ego_state: torch.Tensor | None = None,
        ego_pose: torch.Tensor | None = None,
        **_: Any,
    ) -> RoadVLAOutput:
        batch_size = pixel_values.shape[0]
        if ego_pose is None:
            ego_pose = torch.zeros((batch_size, 3), device=pixel_values.device, dtype=torch.float32)
        if ego_state is None:
            ego_state = torch.zeros((batch_size, 3), device=pixel_values.device, dtype=pixel_values.dtype)
        vision = self.vision_encoder(pixel_values)
        language = self.language_encoder(input_ids=input_ids, attention_mask=attention_mask)
        fusion = self.fusion(
            vision_tokens=vision.tokens,
            vision_mask=vision.mask,
            language_tokens=language.tokens,
            language_mask=language.mask,
            ego_pose=ego_pose,
            ego_state=ego_state.to(dtype=vision.tokens.dtype),
        )
        action = self.action_head(fusion.latents, fusion.pooled)
        return RoadVLAOutput(
            trajectory=action.trajectory,
            yaw=action.yaw,
            speed=action.speed,
            log_std=action.log_std,
            controls=action.controls,
            deltas=action.deltas,
            scene_embedding=fusion.pooled,
            scene_tokens=fusion.latents,
            auxiliary={
                "vision_pooled": vision.pooled,
                "language_pooled": language.pooled,
                "decoder_tokens": action.decoder_tokens,
            },
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            if not any(parameter.requires_grad for parameter in self.vision_encoder.parameters()):
                self.vision_encoder.eval()
            if not any(parameter.requires_grad for parameter in self.language_encoder.parameters()):
                self.language_encoder.eval()
        return self

    @torch.inference_mode()
    def predict(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ego_state: torch.Tensor | None = None,
        ego_pose: torch.Tensor | None = None,
    ) -> RoadVLAOutput:
        was_training = self.training
        self.eval()
        output = self.forward(pixel_values, input_ids, attention_mask, ego_state, ego_pose)
        if was_training:
            self.train()
        return output

    def parameter_report(self) -> dict[str, int | float]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        groups = {}
        for name in ("vision_encoder", "language_encoder", "fusion", "action_head"):
            module = getattr(self, name)
            groups[f"{name}_total"] = sum(parameter.numel() for parameter in module.parameters())
            groups[f"{name}_trainable"] = sum(
                parameter.numel() for parameter in module.parameters() if parameter.requires_grad
            )
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "trainable_percent": 100.0 * trainable / max(total, 1),
            **groups,
        }

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        encoder_parameters: list[nn.Parameter] = []
        head_parameters: list[nn.Parameter] = []
        for module in (self.vision_encoder, self.language_encoder):
            encoder_parameters.extend(
                parameter for parameter in module.parameters() if parameter.requires_grad
            )
        for module in (self.fusion, self.action_head):
            head_parameters.extend(parameter for parameter in module.parameters() if parameter.requires_grad)
        return {"encoders": encoder_parameters, "policy": head_parameters}
