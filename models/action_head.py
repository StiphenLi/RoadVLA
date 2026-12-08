"""Temporal action decoder that maps fused scene/command tokens to a continuous ego plan."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from utils.config import ActionHeadConfig


@dataclass
class ActionHeadOutput:
    trajectory: torch.Tensor
    deltas: torch.Tensor
    yaw: torch.Tensor
    speed: torch.Tensor
    log_std: torch.Tensor | None
    controls: torch.Tensor | None
    decoder_tokens: torch.Tensor


def sinusoidal_time_embedding(
    count: int, dimension: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    if dimension < 4:
        raise ValueError("Time embedding dimension must be at least 4")
    positions = torch.arange(1, count + 1, device=device, dtype=torch.float32).unsqueeze(1)
    half = dimension // 2
    frequencies = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / max(half - 1, 1))
    )
    angles = positions * frequencies.unsqueeze(0)
    embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
    if embedding.shape[-1] < dimension:
        embedding = torch.nn.functional.pad(embedding, (0, dimension - embedding.shape[-1]))
    return embedding.to(dtype=dtype)


class TrajectoryDecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        normalized = self.self_norm(queries)
        attended, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        queries = queries + self.dropout(attended)
        cross, _ = self.cross_attention(
            self.cross_norm(queries), self.memory_norm(memory), self.memory_norm(memory), need_weights=False
        )
        queries = queries + self.dropout(cross)
        return queries + self.ffn(self.ffn_norm(queries))


class TrajectoryActionHead(nn.Module):
    def __init__(self, config: ActionHeadConfig, waypoint_interval: float = 0.5) -> None:
        super().__init__()
        self.config = config
        self.waypoint_interval = waypoint_interval
        self.waypoint_queries = nn.Parameter(
            torch.empty(1, config.num_waypoints, config.hidden_dim)
        )
        self.context_projection = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.layers = nn.ModuleList(
            [
                TrajectoryDecoderLayer(config.hidden_dim, config.num_heads, config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.hidden_dim)
        self.delta_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, 2),
        )
        self.uncertainty_head = (
            nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim // 2),
                nn.GELU(),
                nn.Linear(config.hidden_dim // 2, 2),
            )
            if config.predict_uncertainty
            else None
        )
        self.control_head = (
            nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim // 2),
                nn.GELU(),
                nn.Linear(config.hidden_dim // 2, 2),
            )
            if config.predict_controls
            else None
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.waypoint_queries, std=0.02)
        delta_output = self.delta_head[-1]
        if not isinstance(delta_output, nn.Linear):
            raise TypeError("delta_head must end with a linear layer")
        nn.init.zeros_(delta_output.weight)
        nn.init.zeros_(delta_output.bias)
        with torch.no_grad():
            delta_output.bias[0] = (
                math.atanh(1.0 / (1.0 + math.exp(0.4)))
                if self.config.delta_parameterization == "signed" else -0.4
            )
        if self.uncertainty_head is not None:
            uncertainty_output = self.uncertainty_head[-1]
            if not isinstance(uncertainty_output, nn.Linear):
                raise TypeError("uncertainty_head must end with a linear layer")
            nn.init.zeros_(uncertainty_output.weight)
            nn.init.constant_(uncertainty_output.bias, -0.5)
        if self.control_head is not None:
            control_output = self.control_head[-1]
            if not isinstance(control_output, nn.Linear):
                raise TypeError("control_head must end with a linear layer")
            nn.init.zeros_(control_output.weight)
            nn.init.zeros_(control_output.bias)

    def forward(self, scene_tokens: torch.Tensor, scene_pooled: torch.Tensor) -> ActionHeadOutput:
        batch_size = scene_tokens.shape[0]
        time_embedding = sinusoidal_time_embedding(
            self.config.num_waypoints,
            self.config.hidden_dim,
            device=scene_tokens.device,
            dtype=scene_tokens.dtype,
        )
        queries = self.waypoint_queries.expand(batch_size, -1, -1)
        queries = queries + time_embedding.unsqueeze(0)
        queries = queries + self.context_projection(scene_pooled).unsqueeze(1)
        for layer in self.layers:
            queries = layer(queries, scene_tokens)
        decoded = self.final_norm(queries)

        raw_delta = self.delta_head(decoded)
        max_step = self.config.max_step_distance
        if self.config.delta_parameterization == "forward_only":
            # Explicit compatibility mode for checkpoints trained before signed decoding.
            forward_delta = torch.sigmoid(raw_delta[..., :1]) * max_step
            lateral_delta = torch.tanh(raw_delta[..., 1:2]) * (max_step * 0.35)
            deltas = torch.cat([forward_delta, lateral_delta], dim=-1)
        else:
            # Radial bound preserves direction, permits exact stops and limits step norm.
            radius = torch.linalg.vector_norm(raw_delta, dim=-1, keepdim=True).clamp_min(1e-6)
            deltas = raw_delta * (max_step * torch.tanh(radius) / radius)
        trajectory = torch.cumsum(deltas, dim=1)
        stationary = deltas.square().sum(dim=-1) < 1e-12
        heading_x = torch.where(stationary, torch.ones_like(deltas[..., 0]), deltas[..., 0])
        yaw = torch.atan2(deltas[..., 1], heading_x)
        speed = torch.linalg.vector_norm(deltas, dim=-1) / self.waypoint_interval

        log_std = None
        if self.uncertainty_head is not None:
            log_std = self.uncertainty_head(decoded).clamp(min=-5.0, max=3.0)
        controls = None
        if self.control_head is not None:
            raw_controls = torch.tanh(self.control_head(decoded))
            acceleration = raw_controls[..., :1] * 8.0
            curvature = raw_controls[..., 1:2] * 0.35
            controls = torch.cat([acceleration, curvature], dim=-1)
        return ActionHeadOutput(
            trajectory=trajectory,
            deltas=deltas,
            yaw=yaw,
            speed=speed,
            log_std=log_std,
            controls=controls,
            decoder_tokens=decoded,
        )
