"""Composite masked imitation objective for command-conditioned ego planning."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from models.collision import collision_penalty
from utils.config import LossConfig


@dataclass
class TrajectoryLossOutput:
    total: torch.Tensor
    components: dict[str, torch.Tensor]

    def detached(self) -> dict[str, float]:
        return {name: float(value.detach().cpu()) for name, value in self.components.items()}


def masked_mean(values: torch.Tensor, mask: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(dtype=values.dtype)
    expanded = weights.expand_as(values)
    return (values * expanded).sum() / expanded.sum().clamp_min(epsilon)


def gather_last_valid(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim < 2 or mask.shape != values.shape[:2]:
        raise ValueError("mask must match the first two dimensions of values")
    indices = mask.long().sum(dim=1).clamp_min(1) - 1
    batch = torch.arange(values.shape[0], device=values.device)
    return values[batch, indices]


def cumulative_travel_distance(xy: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    deltas = torch.diff(xy.float(), dim=1, prepend=torch.zeros_like(xy[:, :1]).float())
    distances = torch.linalg.vector_norm(deltas, dim=-1)
    return distances.masked_fill(~valid, 0.0).cumsum(dim=1)


def target_controls(
    target_xy: torch.Tensor,
    target_yaw: torch.Tensor,
    interval: float,
) -> torch.Tensor:
    origin_xy = torch.zeros_like(target_xy[:, :1])
    deltas = torch.diff(torch.cat([origin_xy, target_xy], dim=1), dim=1)
    speed = torch.linalg.vector_norm(deltas, dim=-1) / interval
    previous_speed = torch.cat([speed[:, :1], speed[:, :-1]], dim=1)
    acceleration = (speed - previous_speed) / interval
    previous_yaw = torch.cat([torch.zeros_like(target_yaw[:, :1]), target_yaw[:, :-1]], dim=1)
    yaw_delta = torch.atan2(torch.sin(target_yaw - previous_yaw), torch.cos(target_yaw - previous_yaw))
    curvature = yaw_delta / torch.linalg.vector_norm(deltas, dim=-1).clamp_min(0.2)
    return torch.stack([acceleration.clamp(-8, 8), curvature.clamp(-0.35, 0.35)], dim=-1)


class CompositeTrajectoryLoss(nn.Module):
    def __init__(self, config: LossConfig, waypoint_interval: float = 0.5) -> None:
        super().__init__()
        self.config = config
        self.waypoint_interval = waypoint_interval

    def forward(
        self,
        prediction,
        target_xy: torch.Tensor,
        target_yaw: torch.Tensor,
        target_mask: torch.Tensor,
        target_speed: torch.Tensor | None = None,
        obstacle_boxes: torch.Tensor | None = None,
        obstacle_mask: torch.Tensor | None = None,
        obstacle_observation_mask: torch.Tensor | None = None,
    ) -> TrajectoryLossOutput:
        predicted_xy = prediction.trajectory
        if predicted_xy.shape != target_xy.shape:
            raise ValueError(
                f"Prediction shape {predicted_xy.shape} differs from target {target_xy.shape}"
            )
        if target_mask.shape != target_xy.shape[:2]:
            raise ValueError("target_mask must have shape [B, T]")
        mask = target_mask.bool()
        if prediction.log_std is not None:
            log_std = prediction.log_std
            inverse_variance = torch.exp(-2.0 * log_std)
            squared_error = (predicted_xy - target_xy).square()
            point_loss = 0.5 * squared_error * inverse_variance + log_std
            trajectory_loss = masked_mean(point_loss, mask)
            uncertainty_regularizer = masked_mean(log_std.square(), mask)
        else:
            point_loss = F.huber_loss(
                predicted_xy,
                target_xy,
                reduction="none",
                delta=self.config.huber_delta,
            )
            trajectory_loss = masked_mean(point_loss, mask)
            uncertainty_regularizer = predicted_xy.new_zeros(())

        predicted_endpoint = gather_last_valid(predicted_xy, mask)
        target_endpoint = gather_last_valid(target_xy, mask)
        endpoint_errors = F.smooth_l1_loss(
            predicted_endpoint,
            target_endpoint,
            beta=self.config.huber_delta,
            reduction="none",
        )
        endpoint_axis_weights = endpoint_errors.new_tensor(
            [self.config.endpoint_longitudinal_multiplier, 1.0]
        )
        endpoint_loss = (endpoint_errors * endpoint_axis_weights).mean()

        if predicted_xy.shape[1] >= 3:
            predicted_second = torch.diff(predicted_xy, n=2, dim=1)
            target_second = torch.diff(target_xy, n=2, dim=1)
            smooth_mask = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
            smoothness_loss = masked_mean(
                F.smooth_l1_loss(predicted_second, target_second, reduction="none"), smooth_mask
            )
        else:
            smoothness_loss = predicted_xy.new_zeros(())

        heading_error = 1.0 - torch.cos(prediction.yaw - target_yaw)
        heading_loss = masked_mean(heading_error, mask)

        if target_speed is None:
            origin_xy = torch.zeros_like(target_xy[:, :1])
            target_deltas = torch.diff(torch.cat([origin_xy, target_xy], dim=1), dim=1)
            target_speed = torch.linalg.vector_norm(target_deltas, dim=-1) / self.waypoint_interval
        if target_speed.shape != target_mask.shape:
            raise ValueError("target_speed must have shape [B, T]")
        speed_loss = masked_mean(
            F.smooth_l1_loss(prediction.speed, target_speed, reduction="none"), mask
        )

        if prediction.controls is not None:
            expected_controls = target_controls(target_xy, target_yaw, self.waypoint_interval)
            control_loss = masked_mean(
                F.smooth_l1_loss(prediction.controls, expected_controls, reduction="none"), mask
            )
        else:
            control_loss = predicted_xy.new_zeros(())

        weighted = {
            "trajectory": trajectory_loss * self.config.trajectory_weight,
            "endpoint": endpoint_loss * self.config.endpoint_weight,
            "smoothness": smoothness_loss * self.config.smoothness_weight,
            "heading": heading_loss * self.config.heading_weight,
            "speed": speed_loss * self.config.speed_weight,
            "control": control_loss * self.config.control_weight,
            "uncertainty": uncertainty_regularizer * self.config.uncertainty_regularizer,
        }
        if self.config.collision_weight:
            if obstacle_boxes is None or obstacle_mask is None or obstacle_observation_mask is None:
                raise ValueError("Collision loss requires annotated obstacle boxes and coverage masks")
            if not (obstacle_observation_mask[:, 1:].bool() & mask).any():
                raise ValueError("Collision supervision has no observed valid future timestamps")
            weighted["collision"] = collision_penalty(
                predicted_xy, prediction.yaw, obstacle_boxes, obstacle_mask,
                obstacle_observation_mask, mask, self.config,
            ) * self.config.collision_weight
        if self.config.cumulative_distance_weight:
            distance_error = F.smooth_l1_loss(
                cumulative_travel_distance(predicted_xy, mask),
                cumulative_travel_distance(target_xy, mask),
                beta=self.config.huber_delta,
                reduction="none",
            )
            weighted["cumulative_distance"] = (
                masked_mean(distance_error, mask) * self.config.cumulative_distance_weight
            )
        total = sum(weighted.values(), start=predicted_xy.new_zeros(()))
        components = {"loss": total, **weighted}
        return TrajectoryLossOutput(total=total, components=components)
