"""Kinematic plausibility diagnostics for predicted paths."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class KinematicLimits:
    max_speed_mps: float = 20.0
    max_acceleration_mps2: float = 5.0
    max_deceleration_mps2: float = 8.0
    max_jerk_mps3: float = 8.0
    max_curvature_1pm: float = 0.25
    max_lateral_acceleration_mps2: float = 5.0


def path_kinematics(xy: torch.Tensor, interval: float) -> dict[str, torch.Tensor]:
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError("xy must have shape [B, T, 2]")
    origin = torch.zeros_like(xy[:, :1])
    deltas = torch.diff(torch.cat([origin, xy], dim=1), dim=1)
    distance = torch.linalg.vector_norm(deltas, dim=-1)
    speed = distance / interval
    previous_speed = torch.cat([speed[:, :1], speed[:, :-1]], dim=1)
    acceleration = (speed - previous_speed) / interval
    previous_acceleration = torch.cat([acceleration[:, :1], acceleration[:, :-1]], dim=1)
    jerk = (acceleration - previous_acceleration) / interval
    heading = torch.atan2(deltas[..., 1], deltas[..., 0].clamp_min(1e-8))
    previous_heading = torch.cat([torch.zeros_like(heading[:, :1]), heading[:, :-1]], dim=1)
    heading_delta = torch.atan2(
        torch.sin(heading - previous_heading), torch.cos(heading - previous_heading)
    )
    curvature = heading_delta / distance.clamp_min(0.2)
    lateral_acceleration = speed.square() * curvature
    return {
        "speed": speed,
        "acceleration": acceleration,
        "jerk": jerk,
        "heading": heading,
        "curvature": curvature,
        "lateral_acceleration": lateral_acceleration,
    }


def kinematic_violation_rates(
    xy: torch.Tensor,
    mask: torch.Tensor,
    interval: float,
    limits: KinematicLimits | None = None,
) -> dict[str, float]:
    limits = limits or KinematicLimits()
    values = path_kinematics(xy, interval)
    valid = mask.bool()

    def rate(condition: torch.Tensor) -> float:
        selected = condition[valid]
        return float(selected.float().mean().cpu()) if selected.numel() else 0.0

    return {
        "speed_violation_rate": rate(values["speed"] > limits.max_speed_mps),
        "acceleration_violation_rate": rate(values["acceleration"] > limits.max_acceleration_mps2),
        "deceleration_violation_rate": rate(values["acceleration"] < -limits.max_deceleration_mps2),
        "jerk_violation_rate": rate(values["jerk"].abs() > limits.max_jerk_mps3),
        "curvature_violation_rate": rate(values["curvature"].abs() > limits.max_curvature_1pm),
        "lateral_acceleration_violation_rate": rate(
            values["lateral_acceleration"].abs() > limits.max_lateral_acceleration_mps2
        ),
    }


def aggregate_kinematic_statistics(
    xy: torch.Tensor, mask: torch.Tensor, interval: float
) -> dict[str, float]:
    values = path_kinematics(xy, interval)
    valid = mask.bool()
    result = {}
    for name, tensor in values.items():
        selected = tensor[valid]
        if selected.numel():
            result[f"{name}_mean_abs"] = float(selected.abs().mean().cpu())
            result[f"{name}_max_abs"] = float(selected.abs().max().cpu())
    return result

