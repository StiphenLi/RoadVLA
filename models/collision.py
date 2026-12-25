"""Differentiable BEV footprint separation and sampled-time collision measurements.

These are annotation-based open-loop diagnostics, not a collision-free control guarantee
and not the official nuScenes/UniAD collision protocol. Future boxes never enter the policy.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from utils.config import LossConfig


def rectangle_separation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Maximum separating-axis gap in metres for broadcastable (x,y,yaw,length,width).

    Positive means separated on at least one axis; nonpositive means touching/overlapping.
    This is a piecewise differentiable SAT gap, not the exact Euclidean clearance.
    """
    left, right = left.float(), right.float()
    lx = torch.stack([left[..., 2].cos(), left[..., 2].sin()], dim=-1)
    ly = torch.stack([-left[..., 2].sin(), left[..., 2].cos()], dim=-1)
    rx = torch.stack([right[..., 2].cos(), right[..., 2].sin()], dim=-1)
    ry = torch.stack([-right[..., 2].sin(), right[..., 2].cos()], dim=-1)
    axes = torch.stack(torch.broadcast_tensors(lx, ly, rx, ry), dim=-2)
    delta = right[..., :2] - left[..., :2]
    projected = (delta.unsqueeze(-2) * axes).sum(-1).abs()
    left_radius = (
        (lx.unsqueeze(-2) * axes).sum(-1).abs() * left[..., 3:4] / 2
        + (ly.unsqueeze(-2) * axes).sum(-1).abs() * left[..., 4:5] / 2
    )
    right_radius = (
        (rx.unsqueeze(-2) * axes).sum(-1).abs() * right[..., 3:4] / 2
        + (ry.unsqueeze(-2) * axes).sum(-1).abs() * right[..., 4:5] / 2
    )
    return (projected - left_radius - right_radius).amax(dim=-1)


def _interpolate(values: torch.Tensor, substeps: int) -> torch.Tensor:
    alpha = torch.arange(1, substeps + 1, device=values.device, dtype=torch.float32) / substeps
    return (values[..., :-1, None, :] * (1 - alpha[:, None])
            + values[..., 1:, None, :] * alpha[:, None]).flatten(-3, -2)


def _interpolate_boxes(boxes: torch.Tensor, substeps: int) -> torch.Tensor:
    linear = _interpolate(boxes, substeps)
    delta = boxes[..., 1:, 2] - boxes[..., :-1, 2]
    delta = torch.atan2(delta.sin(), delta.cos())
    alpha = torch.arange(1, substeps + 1, device=boxes.device, dtype=torch.float32) / substeps
    yaw = (boxes[..., :-1, 2, None] + delta[..., None] * alpha).flatten(-2, -1)
    return torch.cat([linear[..., :2], yaw.unsqueeze(-1), linear[..., 3:]], dim=-1)


def _sample_mask(mask: torch.Tensor, substeps: int) -> torch.Tensor:
    # An actor appearing at a grid point can be checked there, but not interpolated backward.
    interior = (mask[..., :-1] & mask[..., 1:]).unsqueeze(-1).expand(*mask.shape[:-1], mask.shape[-1] - 1, substeps)
    endpoint = torch.arange(substeps, device=mask.device) == substeps - 1
    return torch.where(endpoint, mask[..., 1:, None], interior).flatten(-2, -1)


def sampled_collision_geometry(
    xy: torch.Tensor, yaw: torch.Tensor, obstacles: torch.Tensor,
    obstacle_mask: torch.Tensor, observation_mask: torch.Tensor,
    trajectory_mask: torch.Tensor, config: LossConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xy, yaw, obstacles = xy.float(), yaw.float(), obstacles.float()
    batch, steps, _ = xy.shape
    if (yaw.shape != (batch, steps) or obstacles.ndim != 4
            or obstacles.shape[0] != batch or obstacles.shape[2:] != (steps + 1, 5)
            or obstacle_mask.shape != obstacles.shape[:3]
            or observation_mask.shape != (batch, steps + 1)
            or trajectory_mask.shape != (batch, steps)):
        raise ValueError("Collision targets must match [B,A,T+1,5] boxes and their masks")
    if not torch.isfinite(xy).all() or not torch.isfinite(yaw).all() or not torch.isfinite(obstacles).all():
        raise ValueError("Non-finite collision geometry")
    zeros = torch.zeros_like(xy[:, :1])
    positions = torch.cat([zeros, xy], dim=1)
    headings = torch.cat([torch.zeros_like(yaw[:, :1]), yaw], dim=1)
    dimensions = torch.empty(batch, steps + 1, 2, device=xy.device, dtype=torch.float32)
    dimensions[..., 0], dimensions[..., 1] = config.ego_length_meters, config.ego_width_meters
    ego = torch.cat([positions, headings.unsqueeze(-1), dimensions], dim=-1)
    ego = _interpolate_boxes(ego, config.collision_substeps)
    offset = torch.stack([ego[..., 2].cos(), ego[..., 2].sin()], dim=-1)
    ego = torch.cat([ego[..., :2] + offset * config.ego_center_offset_meters, ego[..., 2:]], dim=-1)
    others = _interpolate_boxes(obstacles, config.collision_substeps)
    gap = rectangle_separation(ego[:, None], others)
    valid = _sample_mask(obstacle_mask.bool(), config.collision_substeps)
    covered = _sample_mask(observation_mask.bool(), config.collision_substeps)
    covered = covered & trajectory_mask.bool().repeat_interleave(config.collision_substeps, dim=-1)
    valid = valid & covered[:, None]
    return gap, valid, covered


def collision_penalty(
    xy: torch.Tensor, yaw: torch.Tensor, obstacles: torch.Tensor,
    obstacle_mask: torch.Tensor, observation_mask: torch.Tensor,
    trajectory_mask: torch.Tensor, config: LossConfig,
) -> torch.Tensor:
    gap, valid, covered = sampled_collision_geometry(
        xy, yaw, obstacles, obstacle_mask, observation_mask, trajectory_mask, config,
    )
    penalty = F.relu(config.collision_margin_meters - gap).square().masked_fill(~valid, 0)
    # Worst obstacle at each sampled instant: adding distant actors must not dilute the loss.
    worst = penalty.amax(dim=1) if penalty.shape[1] else xy[..., 0].repeat_interleave(config.collision_substeps, -1) * 0
    per_sample = worst.sum(-1) / covered.sum(-1).clamp_min(1)
    observed = covered.any(-1)
    return (per_sample * observed).sum() / observed.sum().clamp_min(1)


@torch.no_grad()
def collision_statistics(
    xy: torch.Tensor, yaw: torch.Tensor, obstacles: torch.Tensor,
    obstacle_mask: torch.Tensor, observation_mask: torch.Tensor,
    trajectory_mask: torch.Tensor, config: LossConfig,
) -> dict[str, torch.Tensor]:
    gap, valid, covered = sampled_collision_geometry(
        xy, yaw, obstacles, obstacle_mask, observation_mask, trajectory_mask, config,
    )
    hit = ((gap <= 0) & valid).any(dim=1)
    observed = covered.any(-1)
    nan = torch.full_like(observed, float("nan"), dtype=torch.float32)
    return {
        "collision_rate": torch.where(observed, hit.any(-1).float(), nan),
        "collision_step_rate": torch.where(observed, hit.sum(-1) / covered.sum(-1).clamp_min(1), nan),
        "collision_annotation_coverage": covered.sum(-1) / (
            trajectory_mask.sum(-1) * config.collision_substeps).clamp_min(1),
    }
