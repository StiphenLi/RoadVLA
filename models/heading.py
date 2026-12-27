"""Align the initial route tangent with motion measured before the planning horizon."""

import math

import torch

from models.speed_adjust import AdjustedPlan

# Time scale in seconds. Turns need to follow the changing route sooner.
DECAY_SECONDS = {"go_straight": 1.2, "follow_lane": 0.8, "turn_left": 0.4, "turn_right": 0.4}


def _wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def _course_offset(state, recent):
    if recent is None:
        return torch.zeros_like(state[:, :1])
    offsets = [0.0 if item is None else item.get("course_offset_rad", 0.0) for item in recent]
    if len(offsets) != len(state) or any(
        type(x) not in (int, float) or not math.isfinite(x) or abs(x) > math.pi for x in offsets
    ):
        raise ValueError("Expected one finite course offset in [-pi, pi] per observation")
    # A course computed from very short displacements is unreliable.
    confidence = ((state[:, :1] - 1) / 2).clamp(0, 1)
    return state.new_tensor(offsets)[:, None].clamp(-0.08, 0.08) * confidence


@torch.inference_mode()
def align_heading(path: AdjustedPlan, state, commands, recent=None) -> AdjustedPlan:
    """Preserve each interval's length and leave stops and missing-history plans intact."""
    if path.profile_index is None:
        return path
    use = path.profile_index >= 0
    angles = path.yaw
    # Smooth interior directions with circular differences across the ±pi boundary.
    change = _wrap(angles.diff(dim=1))
    interior = angles[:, 1:-1] + 0.25 * change.diff(dim=1)
    route = torch.cat((angles[:, :1], interior, angles[:, -1:]), dim=1)

    midpoint = (torch.arange(12, device=angles.device, dtype=angles.dtype) + 0.5) * 0.5
    tau = angles.new_tensor([DECAY_SECONDS.get(command, 0.4) for command in commands])[:, None]
    course = _course_offset(state, recent) + state[:, 2:3].clamp(-0.6, 0.6) * midpoint
    weight = torch.exp(-0.5 * (midpoint / tau).square())
    direction = route + weight * _wrap(course - route)

    xy = path.trajectory
    distances = xy.diff(dim=1, prepend=torch.zeros_like(xy[:, :1])).norm(dim=-1)
    steps = torch.stack((direction.cos(), direction.sin()), dim=-1) * distances[..., None]
    points = torch.where(use[:, None, None], steps.cumsum(dim=1), xy)
    delta = points.diff(dim=1, prepend=torch.zeros_like(points[:, :1]))
    heading = torch.atan2(delta[..., 1], delta[..., 0])
    index = torch.arange(1, 13, device=xy.device)
    previous = torch.where(delta.norm(dim=-1) >= 0.05, index, 0).cummax(1).values
    held = torch.cat((torch.zeros_like(heading[:, :1]), heading), dim=1).gather(1, previous)
    return AdjustedPlan(
        points,
        path.speed,
        torch.where(use[:, None], held, angles),
        path.active,
        path.map_active,
        path.profile_index,
    )
