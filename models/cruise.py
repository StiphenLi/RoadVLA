"""Refine long-horizon cruise plans with two causal acceleration estimates."""

import torch

from models.progress import _bounded_speeds
from models.speed_adjust import AdjustedPlan


@torch.inference_mode()
def refine_cruise(
    path: AdjustedPlan, motion, keyframe, commands, recent, *, speed_limit=None
) -> AdjustedPlan:
    """Correct cruise only when pose history supports a second acceleration estimate."""
    if path.profile_index is None or recent is None:
        return path
    use = torch.tensor(
        [
            cmd in {"go_straight", "follow_lane"}
            and row is not None
            and row.get("acceleration_mps2") is not None
            for cmd, row in zip(commands, recent, strict=True)
        ],
        device=motion.device,
    ) & (path.profile_index >= 0)
    straight = torch.tensor([c == "go_straight" for c in commands], device=motion.device)
    v = motion[:, :1]
    a = motion[:, 1:2].clamp(-3, 2)
    b = keyframe[:, 1:2].clamp(-3, 2)
    trend = torch.where(a * b > 0, (a + b) * 0.5, 0.0)
    confidence = ((v - 2) / 4).clamp(0, 1)
    time = (torch.arange(12, device=v.device, dtype=v.dtype) + 0.5) * 0.5
    # A short-window estimate can be noisy while pulling away. Fade it
    # in between 2 and 6 m/s, and apply at most half a second of trend.
    # Taper the change below 1 m/s to preserve stationary segments.
    change = confidence * trend * (time / 12)
    desired = (path.speed + change * path.speed.clamp(0, 1)).clamp_min(0)
    if speed_limit is not None:
        desired = desired.clamp_max(speed_limit)
    speeds = _bounded_speeds(v[:, 0], desired[:, None])[:, 0]
    # Reduce small accumulated steering errors for an explicit straight request.
    fade = ((time - 1.5) / 2).clamp(0, 1)
    yaw = path.yaw - straight[:, None] * 0.75 * fade * path.yaw.clamp(-0.05, 0.05)
    xy = (torch.stack((yaw.cos(), yaw.sin()), -1) * speeds[..., None] * 0.5).cumsum(1)
    step = torch.arange(1, 13, device=xy.device)
    last = torch.where(speeds >= 0.1, step, 0).cummax(dim=1).values
    headings = torch.cat((torch.zeros_like(yaw[:, :1]), yaw), 1).gather(1, last)
    return AdjustedPlan(
        torch.where(use[:, None, None], xy, path.trajectory),
        torch.where(use[:, None], speeds, path.speed),
        torch.where(use[:, None], headings, path.yaw),
        path.active,
        path.map_active,
        path.profile_index,
    )
