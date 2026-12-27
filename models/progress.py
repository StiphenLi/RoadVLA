"""Plan longitudinal progress along a command-conditioned reference path."""

import math

import torch
from torch import nn

from models.speed_adjust import AdjustedPlan


def front_features(tokens: torch.Tensor):
    """Pool the central road region before adding camera or pose embeddings."""
    if tokens.shape[1:] != (196, 768):
        raise ValueError("Expected the 14 by 14 SigLIP grid from the front view")
    grid = tokens.reshape(len(tokens), 14, 14, 768).float()
    # Match the FP16 storage used when fitting the progress cost.
    return grid[:, 4:10, 4:10].mean((1, 2)).half().float()


class TravelCost(nn.Module):
    """Learn a preferred progress curve from front-view features and measured motion."""

    center: torch.Tensor
    scale: torch.Tensor

    def __init__(self, width=768):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.context = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(width, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.3)
        )
        self.state = nn.Sequential(nn.Linear(13, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.cost = nn.Sequential(
            nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 12)
        )

    def forward(self, state, keyframe, cmd, tokens):
        v, a, w = state.float().unbind(-1)
        v = v.clamp(0, 22)
        a = a.clamp(-4, 3)
        w = w.clamp(-0.6, 0.6)
        vk, ak, wk = keyframe.float().unbind(-1)
        obs = torch.stack(
            (
                v / 6,
                a,
                w * 5,
                w * v,
                (v < 0.1).float(),
                (v - vk).clamp(-1, 1) * 3,
                ak.clamp(-4, 3),
                wk.clamp(-0.6, 0.6) * 5,
            ),
            1,
        )
        features = self.state(torch.cat((obs, nn.functional.one_hot(cmd.long(), 5).float()), 1))
        appearance = self.context(((tokens.float() - self.center) / self.scale).clamp(-5, 5))
        accel = self.cost(torch.cat((features, appearance), 1)).clamp(-4, 3)
        return (v[:, None] + 0.5 * accel.cumsum(1)).clamp(0, 25)


def _bounded_speeds(initial, desired):
    # Half-second intervals, at most 3 m/s² of acceleration or 5 m/s² of braking.
    speeds = []
    previous = initial[:, None]
    for target in desired.unbind(-1):
        previous = target.clamp_min(previous - 2.5).clamp_max(previous + 1.5)
        speeds.append(previous)
    return torch.stack(speeds, -1)


def _cost(speed, initial, reference, goal, weight, comfort):
    accel = (
        torch.diff(speed, dim=-1, prepend=initial[:, None, None].expand(-1, speed.shape[1], 1)) * 2
    )
    change = accel.diff(dim=-1)

    def tracking(target):
        return (speed - target[:, None]).cumsum(-1).mul(0.5).square().mean(-1)

    return (
        (1.0 - weight) * tracking(reference)
        + weight * tracking(goal)
        + comfort * (accel.square().mean(-1) + change.square().mean(-1))
    )


@torch.inference_mode()
def choose_progress(path: AdjustedPlan, state, commands, history, goal, *, speed_limit=None):
    """Select a speed profile and integrate its distances along the reference headings."""
    if speed_limit is not None and (not math.isfinite(speed_limit) or speed_limit < 0):
        raise ValueError("Speed limit must be finite and nonnegative")
    if goal.shape != path.speed.shape or not torch.isfinite(goal).all() or torch.any(goal < 0):
        raise ValueError("A nonnegative finite speed preference is required per point")
    initial = state[:, 0]
    flags = torch.as_tensor(history, device=initial.device)
    stop = torch.tensor([c == "stop" for c in commands], device=initial.device)
    use = flags & ~stop
    delta = torch.diff(path.trajectory, dim=1, prepend=torch.zeros_like(path.trajectory[:, :1]))
    norm = delta.norm(dim=-1)
    reference = norm * 2
    ratios = torch.linspace(0.0, 1.0, 5, device=initial.device)[None, :, None]
    desired = torch.lerp(reference[:, None], goal[:, None], ratios)
    if speed_limit is not None:
        if not flags.all():
            raise ValueError("A speed limit requires measured speed history")
        if stop.any():
            raise ValueError("A stop uses its own braking rule. Omit the speed limit.")
        desired = desired.clamp_max(speed_limit)
    speeds = _bounded_speeds(initial, desired)
    scores = _cost(speeds, initial, reference, goal, weight=0.5, comfort=3.0)
    winner = scores.argmin(1)
    chosen = speeds[torch.arange(len(initial), device=initial.device), winner]
    velocity = torch.where(use[:, None], chosen, path.speed)
    direction = delta / norm.clamp_min(1.0e-6)[..., None]
    forward = torch.stack([torch.cos(path.yaw), torch.sin(path.yaw)], -1)
    direction = torch.where((norm < 0.05)[..., None], forward, direction)
    xy = (direction * chosen[..., None] * 0.5).cumsum(1)
    xy = torch.where(use[:, None, None], xy, path.trajectory)
    d = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1]))
    angle = torch.atan2(d[..., 1], d[..., 0])
    steps = torch.arange(1, 13, device=initial.device)
    previous = torch.where(d.norm(dim=-1) >= 0.05, steps, 0).cummax(1).values
    yaw = torch.cat([torch.zeros_like(angle[:, :1]), angle], 1).gather(1, previous)
    return AdjustedPlan(
        xy,
        velocity,
        torch.where(use[:, None], yaw, path.yaw),
        path.active,
        path.map_active,
        torch.where(use, winner, -1),
    )
