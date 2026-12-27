"""Learn a command-conditioned displacement prior from training observations only."""

import torch
from torch import nn

from models.speed_adjust import AdjustedPlan


class MotionPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(10, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 24),
        )

    def forward(self, state, cmd):
        v, a, w = state.float().unbind(-1)
        v = v.clamp(0, 22)
        a = a.clamp(-4, 3)
        w = w.clamp(-0.6, 0.6)
        obs = torch.stack((v / 6, a, w * 5, w * v, (v < 0.1).float()), 1)
        motion = torch.cat([obs, nn.functional.one_hot(cmd.long(), 5).float()], 1)
        residual = self.layers(motion).reshape(-1, 12, 2)
        baseline = torch.stack((v * 0.5, torch.zeros_like(v)), 1)
        return torch.cumsum(baseline[:, None] + residual, 1)


COMMANDS = ("follow_lane", "go_straight", "stop", "turn_left", "turn_right")


@torch.inference_mode()
def combine_plan(
    visual: AdjustedPlan, prior: MotionPrior, ego_state: torch.Tensor, commands, has_history
) -> AdjustedPlan:
    """Blend a command-conditioned motion forecast with the calibrated visual plan.

    No target coordinates, maps, collision labels or future states are used here.
    On the first observation retain the visual planner. Suppress stationary drift
    only with a measured near-zero speed and an explicit stop command.
    """
    if ego_state.shape != (len(visual.trajectory), 3) or len(commands) != len(ego_state):
        raise ValueError("One state and command are required per trajectory")
    if not torch.isfinite(ego_state).all() or torch.any(ego_state[:, 0] < 0):
        raise ValueError("Invalid measured ego motion")
    flags = torch.as_tensor(has_history, device=ego_state.device)
    if flags.shape != (len(ego_state),) or flags.dtype != torch.bool:
        raise ValueError("Expected a boolean history flag per example")
    cmd = torch.tensor([COMMANDS.index(c) for c in commands], device=ego_state.device)
    motion = prior(ego_state, cmd)
    if not torch.isfinite(motion).all():
        raise ValueError("Invalid motion prior output")
    stop = cmd == COMMANDS.index("stop")
    hold = flags & stop & (ego_state[:, 0] < 0.15)
    blend = flags & ~stop
    xy = torch.where(
        blend[:, None, None], torch.lerp(visual.trajectory, motion, 0.65), visual.trajectory
    )
    xy = torch.where(hold[:, None, None], 0.0, xy)
    delta = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1]))
    speed = delta.norm(dim=-1) * 2
    yaw = torch.atan2(delta[..., 1], delta[..., 0])
    steps = torch.arange(1, 13, device=xy.device)
    previous = torch.where(speed >= 0.1, steps, 0).cummax(dim=1).values
    yaw = torch.cat([torch.zeros_like(yaw[:, :1]), yaw], 1).gather(1, previous)
    active = blend | hold
    return AdjustedPlan(
        xy,
        torch.where(active[:, None], speed, visual.speed),
        torch.where(active[:, None], yaw, visual.yaw),
        active,
    )
