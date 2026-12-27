"""Learn a command-conditioned displacement prior from training observations only."""

import math

import torch
from torch import nn

from models.speed_adjust import AdjustedPlan, adjust_speed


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


def _motion_state(ego_state, history, recent):
    """Use optional short-window measurements only for the planning branches."""
    if recent is None:
        return ego_state
    if len(recent) != len(ego_state):
        raise ValueError("Expected one recent motion observation per example")
    updates = []
    for item in recent:
        if item is None:
            updates.append((None, None, None))
            continue
        if not isinstance(item, dict) or not {"speed_mps", "yaw_rate_rps"} <= item.keys():
            raise ValueError("Recent motion requires speed and yaw rate")
        values = (item["speed_mps"], item.get("acceleration_mps2"), item["yaw_rate_rps"])
        if (
            any(
                type(v) not in (float, int) or not math.isfinite(v)
                for j, v in enumerate(values)
                if j != 1 or v is not None
            )
            or values[0] < 0
        ):
            raise ValueError("Invalid recent motion measurement")
        updates.append(values)
    present = ego_state.new_tensor(
        [[x is not None for x in row] for row in updates], dtype=torch.bool
    )
    measured = ego_state.new_tensor([[x if x is not None else 0.0 for x in row] for row in updates])
    flags = torch.as_tensor(history, device=ego_state.device)
    if flags.shape != (len(ego_state),) or flags.dtype != torch.bool:
        raise ValueError("Expected a boolean history flag per example")
    return torch.where(flags[:, None] & present, measured, ego_state)


@torch.inference_mode()
def refine_plan(prediction, prior, ego_state, commands, history, recent=None):
    """Keep the original visual inputs. Refine motion from current and earlier poses."""
    state = _motion_state(ego_state, history, recent)
    visual = adjust_speed(
        prediction.trajectory, prediction.yaw, prediction.speed, state[:, 0], history
    )
    return combine_plan(visual, prior, state, commands, history)


def _stop_path(visual, state, history):
    """Brake along the forward axis, with no reversal after reaching zero speed."""
    speed = state[:, :1]
    decel = (-state[:, 1:2]).clamp_min(1.0)
    time = torch.arange(1, 13, device=state.device, dtype=state.dtype) * 0.5
    t = torch.minimum(time, speed / decel)
    distance = speed * t - 0.5 * decel * t.square()
    distance = torch.where(speed < 0.15, 0.0, distance)
    # Without speed history retain only monotone forward progress from the visual plan.
    fallback = visual[..., 0].clamp_min(0).cummax(dim=1).values
    forward = torch.where(history[:, None], distance, fallback)
    return torch.stack((forward, torch.zeros_like(forward)), dim=-1)


@torch.inference_mode()
def combine_plan(
    visual: AdjustedPlan, prior: MotionPrior, ego_state: torch.Tensor, commands, has_history
) -> AdjustedPlan:
    """Blend a command-conditioned motion forecast with the calibrated visual plan.

    No target coordinates, maps, collision labels or future states are used here.
    Use the visual planner for first observations except for the forward-only
    constraint on explicit stops.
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
    blend = flags & ~stop
    xy = torch.where(
        blend[:, None, None], torch.lerp(visual.trajectory, motion, 0.65), visual.trajectory
    )
    braking = _stop_path(visual.trajectory, ego_state, flags)
    xy = torch.where(stop[:, None, None], braking, xy)
    delta = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1]))
    speed = delta.norm(dim=-1) * 2
    yaw = torch.atan2(delta[..., 1], delta[..., 0])
    steps = torch.arange(1, 13, device=xy.device)
    previous = torch.where(speed >= 0.1, steps, 0).cummax(dim=1).values
    yaw = torch.cat([torch.zeros_like(yaw[:, :1]), yaw], 1).gather(1, previous)
    active = blend | stop
    return AdjustedPlan(
        xy,
        torch.where(active[:, None], speed, visual.speed),
        torch.where(active[:, None], yaw, visual.yaw),
        active,
    )
