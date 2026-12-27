"""Cruise refinement stays within the existing profile and motion constraints."""

import unittest

import torch

from models.cruise import refine_cruise
from models.speed_adjust import AdjustedPlan


def inputs(n=1):
    speed = torch.full((n, 12), 6.0)
    yaw = torch.full_like(speed, 0.04)
    xy = (torch.stack((yaw.cos(), yaw.sin()), -1) * speed[..., None] * 0.5).cumsum(1)
    active = torch.ones(n, dtype=torch.bool)
    profile = torch.arange(n) % 5
    path = AdjustedPlan(xy, speed, yaw, active, ~active, profile)
    state = torch.tensor([[6.0, 1.0, 0.0]]).repeat(n, 1)
    return path, state, state.clone(), ["follow_lane"] * n, [{"acceleration_mps2": 1.0}] * n


class CruiseTests(unittest.TestCase):
    def test_skip_unsupported_commands_and_missing_observations(self):
        path, motion, keyframe, commands, recent = inputs(7)
        commands[:3] = ["turn_left", "turn_right", "stop"]
        path.profile_index[3] = -1
        recent[4:6] = [None, {"acceleration_mps2": None}]
        result = refine_cruise(path, motion, keyframe, commands, recent)
        for field in ("speed", "yaw", "trajectory"):
            self.assertTrue(torch.equal(getattr(path, field)[:6], getattr(result, field)[:6]))
        for field in ("active", "map_active", "profile_index"):
            self.assertIs(getattr(path, field), getattr(result, field))
        self.assertGreater(result.speed[-1, -1], 6)
        self.assertIs(refine_cruise(path, motion, keyframe, commands, None), path)
        path.profile_index = None
        self.assertIs(refine_cruise(path, motion, keyframe, commands, recent), path)

    def test_speed_trend_requires_agreement_and_fades_at_low_speed(self):
        path, motion, keyframe, commands, recent = inputs(5)
        motion[:, 0] = keyframe[:, 0] = torch.tensor([6, 4, 2, 6, 6])
        path.speed[:] = motion[:, :1]
        keyframe[3:, 1] = -7
        motion[4, 1] = -4
        recent[4] = {"acceleration_mps2": -4.0}
        result = refine_cruise(path, motion, keyframe, commands, recent)
        expected = torch.tensor([1, 0.5, 0, 0, -3])[:, None] * (torch.arange(12) + 0.5) / 24
        torch.testing.assert_close(result.speed, path.speed + expected)
        torch.testing.assert_close(result.yaw, path.yaw)
        steps = result.trajectory.diff(dim=1, prepend=torch.zeros(5, 1, 2))
        torch.testing.assert_close(steps.norm(dim=-1) * 2, result.speed)

    def test_speed_limit_and_acceleration_bounds(self):
        path, motion, keyframe, commands, recent = inputs(3)
        motion[:, 0] = torch.tensor([6, 12, 0])
        result = refine_cruise(path, motion, keyframe, commands, recent, speed_limit=6.1)
        torch.testing.assert_close(result.speed[0, -1], torch.tensor(6.1))
        torch.testing.assert_close(result.speed[1, :2], torch.tensor([9.5, 7.0]))
        torch.testing.assert_close(result.speed[2, :2], torch.tensor([1.5, 3.0]))
        a = result.speed.diff(dim=1, prepend=motion[:, :1]) * 2
        self.assertTrue(((a >= -5) & (a <= 3)).all())

    def test_straight_heading_ramp_and_stationary_tail(self):
        path, motion, keyframe, commands, recent = inputs(3)
        commands[:2] = ["go_straight", "go_straight"]
        path.yaw[1] = -0.2
        path.speed[2, 4:] = torch.tensor([4, 2, 0, 0, 0, 0, 0, 0])
        path.yaw[2, 6:] = 0.3
        result = refine_cruise(path, motion, keyframe, commands, recent)
        torch.testing.assert_close(result.yaw[:2, :3], path.yaw[:2, :3])
        torch.testing.assert_close(result.yaw[:2, -1], torch.tensor([0.01, -0.1625]))
        self.assertTrue((result.speed[2, 6:] == 0).all())
        self.assertTrue((result.yaw[2, 6:] == result.yaw[2, 5]).all())
        self.assertTrue((result.trajectory[2, 6:] == result.trajectory[2, 5]).all())
