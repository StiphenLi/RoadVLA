import unittest

import torch

from models.progress import choose_progress, front_features
from models.speed_adjust import AdjustedPlan
from models.traffic import plan_with_traffic
from utils.config import LossConfig


def straight(speed=6.0, batch=1):
    velocity = torch.full((batch, 12), speed, dtype=torch.float32)
    zero = torch.zeros_like(velocity)
    points = torch.stack((velocity.cumsum(1) / 2, zero), -1)
    return AdjustedPlan(points, velocity, zero, torch.ones(batch, dtype=torch.bool))


class TestPlanning(unittest.TestCase):
    def choose(self, path, goal, current=6.0, history=True, command="go_straight", limit=None):
        state = torch.tensor([[current, 0.0, 0.0]])
        return choose_progress(
            path, state, [command], [history], torch.full_like(path.speed, goal), speed_limit=limit
        )

    def test_action_selection_and_acceleration_limits(self):
        path = straight()
        cruise = self.choose(path, 6.0)
        accelerate = self.choose(path, 16.0)
        brake = self.choose(path, 0.0)
        self.assertGreater(accelerate.trajectory[0, -1, 0], cruise.trajectory[0, -1, 0])
        self.assertLess(brake.trajectory[0, -1, 0], cruise.trajectory[0, -1, 0])
        for plan in (cruise, accelerate, brake):
            acceleration = 2 * torch.diff(plan.speed, dim=1, prepend=torch.tensor([[6.0]]))
            self.assertTrue(((acceleration >= -5) & (acceleration <= 3)).all())
            self.assertTrue(0 <= int(plan.profile_index[0]) < 5)
            step = plan.trajectory.diff(dim=1, prepend=torch.zeros(1, 1, 2))
            torch.testing.assert_close(step.norm(dim=-1) * 2, plan.speed)

    def test_limit_and_missing_state(self):
        path = straight()
        limited = self.choose(path, 10.0, limit=2.0)
        self.assertEqual(limited.speed[0, 0], 3.5)
        self.assertTrue((limited.speed[:, 1:] <= 2.0).all())
        for bad in (-1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.choose(path, 6.0, limit=bad)
        with self.assertRaises(ValueError):
            self.choose(path, 6.0, history=False, limit=2.0)
        with self.assertRaises(ValueError):
            self.choose(path, 6.0, command="stop", limit=2.0)
        for fallback in [
            self.choose(path, 10.0, history=False),
            self.choose(path, 10.0, command="stop"),
        ]:
            torch.testing.assert_close(fallback.trajectory, path.trajectory)
            self.assertEqual(int(fallback.profile_index[0]), -1)

    def test_front_context(self):
        t = torch.zeros(2, 14, 14, 768)
        t[:, 4:10, 4:10] = 1
        torch.testing.assert_close(front_features(t.flatten(1, 2)), torch.ones(2, 768))
        with self.assertRaises(ValueError):
            front_features(t)

    def traffic(self, **changes):
        actor = dict(x=14.0, y=0.0, length=4.0, width=2.0, yaw=0.0, vx=0.0, vy=0.0)
        actor.update(changes)
        obs = dict(timestamp_us=10, actors=[actor])
        return plan_with_traffic(straight(), 6.0, obs, 10, LossConfig())

    def test_static_and_moving_traffic(self):
        slowed, brake = self.traffic()
        self.assertEqual(brake, 2)
        self.assertAlmostEqual(float(slowed.trajectory[0, -1, 0]), 9.0)
        self.assertEqual(float(slowed.speed[0, -1]), 0.0)
        clear, brake = self.traffic(vx=6.0)
        self.assertEqual(brake, 0)
        torch.testing.assert_close(clear.trajectory, straight().trajectory)
        crossing, brake = self.traffic(x=12.0, y=-8.0, vy=4.0)
        self.assertGreater(brake, 0)
        self.assertLess(float(crossing.trajectory[0, -1, 0]), 36.0)

    def test_no_clear_plan(self):
        with self.assertRaisesRegex(ValueError, "No tested"):
            self.traffic(x=5.0)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.traffic(x=2.0)

    def test_reject_stale_invalid_and_future_inputs(self):
        with self.assertRaisesRegex(ValueError, "timestamp"):
            plan_with_traffic(straight(), 6.0, dict(timestamp_us=9, actors=[]), 10, LossConfig())
        cases: list[dict[str, object]] = [dict(future=[]), dict(vx=float("nan")), dict(width=-1.0)]
        for changes in cases:
            with self.assertRaises(ValueError):
                self.traffic(**changes)
