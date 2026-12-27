import math
import unittest

import torch

from models.progress import choose_progress, front_features
from models.speed_adjust import AdjustedPlan
from models.traffic import plan_for_stop_line, plan_with_traffic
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


class TestStopLine(unittest.TestCase):
    def test_cruise_brake_and_hold(self):
        path = straight()
        stopped, info = plan_for_stop_line(path, 6.0, 16.0, LossConfig())
        self.assertTrue(info["applied"])
        self.assertEqual(info["braking_envelope_mps2"], 2.0)
        self.assertAlmostEqual(stopped.trajectory[0, 0, 0].item(), 3.0)
        self.assertAlmostEqual(
            stopped.trajectory[0, -1, 0].item(), 16 - math.hypot(2.042, 0.925) - 1, places=5
        )
        self.assertTrue((stopped.speed[:, -3:] == 0).all())
        self.assertTrue((stopped.trajectory[:, :, 0].diff() >= 0).all())
        self.assertTrue((stopped.speed.diff() >= -1.00001).all())
        self.assertTrue((stopped.yaw == 0).all())
        self.assertEqual(path.trajectory[0, -1, 0], 36.0)

    def test_tight_stop_and_refusal(self):
        path = straight()
        stopped, info = plan_for_stop_line(path, 6.0, 7.0, LossConfig())
        self.assertGreater(info["braking_envelope_mps2"], 4.0)
        self.assertLessEqual(info["braking_envelope_mps2"], 5.0)
        self.assertEqual(stopped.speed[0, -1], 0.0)
        self.assertAlmostEqual(float(stopped.speed.sum()) / 2, info["max_travel_m"], places=5)
        with self.assertRaisesRegex(ValueError, "too close"):
            plan_for_stop_line(path, 6.0, 6.8, LossConfig())
        with self.assertRaisesRegex(ValueError, "too close"):
            plan_for_stop_line(path, 6.0, 7.0, LossConfig(ego_center_offset_meters=0.8))

    def test_invalid_input(self):
        for bad in [-1.0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                plan_for_stop_line(straight(), 6.0, bad, LossConfig())
            with self.assertRaises(ValueError):
                plan_for_stop_line(straight(), bad, 16.0, LossConfig())
        with self.assertRaises(ValueError):
            plan_for_stop_line(straight(batch=2), 6.0, 16.0, LossConfig())

    def test_no_change_if_distant_or_stationary(self):
        for speed, distance in [(0.0, 4.0), (6.0, 60.0)]:
            path = straight(speed)
            result, info = plan_for_stop_line(path, speed, distance, LossConfig())
            self.assertIs(path, result)
            self.assertFalse(info["applied"])

    def test_curved_route_and_heading_at_rest(self):
        path = straight()
        path.trajectory[0, 2:, 1] = path.trajectory[0, 2:, 0] - 6
        path.trajectory[0, 2:, 0] = 6
        stopped, info = plan_for_stop_line(path, 6.0, 16.0, LossConfig())
        self.assertEqual(float(stopped.trajectory[0, -1, 0]), 6.0)
        self.assertAlmostEqual(
            float(stopped.trajectory[0, -1, 1]), info["max_travel_m"] - 6, places=5
        )
        self.assertAlmostEqual(float(stopped.yaw[0, -1]), math.pi / 2, places=6)
        self.assertEqual(float(stopped.speed[0, -1]), 0.0)

    def test_limit_then_line_then_obstacle(self):
        config = LossConfig()
        limited = straight(4.0)
        stopped, info = plan_for_stop_line(limited, 6.0, 16.0, config)
        self.assertTrue(info["applied"])
        self.assertTrue((stopped.speed <= 4.0).all())
        actor = dict(x=14.0, y=0.0, length=4.0, width=2.0, yaw=0.0, vx=0.0, vy=0.0)
        result, brake = plan_with_traffic(
            stopped, 6.0, dict(timestamp_us=10, actors=[actor]), 10, config
        )
        self.assertGreater(brake, 0)
        self.assertLess(float(result.speed.sum()), float(stopped.speed.sum()))
        self.assertTrue((result.speed <= 4.0).all())
        self.assertEqual(float(result.speed[0, -1]), 0.0)
