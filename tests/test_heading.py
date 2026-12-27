import math
import unittest

import torch

from dataset.recent_motion import _measure
from models.heading import align_heading
from models.speed_adjust import AdjustedPlan


def route(angles, speeds=None):
    speeds = torch.full_like(angles, 6.0) if speeds is None else speeds
    delta = torch.stack((angles.cos(), angles.sin()), dim=-1) * speeds[..., None] * 0.5
    use = torch.ones(len(angles), dtype=torch.bool)
    return AdjustedPlan(delta.cumsum(1), speeds, angles, use, use, use.long())


class HeadingTests(unittest.TestCase):
    def test_chord_corrects_for_turn_and_wrap(self):
        # Constant-radius turn crossing the yaw discontinuity.
        links = {i: (i, i - 1) for i in range(1, 6)}
        poses = {}
        for i in links:
            t = 3 + i * 0.05
            yaw = math.remainder(t, 2 * math.pi)
            poses[i] = (100_000 * i, 10 * math.sin(t), -10 * math.cos(t), yaw)
        self.assertAlmostEqual(_measure(5, links, poses)["course_offset_rad"], 0)
        self.assertNotIn("course_offset_rad", _measure(4, links, poses))
        poses[2] = (100_000, 0, 0, 0)
        self.assertNotIn("course_offset_rad", _measure(5, links, poses))

    def test_course_blend_preserves_distances_and_flags(self):
        plan = route(torch.full((3, 12), 0.18))
        plan.profile_index[1:] = -1
        state = torch.tensor([[6.0, 0.0, 0.04]] * 3)
        result = align_heading(
            plan,
            state,
            ["go_straight", "stop", "turn_left"],
            [{"course_offset_rad": 0.01}, None, None],
        )
        self.assertLess(float(result.yaw[0, 0]), 0.03)
        self.assertGreater(float(result.yaw[0, 0]), 0.02)
        torch.testing.assert_close(result.yaw[0, -1], plan.yaw[0, -1])
        self.assertTrue(torch.equal(result.trajectory[1:], plan.trajectory[1:]))
        self.assertTrue(torch.equal(result.yaw[1:], plan.yaw[1:]))
        moves = result.trajectory.diff(dim=1, prepend=torch.zeros(3, 1, 2))
        torch.testing.assert_close(2 * moves.norm(dim=-1), plan.speed)
        self.assertIs(result.map_active, plan.map_active)
        self.assertIs(result.profile_index, plan.profile_index)

    def test_smoothing_crosses_pi_and_holds_last_heading(self):
        angles = torch.tensor([[0.0, 0.2, 0.5, 1.5, 2.8, 3.1, -3.1, -3.0, -3.0, -3.0, -3.0, -3.0]])
        speeds = torch.tensor([[6.0] * 8 + [0.0] * 4])
        result = align_heading(
            route(angles, speeds), torch.tensor([[6.0, 0.0, 0.0]]), ["turn_left"]
        )
        self.assertTrue((result.yaw[0, 5:7].abs() > 3).all())
        self.assertTrue((result.yaw[0, 8:] == result.yaw[0, 7]).all())
        self.assertTrue((result.trajectory[0, 8:] == result.trajectory[0, 7]).all())

    def test_unreliable_course_at_low_speed(self):
        plan = route(torch.zeros(1, 12))
        state = torch.tensor([[0.3, 0.0, 0.0]])
        a = align_heading(plan, state, ["follow_lane"], [{"course_offset_rad": 1.0}])
        b = align_heading(plan, state, ["follow_lane"])
        self.assertTrue(torch.equal(a.trajectory, b.trajectory))
        for bad in (float("inf"), float("nan"), True, 4.0):
            with self.assertRaisesRegex(ValueError, "course offset"):
                align_heading(plan, state, ["follow_lane"], [{"course_offset_rad": bad}])
