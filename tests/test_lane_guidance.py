"""Offline geometric and integration checks for static map guidance."""

import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from models.lane_guidance import LaneGraph, arc_blend, guide_plan, lengths, load_graph, offsets
from models.speed_adjust import AdjustedPlan


def junction():
    # Two mirrored, smoothly connected exits, preceded by a straight approach.
    x = np.arange(0, 5.01, 0.5)
    approach = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    t = np.linspace(0, 1.5, 48)
    left = np.column_stack((5 + 10 * np.sin(t), 10 * (1 - np.cos(t)), t))
    return {"in": approach, "left": left, "right": left * [1, -1, -1]}


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        self.lines = junction()
        self.links = {"in": ["left", "right"]}
        self.roads = LaneGraph(self.lines, self.links)
        self.path = np.column_stack((np.arange(1.0, 13.0), np.zeros(12)))
        self.origin = np.zeros(3)

    def test_turn_choice_and_rotation(self):
        left = self.roads.guide(self.origin, self.path, "turn_left")
        right = self.roads.guide(self.origin, self.path, "turn_right")
        self.assertGreater(left[-1, 1], 1.0)
        np.testing.assert_allclose(left * [1, -1], right, atol=1.0e-6)
        transformed = {
            key: np.column_stack((20 - line[:, 1], 100 + line[:, 0], line[:, 2] + math.pi / 2))
            for key, line in self.lines.items()
        }
        rotated = LaneGraph(transformed, self.links)
        other = rotated.guide(np.array([20, 100, math.pi / 2]), self.path, "turn_right")
        np.testing.assert_allclose(other, right, atol=1.0e-6)

    def test_fallback_on_gaps_and_reverse_direction(self):
        for pose in (np.array([155.0, 0.0, 0.0]), np.array([0.0, 0.0, math.pi])):
            self.assertIsNone(self.roads.guide(pose, self.path, "turn_left"))
        self.assertIsNone(self.roads.guide(self.origin, 0.1 * self.path, "turn_right"))
        self.assertIsNone(self.roads.guide(self.origin, self.path, "go_straight"))
        shifted = self.lines["left"] + [0, 4, 0]
        disconnected = LaneGraph({"in": self.lines["in"], "left": shifted}, {"in": ["left"]})
        self.assertIsNone(disconnected.guide(self.origin, self.path, "turn_left"))

    def test_no_loop_or_incomplete_path(self):
        cyclic = LaneGraph({"in": self.lines["in"]}, {"in": ["in", "unknown"]})
        self.assertFalse(list(cyclic.paths("in", 0, 50.0)))
        with self.assertRaises(ValueError):
            LaneGraph({"bad": np.zeros((1, 3))}, {})
        with self.assertRaises(ValueError):
            load_graph(Path("."), "unknown")

    def test_distance_per_interval_and_cancellation(self):
        path = self.path.copy()
        path[3] = path[2]
        guide = self.roads.guide(self.origin, self.path, "turn_right")
        for alpha in (0.0, 0.35, 0.75, 0.85, 1.0):
            blended = arc_blend(path, guide, alpha)
            np.testing.assert_allclose(
                lengths(offsets(path)), lengths(offsets(blended)), atol=1.0e-10
            )
        np.testing.assert_allclose(arc_blend(path, -path, 0.5), path)

    def test_mixed_batch_uses_only_eligible_rows(self):
        base = torch.tensor(self.path, dtype=torch.float32).expand(5, -1, -1).clone()
        original = AdjustedPlan(
            base, torch.full((5, 12), 2.0), torch.zeros(5, 12), torch.ones(5, dtype=torch.bool)
        )
        poses = torch.zeros(5, 3)
        poses[-1, 0] = 1000
        commands = ["turn_left", "stop", "go_straight", "turn_right", "follow_lane"]
        loc = ["boston-seaport"] * 5
        with patch("models.lane_guidance.load_graph", return_value=self.roads) as graph:
            plan = guide_plan(original, poses, commands, loc, Path("."))
            self.assertEqual(graph.call_count, 3)
        self.assertIsNotNone(plan.map_active)
        assert plan.map_active is not None
        self.assertEqual(plan.map_active.tolist(), [True, False, False, True, False])
        self.assertGreater(float(plan.yaw[0, -1]), 0.0)
        self.assertLess(float(plan.yaw[3, -1]), 0.0)
        self.assertTrue(torch.equal(base[~plan.map_active], plan.trajectory[~plan.map_active]))
        self.assertTrue(torch.equal(plan.speed, original.speed))
        self.assertTrue(torch.equal(base[:, :, 1], torch.zeros(5, 12)))
        with self.assertRaises(ValueError):
            guide_plan(original, poses, commands, ["wrong"] * 5, Path("."))
        poses[1, 0] = float("nan")
        with self.assertRaises(ValueError):
            guide_plan(original, poses, commands, loc, Path("."))
