import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from dataset.recent_motion import _records, lookup_motion, motion_index
from models.motion_prior import MotionPrior, _motion_state, refine_plan
from models.speed_adjust import AdjustedPlan


class TestRecentMotion(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "v1.0-trainval"
        self.source.mkdir()
        self.records = []
        self.poses = []
        for i in range(10):
            key = i in (0, 2, 8)
            name = "samples" if key else "sweeps"
            stamp = i * 100_000
            self.records.append(
                dict(
                    filename=f"{name}/CAM_FRONT/{i}.jpg",
                    token=str(i),
                    prev=str(i - 1) if i else "",
                    ego_pose_token=str(i),
                    timestamp=stamp,
                    is_key_frame=key,
                    sample_token=f"s{i}",
                )
            )
            yaw = math.pi + (i - 7) * 0.02
            x = i * 0.1 if i <= 6 else 0.6 + (i - 6) * 0.2
            self.poses.append(
                dict(
                    token=str(i),
                    timestamp=stamp,
                    translation=[x, 0, 0],
                    rotation=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
                )
            )

    def index(self):
        for table, data in [("sample_data", self.records), ("ego_pose", self.poses)]:
            (self.source / (table + ".json")).write_text(json.dumps(data), encoding="utf8")
        return motion_index(self.root)

    def test_past_only_and_heading_wrap(self):
        index = self.index()
        self.assertIsNone(lookup_motion(index, "s0", 0))
        self.assertNotIn("acceleration_mps2", lookup_motion(index, "s2", 200_000))
        state = lookup_motion(index, "s8", 800_000)
        self.assertAlmostEqual(state["speed_mps"], 2.0)
        self.assertAlmostEqual(state["acceleration_mps2"], 2.5)
        self.assertAlmostEqual(state["yaw_rate_rps"], 0.2)
        self.poses[9]["translation"] = [1000, 10, 2]
        self.records.reverse()
        self.assertEqual(self.index(), index)
        with self.assertRaises(ValueError):
            lookup_motion(index, "s8", 900_000)

    def test_gap_does_not_bridge_missing_or_future_poses(self):
        for timestamp in (500_000, 800_000, 900_000):
            self.poses[7]["timestamp"] = timestamp
            self.assertIsNone(lookup_motion(self.index(), "s8", 800_000))
        self.poses[8]["timestamp"] = 1
        with self.assertRaises(ValueError):
            self.index()

    def test_stream_boundaries_and_truncation(self):
        path = self.source / "table.json"
        path.write_text("[" + " " * (1024**2 - 6) + '{"n": 1}, {"n": 2}]', encoding="utf8")
        self.assertEqual(list(_records(path)), [{"n": 1}, {"n": 2}])
        for invalid in ('[{"n":', "[{},]", "[{}{}]", "{}", "[{}", "[]x"):
            path.write_text(invalid, encoding="utf8")
            with self.assertRaises(ValueError):
                list(_records(path))

    def test_motion_fallback_and_validation(self):
        ego = torch.tensor([[5.0, -1.0, 0.5]] * 3)
        row = {"speed_mps": 4.0, "yaw_rate_rps": 0.25}
        state = _motion_state(ego, [False, True, True], [row, row, None])
        torch.testing.assert_close(state[[0, 2]], ego[[0, 2]])
        torch.testing.assert_close(state[1], torch.tensor([4.0, -1.0, 0.25]))
        for bad in (
            {},
            dict(row, speed_mps=-1),
            dict(row, yaw_rate_rps=float("inf")),
            dict(row, acceleration_mps2=float("nan")),
            dict(row, speed_mps=True),
        ):
            with self.assertRaises(ValueError):
                _motion_state(ego, [True] * 3, [row, row, bad])

    def test_stops_do_not_reverse(self):
        visual = torch.zeros(4, 12, 2)
        visual[..., 0] = -torch.arange(1, 13)
        visual[..., 1] = 0.5
        visual[3, 1, 0] = 0.25
        metadata = torch.ones(4, 12)
        pred = AdjustedPlan(visual, metadata, metadata, torch.zeros(4, dtype=torch.bool))
        state = torch.tensor([[1.0, 0.0, 0.0], [2.0, -2.0, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 0.0]])
        recent = [{"speed_mps": 2.0, "yaw_rate_rps": 0.0}, None, None, None]
        out = refine_plan(
            pred, MotionPrior(), state, ["stop"] * 4, [True, True, True, False], recent
        )
        self.assertTrue(torch.all(out.trajectory[..., 0].diff(dim=1) >= 0))
        self.assertTrue(torch.all(out.trajectory[..., 1] == 0))
        self.assertTrue(torch.all(out.yaw == 0))
        self.assertTrue(torch.all(out.speed[:3].diff(dim=1) <= 0))
        torch.testing.assert_close(out.trajectory[:, -1, 0], torch.tensor([2.0, 1.0, 0.0, 0.25]))
        torch.testing.assert_close(out.speed[:, -1], torch.zeros(4))
