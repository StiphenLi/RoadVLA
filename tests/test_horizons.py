"""The benchmark uses the same fully observed examples at all time points."""

import unittest

import torch

from scripts.benchmark_release import full_horizon_report, position_errors_at_seconds


class HorizonTests(unittest.TestCase):
    def test_report_uses_only_complete_observations(self):
        def sample(steps, first, ref, errors):
            return dict(
                position_errors_m=errors,
                planner=dict(first=first, covered=steps),
                ref=dict(first=ref, covered=steps),
            )

        rows = [
            sample(60, 10, 0, [1, 2, 3, 4, 5, 6]),
            sample(60, 11, 60, [3, 2, 1, 3, 2, 1]),
            sample(60, 0, 2, [8, 7, 6, 5, 4, 3]),
            sample(59, 2, 1, None),
        ]
        summary = full_horizon_report(rows, 5)
        self.assertEqual(summary["records"], 3)
        timeline = summary["timeline"]
        self.assertEqual([p["second"] for p in timeline], [1, 2, 3, 4, 5, 6])
        self.assertEqual([p["plan_contacts_by_time"] for p in timeline], [1, 2, 2, 2, 2, 2])
        self.assertEqual([p["ref_contacts_by_time"] for p in timeline], [1, 1, 1, 1, 1, 2])
        self.assertEqual(timeline[0]["mean_error_m"], 4)
        self.assertEqual(timeline[0]["median_error_m"], 3)
        self.assertEqual(full_horizon_report(rows[-1:], 5), {"records": 0, "timeline": []})

    def test_errors_at_whole_seconds(self):
        xy = torch.zeros((2, 12, 2))
        target = torch.zeros_like(xy)
        xy[0, 1::2] = torch.tensor([3.0, 4.0])
        xy[0, 0::2] = 100
        target[1, 1::2, 0] = torch.arange(1, 7)
        errors = position_errors_at_seconds(xy, target)
        self.assertEqual(errors, [[5.0] * 6, [1, 2, 3, 4, 5, 6]])
        with self.assertRaisesRegex(ValueError, "matching"):
            position_errors_at_seconds(xy[:, :6], target)
