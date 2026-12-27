"""Offline tests for matching observations and bootstrapping complete scenes."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from scripts.compare_benchmarks import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.control = Path(temp.name) / "control"
        self.candidate = Path(temp.name) / "candidate"
        self.control.mkdir()
        self.candidate.mkdir()
        self.rows: list[dict[str, Any]] = [
            {
                "id": i,
                "scene": scene,
                "command": "follow_lane",
                "source": "trajectory_oracle",
                "planner": dict(covered=60, first=1, hits=2, ade=1, fde=2, miss=0),
                "ref": dict(covered=60, first=0, hits=0),
            }
            for i, scene in enumerate(["a", "a", "b"])
        ]
        self.save(self.control)

    def save(self, folder, **changes):
        summary = dict(
            profile="surround_collision", split="val", records=3, scenes=2, manifest_sha256="same"
        )
        summary.update(changes)
        (folder / "metrics.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "paired.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8"
        )

    def test_matches_by_id_and_weights_by_observation(self):
        self.rows[2]["command"] = "go_straight"
        self.save(self.control)
        self.rows[2]["planner"].update(first=0, hits=0, ade=4, fde=5, miss=1)
        self.rows.reverse()
        self.save(self.candidate)
        report = compare(self.control, self.candidate)
        self.assertEqual(report["contacts_removed"], 1)
        self.assertEqual(report["contacts_introduced"], 0)
        straight = report["by_command"]["go_straight"]
        self.assertEqual(straight["contacts_removed"], 1)
        self.assertEqual(straight["misses_introduced"], 1)
        self.assertEqual(report["by_command"]["follow_lane"]["misses_introduced"], 0)
        deltas = report["candidate_minus_control"]
        self.assertEqual(deltas["ade_m"]["difference"], 1)
        self.assertEqual(deltas["ade_m"]["ci95"], [0.0, 3.0])
        self.assertAlmostEqual(deltas["score"]["difference"], 1 - 20 / 3)
        self.assertAlmostEqual(deltas["miss"]["difference"], 1 / 3)
        self.assertAlmostEqual(deltas["step_rate"]["difference"], -2 / 180)
        self.assertEqual(report, compare(self.control, self.candidate))
        self.assertEqual(compare(self.candidate, self.control)["contacts_introduced"], 1)

    def test_scene_windows_are_resampled_together(self):
        self.rows[0]["planner"]["ade"] = 0
        self.rows[1]["planner"]["ade"] = 2
        self.save(self.candidate)
        result = compare(self.control, self.candidate)
        self.assertEqual(result["candidate_minus_control"]["ade_m"]["ci95"], [0.0, 0.0])

    def test_rejects_mismatched_inputs(self):
        for field in ("profile", "split", "manifest_sha256"):
            with self.subTest(field=field):
                self.save(self.candidate, **{field: "different"})
                with self.assertRaisesRegex(ValueError, field):
                    compare(self.control, self.candidate)
        self.rows[0]["command"] = "stop"
        self.save(self.candidate)
        with self.assertRaisesRegex(ValueError, "metadata"):
            compare(self.control, self.candidate)
        self.rows[0]["id"] = 1
        self.save(self.candidate)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compare(self.control, self.candidate)
        self.rows.pop(0)
        self.save(self.candidate)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare(self.control, self.candidate)

    def test_first_contact_tick_can_exceed_number_of_covered_ticks(self):
        # Missing earlier annotations do not shift the contact time.
        self.rows[0]["ref"]["covered"] = 56
        self.rows[0]["planner"].update(covered=56, first=57, hits=4)
        self.save(self.control)
        self.save(self.candidate)
        result = compare(self.control, self.candidate)
        self.assertEqual(result["candidate_minus_control"]["step_rate"]["difference"], 0)

    def test_rejects_invalid_contact_data(self):
        self.rows[0]["ref"]["covered"] = 10
        self.save(self.candidate)
        with self.assertRaisesRegex(ValueError, "Reference"):
            compare(self.control, self.candidate)
        self.rows[0]["ref"]["covered"] = 60
        self.rows[1]["planner"]["hits"] = 0
        self.save(self.candidate)
        with self.assertRaisesRegex(ValueError, "Invalid contact"):
            compare(self.control, self.candidate)
