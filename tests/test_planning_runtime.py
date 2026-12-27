"""Offline regression tests for repeated planning, input checks and the release benchmark."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from dataset.download_nuscenes_maps import MAP_LOCATIONS, verify_map_expansion
from dataset.instructions import navigation_prompts
from infer import preprocess_views
from models.command_table import CommandTable
from models.language_encoder import LanguageEncoderOutput
from models.planner import configure
from models.tokenizer import HashTokenizer
from scripts import benchmark_release, plan_sequence


class Encoder(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        assert input_ids.shape[0] == 1
        x = input_ids.float().unsqueeze(-1)
        return LanguageEncoderOutput(x, attention_mask.bool(), x.mean(1))


class TableTests(unittest.TestCase):
    def test_all_commands_and_exact_masks(self):
        enc, tok = Encoder().eval(), HashTokenizer()
        prompts = navigation_prompts()
        table = CommandTable.build(enc, tok, prompts, 96, "cpu")
        self.assertEqual(len(table.indices), 10)
        self.assertEqual(len(table.state_dict()), 0)
        for text in prompts:
            row = tok.batch_encode([text], 96)
            a, b = enc(**row), table(**row)
            for field in ("tokens", "mask", "pooled"):
                torch.testing.assert_close(getattr(a, field), getattr(b, field))
            row["attention_mask"][0, -1] = 0
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                table(**row)
        with self.assertRaisesRegex(ValueError, "one observation"):
            table(**tok.batch_encode(prompts[:2], 96))
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            table(**tok.batch_encode(["unknown"], 96))

    def test_no_training_or_ambiguous_truncation(self):
        enc, tok = Encoder(), HashTokenizer()
        with self.assertRaisesRegex(ValueError, "evaluation mode"):
            CommandTable.build(enc, tok, navigation_prompts(), 96, "cpu")
        with self.assertRaisesRegex(ValueError, "distinct"):
            CommandTable.build(enc.eval(), tok, ["a", "b"], 2, "cpu")


class PairedContactTests(unittest.TestCase):
    def test_paired_outcomes_and_time_across_overlapping_windows(self):
        rows = [
            dict(scene=scene, planner=dict(first=p), ref=dict(first=r))
            for scene, p, r in [("a", 0, 0), ("a", 2, 0), ("a", 5, 4), ("b", 0, 1)]
        ]
        pairs = benchmark_release.paired_contacts(rows, tick_seconds=0.1)
        for key in ("plan_only", "reference_only", "both", "neither"):
            self.assertEqual(pairs[key], 1)
        self.assertEqual(pairs["scenes_with_plan_contact"], 1)
        self.assertAlmostEqual(pairs["median_first_plan_contact_s"], 0.35)
        clean = benchmark_release.paired_contacts(rows[:1], tick_seconds=0.1)
        self.assertIsNone(clean["median_first_plan_contact_s"])
        self.assertEqual(clean["scenes_with_plan_contact"], 0)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.requests = self.root / "requests.json"
        self.views = self.root / "views.json"
        self.views.write_text("{}", encoding="utf8")
        self.output = self.root / "plans"
        self.request = {"views": "views.json", "command": "go_straight"}

    def test_invalid_requests_fail_before_loading_model(self):
        cases: tuple[list[dict], ...] = (
            [],
            [{}],
            [dict(self.request, speed_limit_mps=True)],
            [dict(self.request, stop_line_m=-1)],
            [dict(self.request, typo=4)],
        )
        for value in cases:
            self.requests.write_text(json.dumps(value), encoding="utf8")
            with patch.object(plan_sequence, "Planner") as load, self.assertRaises(ValueError):
                plan_sequence.run(self.requests, self.output)
            load.assert_not_called()
            self.assertFalse(self.output.exists())

    def test_one_load_and_no_overwrite(self):
        self.requests.write_text(json.dumps([self.request, self.request]), encoding="utf8")
        with (
            patch.object(plan_sequence, "Planner") as load,
            patch.object(plan_sequence, "run_inference", return_value={"trajectory": []}) as plan,
        ):
            load.return_value.device = torch.device("cpu")
            plan_sequence.run(self.requests, self.output, compact=True)
            self.assertEqual(plan.call_count, 2)
            self.assertEqual(plan.call_args.kwargs["views_path"], self.views.resolve())
            self.assertIs(plan.call_args.kwargs["planner"], load.return_value)
            self.assertTrue((self.output / "summary.json").is_file())
            with self.assertRaises(FileExistsError):
                plan_sequence.run(self.requests, self.output)
            load.assert_called_once()

    def test_failure_identifies_request_and_preserves_previous_plans(self):
        self.requests.write_text(json.dumps([self.request, self.request]), encoding="utf8")
        with (
            patch.object(plan_sequence, "Planner") as load,
            patch.object(
                plan_sequence, "run_inference", side_effect=[{}, ValueError("bad observation")]
            ),
        ):
            load.return_value.device = torch.device("cpu")
            with self.assertRaisesRegex(RuntimeError, "Request 2 failed"):
                plan_sequence.run(self.requests, self.output)
            self.assertTrue((self.output / "000001.json").exists())
            self.assertFalse((self.output / "000002.json").exists())
            self.assertFalse((self.output / "summary.json").exists())

    def test_input_image_and_calibration_checks(self):
        source = Path("examples/carla/views.json").resolve()
        payload = json.loads(source.read_text(encoding="utf8"))
        for item in payload["views"].values():
            item["image_path"] = str(source.parent / item["image_path"])
        front = payload["views"]["CAM_FRONT"]
        front["width"] += 1
        self.views.write_text(json.dumps(payload), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            preprocess_views(self.views, configure())
        front["width"] -= 1
        payload["views"]["CAM_FRONT_LEFT"]["image_path"] = front["image_path"]
        self.views.write_text(json.dumps(payload), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Duplicate camera"):
            preprocess_views(self.views, configure())

    def test_invalid_maps_stop_before_model_or_output_creation(self):
        folder = self.root / "maps" / "expansion"
        folder.mkdir(parents=True)
        arc = dict(
            shape="LSL",
            radius=1,
            segment_length=[0, 1, 0],
            start_pose=[0, 0, 0],
            end_pose=[1, 0, 0],
        )
        data = dict(arcline_path_3={"a": [arc]}, connectivity={"a": {"outgoing": []}})
        for name in MAP_LOCATIONS:
            (folder / (name + ".json")).write_text(json.dumps(data), encoding="utf8")
        self.assertEqual(verify_map_expansion(self.root), [])
        bad = folder / (MAP_LOCATIONS[0] + ".json")
        for value in (
            "{",
            "{}",
            json.dumps(dict(data, connectivity={})),
            json.dumps(data).replace('"radius": 1', '"radius": -1'),
        ):
            bad.write_text(value, encoding="utf8")
            self.assertEqual(len(verify_map_expansion(self.root)), 1)
        c = configure()
        c.data.root = str(self.root)
        with (
            patch.object(benchmark_release, "configure", return_value=c),
            patch.object(benchmark_release, "Planner") as load,
            self.assertRaisesRegex(FileNotFoundError, "Invalid nuScenes map"),
        ):
            benchmark_release.run(self.output, Path("absent.pt"), "cpu", "val")
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_invalid_plan_cannot_count_as_contact_free(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            benchmark_release.score(
                None, {}, torch.full((1, 12, 2), float("nan")), torch.zeros(1, 12)
            )
