import unittest

import numpy as np
import torch

from models.speed_adjust import adjust_speed


class TestAdjust(unittest.TestCase):
    def setUp(self):
        self.xy = torch.zeros(4, 12, 2)
        self.xy[:, :, 0] = torch.arange(1, 13).float()
        self.speed = torch.full((4, 12), 2.0)
        self.yaw = torch.zeros_like(self.speed)

    def call(self, cur=(2.0, 4.0, 0.0, 1.0), flags=(True, True, True, False)):
        return adjust_speed(self.xy, self.yaw, self.speed, cur, flags)

    def test_weights(self):
        y = self.call()
        self.assertEqual(y.active.tolist(), [True, True, False, False])
        self.assertEqual(y.speed[1, 0], 3.0)
        self.assertAlmostEqual(float(y.speed[1, 1]), 2.0 + np.exp(-0.5), places=5)
        self.assertTrue(torch.equal(y.trajectory[[0, 2, 3]], self.xy[[0, 2, 3]]))

    def test_bad_sensor(self):
        y = self.call((float("nan"), float("inf"), -1.0, 1.0))
        self.assertFalse(y.active.any())
        self.assertTrue(torch.equal(y.trajectory, self.xy))

    def test_stop(self):
        self.xy.zero_()
        self.speed.zero_()
        self.yaw.fill_(2.0)
        y = self.call()
        self.assertFalse(y.active.any())
        self.assertEqual(float(y.trajectory.abs().max()), 0.0)
        self.assertEqual(float(y.yaw.abs().max()), 0.0)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.call(flags=(True, True))
        self.xy[0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            self.call()

    def test_no_small_step_amplification(self):
        self.xy[1, 1] = self.xy[1, 0] + 0.001
        self.speed[1, 1] = 0.0028284
        y = self.call()
        self.assertLess(
            float(torch.linalg.vector_norm(y.trajectory[1, 1] - y.trajectory[1, 0])), 0.002
        )

    def test_comparison(self):
        g = torch.Generator().manual_seed(42)
        d = torch.rand((200, 12, 2), generator=g) * 2.0 - 1.0
        xy = d.cumsum(1)
        vel = d.norm(dim=-1) * 2
        speed = torch.rand((200,), generator=g) * 8
        theta = torch.atan2(d[:, :, 1], d[:, :, 0])
        before = xy.clone()
        resp = adjust_speed(xy, theta, vel, speed, [True] * len(d))
        self.assertTrue(torch.equal(xy, before))
        actual = torch.diff(resp.trajectory, dim=1, prepend=torch.zeros_like(xy[:, :1]))
        torch.testing.assert_close(actual.norm(dim=-1) * 2, resp.speed, atol=1.0e-5, rtol=1.0e-5)

    def test_heading_hold(self):
        self.yaw.fill_(0.52)
        self.speed[:, 0] = 0
        self.speed[:, 2:4] = 0.01
        output = self.call()
        self.assertTrue(torch.equal(output.yaw[:, 0], torch.zeros(4)))
        torch.testing.assert_close(output.yaw[:, 2:4], self.yaw[:, 1:3])


class TestExample(unittest.TestCase):
    def test_geometry(self):
        from dataset.cameras import NUSCENES_CAMERAS, camera_features
        from scripts.carla_demo import RIG, calibration

        self.assertEqual(set(RIG), set(NUSCENES_CAMERAS))
        view = calibration(np.eye(4), np.eye(4), 800, 450, 90)
        self.assertEqual(len(camera_features(dict(timestamp_us=0, **view), 0)), 22)
        rotation = np.array(view["ego_from_camera"])[:3, :3]
        np.testing.assert_array_equal(rotation[:, 2], [1, 0, 0])
        np.testing.assert_array_equal(rotation[:, 0], [0, -1, 0])

    def test_release_roundtrip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from models.release import export_release, read_release
        from models.revisions import REVISIONS
        from utils.config import load_config

        self.assertEqual(len(REVISIONS), 2)
        from typing import Any

        network: Any = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 2))
        network[0].requires_grad_(False)
        network.experiment_config = load_config("configs/surround.yaml")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "weights.safetensors"
            export_release(network, path, epoch=9, global_step=26720)
            expected = network[1].weight.detach().clone()
            with torch.no_grad():
                network[1].weight.zero_()
            self.assertTrue(torch.equal(read_release(path, network)["model"]["1.weight"], expected))
            with torch.no_grad():
                network[0].weight.zero_()
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                read_release(path, network)

    def test_example_observation(self):
        import json
        from pathlib import Path

        from PIL import Image

        from dataset.cameras import NUSCENES_CAMERAS, camera_features

        folder = Path("examples/carla")
        sample = json.loads((folder / "views.json").read_text(encoding="utf-8"))
        result = json.loads((folder / "prediction.json").read_text(encoding="utf-8"))
        self.assertEqual(set(sample["views"]), set(NUSCENES_CAMERAS))
        for name, view in sample["views"].items():
            self.assertEqual(view["image_path"], result["views"][name])
            features = camera_features(view, sample["reference_timestamp_us"])
            self.assertLess(abs(features[-1]), 0.00001)
            with Image.open(folder / view["image_path"]) as image:
                self.assertEqual(image.size, (view["width"], view["height"]))
                image.verify()
        self.assertEqual(
            [p["time"] for p in result["trajectory"]], [(i + 1) * 0.5 for i in range(12)]
        )

    def test_public_metrics(self):
        import json
        from pathlib import Path

        from scripts.download_published_checkpoint import NAME, SHA256

        metrics = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["sha256"], SHA256)
        self.assertEqual(metrics["checkpoint"], Path(NAME).name)
        for split in ["validation", "test"]:
            section = metrics[split]
            for name in ["raw", "held", "speed"]:
                row = section[name]
                self.assertAlmostEqual(row["contacts"] / section["records"], row["rate"])
                self.assertAlmostEqual(row["ade"] + 20 * row["rate"], row["score"], places=5)
        groups = list(metrics["test"]["speed_by_command"].values())
        self.assertEqual(sum(g["records"] for g in groups), metrics["test"]["records"])
        self.assertEqual(sum(g["contacts"] for g in groups), metrics["test"]["speed"]["contacts"])
