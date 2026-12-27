"""Offline geometry, deceleration and release checks on synthetic actor tracks."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from infer import run_inference
from models.collision import sampled_collision_geometry
from models.speed_adjust import AdjustedPlan
from models.swept import blocked_intervals
from models.traffic import parse_tracks, traffic_decision
from scripts.plan_sequence import read_requests
from utils.config import LossConfig


def route(speed=6.0):
    v = torch.full((1, 12), float(speed))
    z = torch.zeros_like(v)
    return AdjustedPlan(torch.stack((v.cumsum(1) / 2, z), dim=-1), v, z, torch.tensor([True]))


def actor(x=12.0, y=-8.0, vy=4.0, length=4.0, width=2.0):
    return dict(x=x, y=y, yaw=0.0, length=length, width=width, vx=0.0, vy=vy)


def decide(path, *actors, resume=True):
    tracks = parse_tracks({"timestamp_us": 1, "actors": list(actors)}, 1)
    return traffic_decision(
        path, float(path.speed[0, 0]), tracks,
        LossConfig(), resume_after_yield=resume,
    )


class IntervalTests(unittest.TestCase):
    def test_short_crossing_between_benchmark_samples(self):
        path = route(18)
        crossing = actor(29.7, -49.5, 30, 0.4, 0.4)
        tracks = torch.tensor([list(crossing.values())])
        # Exact contact at 1.65 s between two clear 100 ms samples.
        boxes = tracks[:, None, :5].expand(1, 13, 5).clone()
        boxes[:, :, :2] += tracks[:, None, 5:] * (torch.arange(13) * 0.5)[None, :, None]
        valid = torch.ones(1, 13, dtype=torch.bool)
        gap, _, _ = sampled_collision_geometry(
            path.trajectory, path.yaw, boxes[None], valid[:, None], valid, valid[:, 1:],
            LossConfig(collision_substeps=5),
        )
        self.assertTrue((gap > 0).all())
        mask = blocked_intervals(path.trajectory, path.yaw, tracks, LossConfig())
        self.assertEqual(mask.nonzero().tolist(), [[0, 3]])
        slowed, info = decide(path, crossing, resume=False)
        self.assertGreater(info["braking_profile_mps2"], 0)
        self.assertFalse(blocked_intervals(slowed.trajectory, slowed.yaw, tracks, LossConfig()).any())

    def test_rotation_about_offset_origin_and_shortest_angle(self):
        path = route(0)
        path.yaw[:, :] = math.pi / 2
        config = LossConfig(ego_length_meters=2, ego_width_meters=1, ego_center_offset_meters=1)
        tracks = torch.tensor([[1.3, 1.3, 0, 0.1, 0.1, 0, 0]])
        mask = blocked_intervals(path.trajectory, path.yaw, tracks, config)
        self.assertEqual(mask.nonzero().tolist(), [[0, 0]])
        path.yaw[0, 0] = math.pi - 0.01
        path.yaw[0, 1:] = -math.pi + 0.01
        tracks[0, :2] = torch.tensor([0.0, 1.6])
        mask = blocked_intervals(path.trajectory, path.yaw, tracks, config)
        self.assertEqual(mask.nonzero().tolist(), [[0, 0]])

    def test_grazing_contact_and_close_parallel_motion(self):
        path = route(6)
        config = LossConfig(ego_width_meters=2)
        tracks = torch.tensor([[0.0, 2.0, 0, 4, 2, 6, 0]])
        self.assertTrue(blocked_intervals(path.trajectory, path.yaw, tracks, config).all())
        tracks[0, 1] += 0.01
        self.assertFalse(blocked_intervals(path.trajectory, path.yaw, tracks, config).any())
        self.assertTrue(blocked_intervals(path.trajectory, path.yaw, tracks, config, margin=0.5).all())

    def test_reject_nonfinite_geometry(self):
        path = route()
        path.yaw[0, -1] = math.nan
        with self.assertRaises(ValueError):
            decide(path, actor())


class YieldTests(unittest.TestCase):
    def test_carla_sequence_matches_published_recovery(self):
        root = Path("examples/carla")
        requests = read_requests(root / "requests.json")
        brake, recover = requests[5:7]
        self.assertEqual({**brake, "resume_after_yield": True}, recover)
        views = json.loads(recover["views"].read_text(encoding="utf-8"))
        tracks = parse_tracks(
            json.loads(recover["tracks"].read_text(encoding="utf-8")), views["reference_timestamp_us"]
        )
        reference = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        expected = json.loads((root / "yield.json").read_text(encoding="utf-8"))

        def tensor(plan):
            return torch.tensor([[
                [p["x"], p["y"], p["speed"], p["yaw"]] for p in plan["trajectory"]
            ]])

        points = tensor(reference)
        path = AdjustedPlan(points[..., :2], points[..., 2], points[..., 3], torch.tensor([True]))
        result, info = traffic_decision(
            path, views["ego_state"]["speed_mps"], tracks, LossConfig(), resume_after_yield=True
        )
        self.assertEqual(info, expected["traffic_check"])
        actual = torch.cat((result.trajectory, result.speed[..., None], result.yaw[..., None]), -1)
        torch.testing.assert_close(actual, tensor(expected), atol=1e-5, rtol=1e-5)
        self.assertAlmostEqual(float(result.speed.sum() / 2), 20.45, places=2)
        self.assertFalse(
            blocked_intervals(result.trajectory, result.yaw, tracks, LossConfig(), margin=0.5).any()
        )

    def test_recovery_after_crossing_and_cap(self):
        braking, _ = decide(route(), actor(), resume=False)
        result, info = decide(route(), actor())
        self.assertEqual(info["resume_after_s"], 2.5)
        torch.testing.assert_close(result.trajectory[:, :5], braking.trajectory[:, :5])
        self.assertAlmostEqual(float(result.trajectory[0, -1, 0]), 19.5)
        self.assertLessEqual(float(result.speed.max()), 6.0)
        acceleration = result.speed.diff(dim=1, prepend=torch.tensor([[6.0]])) * 2
        self.assertLessEqual(float(acceleration.max()), 2.0)
        self.assertGreaterEqual(float(acceleration.min()), -5.0)

    def test_second_obstacle_prevents_recovery(self):
        fixed = actor(11, 0, 0)
        braking, _ = decide(route(), actor(), fixed, resume=False)
        plan, info = decide(route(), actor(), fixed)
        self.assertIsNone(info["resume_after_s"])
        torch.testing.assert_close(plan.trajectory, braking.trajectory)

    def test_stationary_obstacle_and_clear_route(self):
        for obstacle in (actor(14, 0, 0), actor(80, 4, 1)):
            base, _ = decide(route(), obstacle, resume=False)
            result, info = decide(route(), obstacle)
            self.assertIsNone(info["resume_after_s"])
            torch.testing.assert_close(result.trajectory, base.trajectory)

    def test_distant_motion_cannot_authorize_resuming_toward_a_barrier(self):
        base, _ = decide(route(), actor(32, 0, 0), resume=False)
        plan, info = decide(route(), actor(32, 0, 0), actor(80, 4, 1))
        self.assertIsNone(info["resume_after_s"])
        torch.testing.assert_close(plan.trajectory, base.trajectory)

    def test_invalid_calibration_or_timestamp(self):
        from dataset.cameras import camera_features

        payload = json.loads(Path("examples/carla/views.json").read_text(encoding="utf-8"))
        view = payload["views"]["CAM_FRONT"]
        with self.assertRaisesRegex(ValueError, "integer"):
            camera_features(dict(view, timestamp_us=5.2), payload["reference_timestamp_us"])
        view["intrinsic"][2] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, "intrinsic"):
            camera_features(view, payload["reference_timestamp_us"])

    def test_conflicting_requests_fail_before_model_load(self):
        views = Path("examples/carla/views.json").resolve()
        tracks = views.parent / "crossing.json"
        with tempfile.TemporaryDirectory() as temp, patch("infer.build_model_and_tokenizer") as load:
            path = Path(temp) / "request.json"
            for command, file, line in [
                ("stop", tracks, None), ("turn_right", None, None), ("turn_right", tracks, 20),
            ]:
                with self.assertRaisesRegex(ValueError, "Resuming"):
                    run_inference("configs/surround.yaml", None, command, "unused",
                                  views_path=views, tracks_path=file, stop_line_m=line,
                                  resume_after_yield=True)
                row = dict(views=str(views), command=command, resume_after_yield=True)
                if file:
                    row["tracks"] = str(file)
                if line:
                    row["stop_line_m"] = line
                path.write_text(json.dumps([row]), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "resume_after_yield"):
                    read_requests(path)
            payload = json.loads(views.read_text(encoding="utf-8"))
            del payload["ego_state"]["speed_mps"]
            path.write_text(json.dumps(payload), encoding="utf-8-sig")
            with self.assertRaisesRegex(ValueError, "explicit speed"):
                run_inference("configs/surround.yaml", None, "go_straight", "unused",
                              views_path=path, tracks_path=tracks)
            load.assert_not_called()
