"""Physical geometry and six-view integration regressions, using offline fixtures only."""

from __future__ import annotations

import copy
import io
import json
import math
import tarfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from dataset.cameras import NUSCENES_CAMERAS, camera_features
from dataset.download_nuscenes_trainval import _completed_archive, extract_camera_samples
from dataset.obstacles import extract_obstacle_targets, load_obstacle_targets, save_obstacle_sidecar
from models.collision import collision_penalty, collision_statistics, rectangle_separation
from utils.config import LossConfig


class CollisionGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = LossConfig(ego_length_meters=2, ego_width_meters=1,
                                 collision_margin_meters=.5, collision_substeps=5)

    def test_oriented_rectangle_overlap_and_separation(self):
        ego = torch.tensor([0., 0., 0., 4., 1.])
        crossing = torch.tensor([0., 1.5, math.pi / 2, 4., 1.])
        self.assertLess(rectangle_separation(ego, crossing).item(), 0)
        crossing[0] = 10
        self.assertGreater(rectangle_separation(ego, crossing).item(), 0)

    def inputs(self):
        xy = torch.tensor([[[4., 0.], [8., 0.]]], requires_grad=True)
        yaw = torch.zeros(1, 2)
        boxes = torch.tensor([[[[2., .2, 0., 1., 1.]] * 3]])
        valid = torch.ones(1, 1, 3, dtype=torch.bool)
        coverage = torch.ones(1, 3, dtype=torch.bool)
        mask = torch.ones(1, 2, dtype=torch.bool)
        return xy, yaw, boxes, valid, coverage, mask

    def test_between_waypoint_collision_and_finite_nonzero_gradient(self):
        xy, yaw, boxes, valid, coverage, mask = self.inputs()
        loss = collision_penalty(xy, yaw, boxes, valid, coverage, mask, self.config)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(xy.grad).all())
        self.assertGreater(xy.grad.abs().sum().item(), 0)
        metrics = collision_statistics(xy, yaw, boxes, valid, coverage, mask, self.config)
        self.assertEqual(metrics["collision_rate"].item(), 1)

    def test_missing_annotations_are_not_reported_as_zero_collisions(self):
        xy, yaw, boxes, valid, coverage, mask = self.inputs()
        coverage.zero_()
        metrics = collision_statistics(xy, yaw, boxes, valid, coverage, mask, self.config)
        self.assertTrue(torch.isnan(metrics["collision_rate"]).all())
        self.assertEqual(metrics["collision_annotation_coverage"].item(), 0)

    def test_annotated_empty_scene_is_valid_and_masked_boxes_do_not_collide(self):
        xy, yaw, boxes, valid, coverage, mask = self.inputs()
        valid.zero_()
        self.assertEqual(collision_penalty(xy, yaw, boxes, valid, coverage, mask, self.config), 0)
        metrics = collision_statistics(xy, yaw, boxes, valid, coverage, mask, self.config)
        self.assertEqual(metrics["collision_rate"].item(), 0)
        self.assertEqual(metrics["collision_annotation_coverage"].item(), 1)

    def test_future_agent_is_checked_on_its_first_annotated_grid_point(self):
        xy, yaw, boxes, valid, coverage, mask = self.inputs()
        boxes[..., 0] = 4
        valid[..., 0] = False
        metrics = collision_statistics(xy, yaw, boxes, valid, coverage, mask, self.config)
        self.assertEqual(metrics["collision_rate"].item(), 1)


class CameraDataTests(unittest.TestCase):
    def test_calibration_features_and_motion_compensated_time_offset(self):
        features = camera_features({
            "intrinsic": [[100, 0, 50], [0, 100, 25], [0, 0, 1]],
            "ego_from_camera": np.eye(4).tolist(), "width": 100, "height": 50,
            "timestamp_us": 1_020_000,
        }, 1_000_000)
        self.assertEqual(len(features), 22)
        self.assertAlmostEqual(features[-1], .02)
        self.assertEqual(len(NUSCENES_CAMERAS), 6)

    def test_obstacles_are_transformed_to_fixed_reference_and_not_extrapolated(self):
        samples, annotations = {}, {}
        for index in range(3):
            token = str(index)
            samples[token] = {"token": token, "timestamp": index * 500_000,
                              "prev": str(index - 1) if index else "",
                              "next": str(index + 1) if index < 2 else "", "anns": [token]}
            annotations[token] = {
                "translation": [10 + index, 2, 0], "size": [2, 4, 1.5],
                "rotation": [1, 0, 0, 0], "instance_token": "car", "category_name": "vehicle.car",
            }
        fake = SimpleNamespace(get=lambda table, token: (
            samples[token] if table == "sample" else annotations[token]))
        target = extract_obstacle_targets(fake, samples["0"],
                                         {"translation": [10, 0, 0], "rotation": [1, 0, 0, 0]},
                                         0, 3, .5)
        self.assertEqual(target["observation_mask"], [True, True, True, False])
        agent = target["agents"][0]
        self.assertEqual(agent["valid_mask"], [True, True, True, False])
        self.assertEqual(agent["boxes"][1], [1., 2., 0., 4., 2.])

    def test_obstacle_yaw_uses_shortest_arc_without_bridging_annotation_gaps(self):
        from dataset.geometry import yaw_to_quaternion

        samples = [{"token": str(i), "timestamp": i * 500_000, "anns": [str(i)],
                    "prev": str(i - 1) if i else "", "next": str(i + 1) if i < 2 else ""}
                   for i in range(3)]
        annotations = [{"translation": [3, 0, 0], "size": [1, 2, 1],
                        "rotation": yaw_to_quaternion(math.radians(angle)).tolist(),
                        "instance_token": "car"} for angle in (179, -179, -175)]
        fake = SimpleNamespace(get=lambda table, token: (
            samples[int(token)] if table == "sample" else annotations[int(token)]))
        target = extract_obstacle_targets(fake, samples[0],
                                         {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]},
                                         0, 4, .25)
        self.assertAlmostEqual(abs(target["agents"][0]["boxes"][1][2]), math.pi)
        # Deleting the intermediate actor observation must not bridge a 1-second track gap.
        samples[1]["anns"] = []
        target = extract_obstacle_targets(fake, samples[0],
                                         {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]},
                                         0, 4, .25)
        self.assertEqual(target["agents"][0]["valid_mask"], [True, False, False, False, True])


class SurroundIntegrationTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        from test_training_readiness import TrainingReadinessTests

        from dataset.manifest import read_manifest, write_manifest

        self.helper = TrainingReadinessTests()
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        self.config, self.root = self.helper.config, self.helper.root
        self.config.data.cameras = list(NUSCENES_CAMERAS)
        self.config.data.collision_supervision = True
        self.config.training.loss.collision_weight = 1.
        self.config.training.selection_metric = "planning_score"
        views = {}
        for index, name in enumerate(NUSCENES_CAMERAS):
            Image.new("RGB", (32, 32), (20 * index, 30, 200)).save(self.root / f"{name}.png")
            views[name] = {
                "image_path": f"{name}.png", "timestamp_us": 1,
                "intrinsic": [[32, 0, 16], [0, 32, 16], [0, 0, 1]],
                "ego_from_camera": np.eye(4).tolist(), "width": 32, "height": 32,
            }
        obstacles = {
            "coordinate_frame": "ego", "source": "nuscenes_annotations", "interval_seconds": .5,
            "observation_mask": [True] * 3,
            "agents": [{"instance_token": "car", "category": "vehicle.car",
                        "boxes": [[6, .2, 0, 2, 1]] * 3, "valid_mask": [True] * 3}],
        }
        obstacles = save_obstacle_sidecar(obstacles, self.root / "obstacles/fixture.npz", self.root)
        for split in ("train", "val", "test"):
            path = getattr(self.config.data, f"{split}_manifest")
            write_manifest(path, [replace(record, camera_views=views, obstacles=obstacles)
                                  for record in read_manifest(path)])
        torch.set_num_threads(1)

    def test_sidecars_are_lazy_and_checksum_verified(self):
        from dataset.manifest import read_manifest
        from dataset.validation import validate_manifests

        record = read_manifest(self.config.data.train_manifest)[0]
        assert record.obstacles is not None
        self.assertNotIn("agents", record.obstacles)
        target = load_obstacle_targets(dict(record.obstacles), self.config.data.train_manifest,
                                       verify_digest=True)
        self.assertEqual(target["agents"][0]["instance_token"], "car")
        sidecar = self.root / record.obstacles["path"]
        sidecar.write_bytes(sidecar.read_bytes() + b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            validate_manifests(self.config)

    def test_preflight_checks_resolution_against_calibration(self):
        from PIL import Image

        from dataset.validation import validate_manifests

        Image.new("RGB", (24, 32)).save(self.root / "CAM_BACK.png")
        with self.assertRaisesRegex(ValueError, "image dimensions differ"):
            validate_manifests(self.config, check_images=True)

    def test_preflight_rejects_reused_camera_images(self):
        from dataset.manifest import read_manifest, write_manifest
        from dataset.validation import validate_manifests

        path = self.config.data.train_manifest
        rows = read_manifest(path)
        rows[0].camera_views["CAM_BACK"]["image_path"] = "CAM_FRONT.png"
        write_manifest(path, rows)
        with self.assertRaisesRegex(ValueError, "duplicate camera image"):
            validate_manifests(self.config)

    def test_empty_annotated_scene_round_trips_without_pickle(self):
        empty = {"source": "nuscenes_annotations", "coordinate_frame": "ego", "interval_seconds": .5,
                 "observation_mask": [True, True, True], "agents": []}
        reference = save_obstacle_sidecar(empty, self.root / "obstacles/empty.npz", self.root)
        loaded = load_obstacle_targets(reference, self.config.data.train_manifest, verify_digest=True)
        self.assertEqual(loaded["agents"], [])
        self.assertEqual(loaded["observation_mask"], [True, True, True])

    def test_six_views_affect_visual_features_and_geometry_is_required(self):
        from dataset.nuscenes_dataset import build_dataloaders
        from models.registry import build_model_and_tokenizer

        model, tokenizer = build_model_and_tokenizer(self.config)
        batch = next(iter(build_dataloaders(self.config, tokenizer)["train"]))
        self.assertEqual(batch["pixel_values"].shape, (1, 6, 3, 32, 32))
        inputs = {key: batch[key] for key in (
            "pixel_values", "input_ids", "attention_mask", "ego_pose", "ego_state", "camera_geometry")}
        model.eval()
        reference = model(**inputs).auxiliary["vision_pooled"]
        for camera in range(6):
            changed = batch["pixel_values"].clone()
            changed[:, camera] = torch.randn_like(changed[:, camera])
            prediction = model(**{**inputs, "pixel_values": changed})
            self.assertFalse(torch.allclose(reference, prediction.auxiliary["vision_pooled"]))
        with self.assertRaisesRegex(ValueError, "camera_geometry"):
            model(**{**inputs, "camera_geometry": None})

    def test_full_surround_pipeline_exports_no_future_inputs_and_restores_checkpoint(self):
        from dataset.nuscenes_dataset import build_dataloaders
        from dataset.validation import validate_manifests
        from evaluation.evaluator import Evaluator
        from infer import run_inference
        from models.checkpoint import load_checkpoint
        from models.registry import build_model_and_tokenizer
        from scripts.export_inference_sample import export_sample
        from scripts.verify_setup import model_check
        from utils.config import save_config

        self.assertTrue(validate_manifests(self.config, check_images=True))
        self.assertTrue(model_check(self.config).ok)
        trainer = self.helper.trainer()
        result = trainer.fit()
        self.assertIn("val_collision_rate", result)
        self.assertIn("val_planning_score", result)
        checkpoint = self.root / "run/checkpoints/best.pt"
        model, tokenizer = build_model_and_tokenizer(self.config)
        load_checkpoint(checkpoint, model)
        loaders = build_dataloaders(self.config, tokenizer, include_test=True)
        self.config.evaluation.save_visualizations = False
        report = Evaluator(model, loaders["test"], self.config, torch.device("cpu"),
                           output_dir=self.root / "evaluation").run()
        self.assertIn("target_collision_rate", report)
        views_json = self.root / "views.json"
        payload = export_sample(self.config, "test", 0, views_json)
        self.assertNotIn("obstacles", payload)
        self.assertNotIn("trajectory", payload)
        config_file = self.root / "surround.yaml"
        save_config(self.config, config_file)
        prediction = run_inference(config_file, None, "turn_left", checkpoint,
                                   device_name="cpu", views_path=views_json)
        predicted_views, trajectory, command = prediction["views"], prediction["trajectory"], prediction["navigation_command"]
        assert isinstance(predicted_views, dict) and isinstance(trajectory, list) and isinstance(command, dict)
        self.assertEqual(len(predicted_views), 6)
        self.assertEqual(len(trajectory), 2)
        self.assertEqual(command["command_type"], "turn_left")

    def test_preflight_rejects_missing_camera_and_misaligned_obstacle_times(self):
        from dataset.manifest import read_manifest, write_manifest
        from dataset.validation import validate_manifests

        manifest = self.config.data.train_manifest
        records = read_manifest(manifest)
        views = dict(records[0].camera_views)
        views.pop("CAM_BACK")
        write_manifest(manifest, [replace(records[0], camera_views=views)])
        with self.assertRaisesRegex(ValueError, "CAM_BACK"):
            validate_manifests(self.config)
        assert records[0].obstacles is not None
        target = dict(records[0].obstacles)
        target["interval_seconds"] = 1.
        write_manifest(manifest, [replace(records[0], obstacles=target)])
        with self.assertRaisesRegex(ValueError, "obstacle time grid"):
            validate_manifests(self.config)

    def test_legacy_checkpoint_requires_explicit_weight_initialization_for_new_cameras(self):
        from models.checkpoint import load_checkpoint, save_checkpoint
        from models.registry import build_model_and_tokenizer

        legacy_config = copy.deepcopy(self.config)
        legacy_config.data.cameras = []
        legacy, _ = build_model_and_tokenizer(legacy_config)
        checkpoint = self.root / "legacy.pt"
        save_checkpoint(checkpoint, legacy, legacy_config, epoch=0, global_step=0)
        surround, _ = build_model_and_tokenizer(self.config)
        with self.assertRaisesRegex(RuntimeError, "data.cameras"):
            load_checkpoint(checkpoint, surround)
        payload = load_checkpoint(checkpoint, surround, allow_camera_upgrade=True)
        self.assertTrue(payload["incompatible_keys"].missing_keys)
        torch.testing.assert_close(surround.state_dict()["vision_encoder.network.0.weight"],
                                   legacy.state_dict()["vision_encoder.network.0.weight"])

    def test_six_camera_archive_receipt_does_not_accept_an_old_front_only_receipt(self):
        archive = self.root / "all.tgz"
        with tarfile.open(archive, "w:gz") as target:
            for name in NUSCENES_CAMERAS:
                member = tarfile.TarInfo(f"samples/{name}/image.jpg")
                member.size = 3
                target.addfile(member, io.BytesIO(b"abc"))
        extract_camera_samples(archive, self.root, receipt_url="source")
        self.assertFalse(_completed_archive(self.root, archive.name, "source", NUSCENES_CAMERAS))
        extract_camera_samples(archive, self.root, cameras=NUSCENES_CAMERAS, receipt_url="source")
        self.assertTrue(_completed_archive(self.root, archive.name, "source", NUSCENES_CAMERAS))
        receipt = json.loads((self.root / ".roadvla-downloads/all.tgz.json").read_text())
        self.assertEqual(len(receipt["files"]), 6)

    def test_preprocess_builds_oracle_commands_and_all_camera_obstacle_fields(self):
        from dataset.preprocess_nuscenes import (
            NavigationCommandProvider,
            PreprocessOptions,
            process_sample,
        )

        tables: dict[str, dict[str, Any]] = {name: {} for name in ("sample", "sample_data", "ego_pose", "calibrated_sensor", "sample_annotation")}
        for index in range(3):
            sample: dict[str, Any] = {"token": str(index), "timestamp": index * 500_000,
                      "prev": str(index - 1) if index else "",
                      "next": str(index + 1) if index < 2 else "", "data": {}, "anns": [str(index)]}
            tables["sample"][str(index)] = sample
            tables["sample_annotation"][str(index)] = {
                "translation": [10 + index, 2, 0], "size": [2, 4, 1],
                "rotation": [1, 0, 0, 0], "instance_token": "other_car", "category_name": "vehicle.car",
            }
            for camera_index, camera in enumerate(NUSCENES_CAMERAS):
                token = f"{index}_{camera}"
                sample["data"][camera] = token
                tables["sample_data"][token] = {
                    "filename": f"{camera}.png", "timestamp": index * 500_000 + camera_index * 1000,
                    "ego_pose_token": token, "calibrated_sensor_token": camera, "width": 32, "height": 32,
                }
                tables["ego_pose"][token] = {"translation": [index * 2., camera_index * .01, 0],
                                              "rotation": [1, 0, 0, 0]}
                tables["calibrated_sensor"][camera] = {
                    "translation": [0, 0, 1], "rotation": [1, 0, 0, 0],
                    "camera_intrinsic": [[32, 0, 16], [0, 32, 16], [0, 0, 1]],
                }
        fake = SimpleNamespace(get=lambda table, token: tables[table][token])
        provider = NavigationCommandProvider(self.root, None, "trajectory_oracle", 35, 5)
        record = process_sample(fake, tables["sample"]["0"], {"token": "scene"},
                                self.config.data, PreprocessOptions(min_valid_waypoints=2), self.root, provider)
        assert record is not None and record.obstacles is not None
        self.assertEqual(record.navigation_command.command_type, "go_straight")
        self.assertEqual(record.navigation_command.source, "trajectory_oracle")
        self.assertFalse(record.navigation_command.target_independent)
        self.assertEqual(len(record.camera_views), 6)
        self.assertAlmostEqual(record.camera_views["CAM_BACK"]["ego_from_camera"][1][3], .03)
        self.assertEqual(record.obstacles["agents"][0]["boxes"][1], [11., 2., 0., 4., 2.])
        self.assertEqual(record.validate(), [])

    def test_balanced_distributed_sampler_shards_reproducibly(self):
        from dataset.maneuver_sampling import ManeuverBalancedSampler
        from dataset.manifest import read_manifest

        records = read_manifest(self.config.data.train_manifest)
        records = records * 4
        samplers = [ManeuverBalancedSampler(records, 2, rank=rank, world_size=2, seed=123)
                    for rank in range(2)]
        whole = list(ManeuverBalancedSampler(records, 2, seed=123))
        self.assertEqual(list(samplers[0]) + list(samplers[1]), whole)
        self.assertEqual(len(samplers[0]), len(samplers[1]))
        samplers[0].set_epoch(1)
        other = list(ManeuverBalancedSampler(records, 2, seed=124))[:len(samplers[0])]
        self.assertEqual(list(samplers[0]), other)


if __name__ == "__main__":
    unittest.main()
