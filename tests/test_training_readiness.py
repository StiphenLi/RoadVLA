"""Small offline integration checks; never download nuScenes or pretrained weights."""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from dataset.download_nuscenes_mini import download_with_resume
from dataset.download_nuscenes_trainval import _completed_archive, extract_cam_front
from dataset.download_nuscenes_trainval import main as download_trainval
from dataset.manifest import write_manifest
from dataset.nuscenes_dataset import build_dataloaders
from dataset.schema import EgoState, FrameRecord, NavigationCommand, TrajectoryTarget, Waypoint
from dataset.validation import validate_manifests
from evaluation.evaluator import Evaluator
from infer import run_inference
from models.registry import build_model_and_tokenizer
from scripts.verify_setup import model_check
from training.distributed import DistributedContext
from training.engine import Trainer
from training.optimizer import build_optimizer, build_scheduler
from utils.config import ExperimentConfig, save_config


class TrainingReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = ExperimentConfig()
        config = self.config
        config.project.output_dir = str(self.root / "run")
        config.project.device = "cpu"
        config.data.root = str(self.root)
        config.data.num_workers = 0
        config.data.pin_memory = False
        config.data.batch_size = 1
        config.data.image_size = 32
        config.data.num_waypoints = 2
        config.data.horizon_seconds = 1.0
        config.data.augmentation.enabled = False
        config.model.vision.backend = "tiny"
        config.model.vision.output_dim = 32
        config.model.language.backend = "tiny"
        config.model.language.output_dim = 32
        config.model.fusion.hidden_dim = 32
        config.model.fusion.num_heads = 4
        config.model.fusion.num_layers = 1
        config.model.fusion.num_latents = 4
        config.model.action_head.hidden_dim = 32
        config.model.action_head.num_heads = 4
        config.model.action_head.num_layers = 1
        config.model.action_head.num_waypoints = 2
        config.training.epochs = 1
        config.training.gradient_accumulation_steps = 2
        config.training.warmup_steps = 0
        Image.new("RGB", (32, 32), color="blue").save(self.root / "frame.png")
        self.record = FrameRecord(
            id="frame", image_path="frame.png", instruction="go straight",
            navigation_command=NavigationCommand("go_straight", "go straight", "external", "test"),
            trajectory=TrajectoryTarget((Waypoint(.5, 1., 0., speed=2.),
                                         Waypoint(1., 2., 0., speed=2.)), (True, True)),
            timestamp_us=1, scene_token="scene", sample_token="sample",
            ego_state=EgoState((0., 0., 0.), (1., 0., 0., 0.), 2.),
        )
        for split in ("train", "val", "test"):
            path = self.root / f"{split}.jsonl"
            setattr(config.data, f"{split}_manifest", str(path))
            records = [replace(self.record, id=f"{split}-{index}", scene_token=f"scene-{split}",
                               sample_token=f"sample-{split}-{index}", split=split)
                       for index in range(3 if split == "train" else 1)]
            write_manifest(path, records)

    def test_preflight_decodes_images_and_detects_leakage(self):
        summary = validate_manifests(self.config, check_images=True)
        self.assertEqual(summary["train"]["records"], 3)
        write_manifest(self.config.data.val_manifest, [replace(
            self.record, id="val", scene_token="scene-train", split="val")])
        with self.assertRaisesRegex(ValueError, "data leakage"):
            validate_manifests(self.config)

    def test_preflight_rejects_wrong_time_grid(self):
        self.config.data.waypoint_interval = 1.
        with self.assertRaisesRegex(ValueError, "timestamps"):
            validate_manifests(self.config)

    def test_preflight_counts_commands_actually_supplied_by_oracle_profile(self):
        stationary = replace(self.record, id="stopped", scene_token="scene-train",
                             trajectory=TrajectoryTarget((Waypoint(.5, 0., 0.),
                                                          Waypoint(1., 0., 0.)), (True, True)))
        write_manifest(self.config.data.train_manifest, [stationary])
        self.assertEqual(validate_manifests(self.config)["train"]["commands"], {"go_straight": 1})
        self.config.data.use_trajectory_oracle_commands = True
        self.assertEqual(validate_manifests(self.config)["train"]["commands"], {"stop": 1})

    def test_preflight_rejects_corrupt_images(self):
        (self.root / "frame.png").write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "unreadable image"):
            validate_manifests(self.config, check_images=True)

    def test_preflight_rejects_partial_trainval_corpus(self):
        self.config.data.version = "v1.0-trainval"
        metadata = self.root / "v1.0-trainval"
        metadata.mkdir()
        (metadata / "scene.json").write_text(json.dumps([
            {"token": "scene-train"}, {"token": "scene-val"}, {"token": "scene-test"},
        ]))
        with self.assertRaisesRegex(ValueError, "expected 850"):
            validate_manifests(self.config, require_full_corpus=True)

    def test_archive_receipt_survives_archive_removal_but_detects_missing_image(self):
        archive = self.root / "part.tgz"
        with tarfile.open(archive, "w:gz") as target:
            for name in ("samples/CAM_FRONT/1.jpg", "samples/CAM_BACK/2.jpg"):
                member = tarfile.TarInfo(name)
                member.size = 3
                target.addfile(member, io.BytesIO(b"abc"))
        self.assertEqual(extract_cam_front(archive, self.root, receipt_url="source"), 1)
        archive.unlink()
        self.assertTrue(_completed_archive(self.root, "part.tgz", "source"))
        self.assertFalse((self.root / "samples/CAM_BACK/2.jpg").exists())
        self.assertFalse(_completed_archive(self.root, "part.tgz", "other-source"))
        (self.root / "samples/CAM_FRONT/1.jpg").unlink()
        self.assertFalse(_completed_archive(self.root, "part.tgz", "source"))

    def test_interrupted_download_skips_completed_archives_on_restart(self):
        root = self.root / "corpus"
        archives = self.root / "archives"
        expected = [Path(f"samples/CAM_FRONT/{name}.jpg") for name in ("a", "b")]
        fail_second = True

        def fetch(url, archive, *args):
            if archive.name == "b.tgz" and fail_second:
                raise ConnectionError("interrupted")
            name = f"samples/CAM_FRONT/{archive.stem}.jpg"
            with tarfile.open(archive, "w:gz") as target:
                member = tarfile.TarInfo(name)
                member.size = 3
                target.addfile(member, io.BytesIO(b"abc"))

        def verify(*args):
            available = sum((root / path).is_file() for path in expected)
            return ([] if available == 2 else ["incomplete"], 2, available)

        arguments = ["--root", str(root), "--archive-dir", str(archives)]
        module = "dataset.download_nuscenes_trainval"
        with (
            patch(f"{module}.BLOB_ARCHIVES", ("a.tgz", "b.tgz")),
            patch(f"{module}.verify_metadata", return_value=[]),
            patch(f"{module}.expected_cam_front_files", return_value=expected),
            patch(f"{module}.verify_dataset", side_effect=verify),
            patch(f"{module}._download_archive", side_effect=fetch) as mocked,
        ):
            with self.assertRaises(ConnectionError):
                download_trainval(arguments)
            self.assertFalse((archives / "a.tgz").exists())
            fail_second = False
            mocked.reset_mock()
            self.assertEqual(download_trainval(arguments), 0)
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(mocked.call_args.args[1].name, "b.tgz")
            mocked.reset_mock()
            self.assertEqual(download_trainval(arguments), 0)
            mocked.assert_not_called()

    def test_truncated_http_download_is_not_promoted_to_complete(self):
        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": "10"}

        destination = self.root / "truncated.tgz"
        with (
            patch("urllib.request.urlopen", return_value=Response(b"abc")),
            self.assertRaisesRegex(RuntimeError, "Incomplete download"),
        ):
            download_with_resume("https://example.invalid/file", destination, retries=1)
        self.assertFalse(destination.exists())
        self.assertEqual(destination.with_suffix(".tgz.part").read_bytes(), b"abc")

    def trainer(self):
        model, tokenizer = build_model_and_tokenizer(self.config)
        loaders = build_dataloaders(self.config, tokenizer)
        optimizer = build_optimizer(model, self.config.training)
        scheduler = build_scheduler(optimizer, total_steps=4, warmup_steps=0,
                                    min_learning_rate_ratio=.05)
        return Trainer(model, loaders["train"], loaders["val"], optimizer, scheduler,
                       self.config, DistributedContext(False, 0, 0, 1, torch.device("cpu")),
                       torch.float32)

    def test_real_offline_pipeline_checkpoint_resume_and_partial_accumulation(self):
        torch.set_num_threads(1)
        trainer = self.trainer()
        before = trainer.model.action_head.delta_head[-1].weight.detach().clone()
        result = trainer.fit()
        self.assertTrue(torch.isfinite(torch.tensor(result["val_ade"])))
        self.assertFalse(torch.equal(before, trainer.model.action_head.delta_head[-1].weight))
        self.assertEqual(trainer.state.optimizer_steps, 2)  # 3 batches, accumulation=2
        checkpoint = self.root / "run/checkpoints/last.pt"
        self.assertTrue(checkpoint.is_file())
        self.assertTrue((self.root / "run/checkpoints/best.pt").is_file())
        self.config.training.epochs = 2
        resumed = self.trainer()
        resumed.resume(checkpoint)
        self.assertEqual(resumed.state.epoch, 1)
        self.assertEqual(resumed.state.optimizer_steps, 2)
        resumed.fit()
        self.assertEqual(resumed.state.optimizer_steps, 4)
        history = (self.root / "run/history.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["epoch"] for line in history], [1, 2])
        # The same trained state must work with evaluation exports and the inference entry point.
        _, tokenizer = build_model_and_tokenizer(self.config)
        loaders = build_dataloaders(self.config, tokenizer, include_test=True)
        self.config.evaluation.save_visualizations = False
        evaluator = Evaluator(resumed.model, loaders["test"], self.config, torch.device("cpu"),
                              output_dir=self.root / "evaluation")
        self.assertEqual(evaluator.run()["samples"], 1)
        self.assertTrue((self.root / "evaluation/report.html").is_file())
        config_path = self.root / "config.yaml"
        save_config(self.config, config_path)
        prediction = run_inference(config_path, self.root / "frame.png", "go_straight",
                                   checkpoint, device_name="cpu")
        trajectory = prediction["trajectory"]
        self.assertIsInstance(trajectory, list)
        assert isinstance(trajectory, list)
        self.assertEqual(len(trajectory), 2)

    def test_no_optimizer_update_is_a_failure(self):
        trainer = self.trainer()
        with (
            patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("nan"))),
            self.assertRaisesRegex(RuntimeError, "without an optimizer update"),
        ):
            trainer.train_one_epoch(0)
        trainer.tensorboard.close()

    def test_model_preflight_backpropagates_without_changing_weights(self):
        model, tokenizer = build_model_and_tokenizer(self.config)
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        with patch("models.registry.build_model_and_tokenizer", return_value=(model, tokenizer)):
            self.assertTrue(model_check(self.config).ok)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
