"""Offline end-to-end smoke test using the tiny model and synthetic dataset."""

# The path bootstrap below intentionally precedes project imports when this file is executed
# directly as documented in the README.
# ruff: noqa: E402

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.create_demo_data import create_demo_dataset
from dataset.nuscenes_dataset import build_dataloaders
from evaluation.metrics import compute_batch_metrics
from models.checkpoint import load_checkpoint, save_checkpoint
from models.losses import CompositeTrajectoryLoss
from models.registry import build_model_and_tokenizer
from utils.config import load_config
from utils.device import move_to_device


def main() -> int:
    project_root = PROJECT_ROOT
    with tempfile.TemporaryDirectory(prefix="roadvla-smoke-") as directory:
        temporary = Path(directory)
        data_root = temporary / "demo"
        output_root = temporary / "output"
        create_demo_dataset(data_root, samples=18, num_waypoints=8, interval=0.5, seed=11)
        overrides = [
            f"data.root={data_root.as_posix()}",
            f"data.processed_dir={data_root.as_posix()}",
            f"data.train_manifest={(data_root / 'train.jsonl').as_posix()}",
            f"data.val_manifest={(data_root / 'val.jsonl').as_posix()}",
            f"data.test_manifest={(data_root / 'test.jsonl').as_posix()}",
            f"project.output_dir={output_root.as_posix()}",
        ]
        config = load_config(project_root / "configs" / "tiny.yaml", overrides=overrides)
        model, tokenizer = build_model_and_tokenizer(config)
        loaders = build_dataloaders(config, tokenizer, include_test=True)
        batch = move_to_device(next(iter(loaders["train"])), torch.device("cpu"))
        model.to("cpu")
        output = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            ego_pose=batch["ego_pose"],
            ego_state=batch["ego_state"],
        )
        assert output.trajectory.shape == (config.data.batch_size, 8, 2)
        assert torch.isfinite(output.trajectory).all()
        loss_function = CompositeTrajectoryLoss(config.training.loss, waypoint_interval=0.5)
        loss = loss_function(
            output,
            batch["trajectory"],
            batch["trajectory_yaw"],
            batch["trajectory_mask"],
            batch["trajectory_speed"],
        )
        loss.total.backward()
        assert torch.isfinite(loss.total)
        metrics = compute_batch_metrics(
            output.trajectory.detach(), batch["trajectory"], batch["trajectory_mask"]
        )
        assert torch.isfinite(metrics.ade).all()

        checkpoint = output_root / "smoke.pt"
        save_checkpoint(checkpoint, model, config, epoch=0, global_step=1)
        reloaded, _ = build_model_and_tokenizer(config)
        load_checkpoint(checkpoint, reloaded)
        reloaded.eval()
        with torch.inference_mode():
            second = reloaded(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                ego_pose=batch["ego_pose"],
                ego_state=batch["ego_state"],
            )
        torch.testing.assert_close(output.trajectory.detach(), second.trajectory, rtol=0, atol=1e-6)
        print("RoadVLA smoke test passed")
        print(f"  loss: {float(loss.total.detach()):.6f}")
        print(f"  ADE:  {float(metrics.ade.mean()):.6f} m")
        print(f"  trajectory shape: {tuple(output.trajectory.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
