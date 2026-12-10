"""Run the same three RoadVLA intersection examples against a selected checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np

from dataset.geometry import quaternion_yaw
from dataset.manifest import read_manifest
from evaluation.visualization import save_trajectory_visualization
from infer import run_inference
from utils.config import load_config
from utils.paths import resolve_manifest_asset, resolve_project_path
from utils.serialization import atomic_write_json

EXAMPLES = (
    ("scene-0234", "val", "n008-2018-07-27-12-07-38-0400__CAM_FRONT__1532708434362404.jpg", "turn_right"),
    ("scene-0061", "test", "n015-2018-07-24-11-22-45+0800__CAM_FRONT__1532402931162460.jpg", "turn_left"),
    ("scene-0065", "test", "n008-2018-08-01-15-52-19-0400__CAM_FRONT__1533153344762404.jpg", "turn_right"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Checkpoint path; defaults to RUN_DIR/checkpoints/best.pt")
    parser.add_argument("--right-positive", action="store_true", help="Plot positive lateral distances to the right")
    args = parser.parse_args()
    run = resolve_project_path(args.run_dir)
    config_path = run / "resolved_config.yaml"
    checkpoint = (
        resolve_project_path(args.checkpoint)
        if args.checkpoint is not None else run / "checkpoints/best.pt"
    )
    config = load_config(config_path)
    output_dir = run / "inference/intersections"
    records = {
        split: read_manifest(resolve_project_path(getattr(config.data, f"{split}_manifest")))
        for split in ("val", "test")
    }

    for scene, split, filename, command in EXAMPLES:
        record = next((row for row in records[split] if Path(row.image_path).name == filename), None)
        if record is None or record.metadata.get("scene_name") != scene:
            raise ValueError(f"{scene}: expected frame {filename} in the {split} manifest")
        image_path = resolve_manifest_asset(
            record.image_path,
            resolve_project_path(getattr(config.data, f"{split}_manifest")),
            resolve_project_path(config.data.root),
        )
        ego = record.ego_state
        print(f"Running {scene} ({split}), {command}", flush=True)
        result = run_inference(
            config_path=config_path, checkpoint_path=checkpoint, image_path=image_path,
            command_type=command, ego_x=ego.translation_global[0], ego_y=ego.translation_global[1],
            ego_heading=quaternion_yaw(ego.rotation_global), ego_speed=ego.speed_mps,
            ego_acceleration=ego.acceleration_mps2, ego_yaw_rate=ego.yaw_rate_rps,
            device_name=args.device,
        )
        trajectory = cast(list[dict[str, Any]], result["trajectory"])
        predicted = np.asarray([[point["x"], point["y"]] for point in trajectory])
        target = np.asarray(record.trajectory.as_xy())
        valid = np.asarray(record.trajectory.valid_mask, dtype=bool)
        if predicted.shape != target.shape or not np.isfinite(predicted).all() or not valid.any():
            raise ValueError(f"{scene}: invalid predicted or recorded trajectory")
        distances = np.linalg.norm(predicted[valid] - target[valid], axis=1)
        destination = output_dir / f"{scene}-{command}"
        save_trajectory_visualization(
            image_path, command, predicted, target, destination.with_suffix(".png"),
            valid_mask=valid, title=f"{scene} | {split} | {command}", right_positive=args.right_positive,
        )
        atomic_write_json(destination.with_suffix(".json"), {
            **result, "scene": scene, "split": split, "sample_id": record.id,
            "ade": float(distances.mean()), "fde": float(distances[-1]),
        })
        print(f"ADE {distances.mean():.2f} m | FDE {distances[-1]:.2f} m | {destination}.png", flush=True)


if __name__ == "__main__":
    main()
