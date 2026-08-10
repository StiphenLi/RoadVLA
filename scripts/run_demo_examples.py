"""Run the delivered RoadVLA checkpoint on the three bundled nuScenes examples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.visualization import create_trajectory_grid, save_trajectory_visualization
from models.checkpoint import load_checkpoint
from models.registry import build_model_and_tokenizer
from utils.config import load_config
from utils.device import autocast_context, resolve_device, resolve_precision
from utils.paths import resolve_project_path
from utils.serialization import atomic_write_json, read_json
from utils.transforms import RoadImageTransform, load_rgb_image

COMMANDS = {"turn_left", "turn_right", "go_straight", "follow_lane", "stop"}


def load_demo_examples(path: str | Path, expected_waypoints: int) -> list[dict[str, Any]]:
    manifest = read_json(resolve_project_path(path))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "roadvla.demo.v1":
        raise ValueError("Demo manifest must use schema_version 'roadvla.demo.v1'")
    examples = manifest.get("examples")
    if not isinstance(examples, list) or len(examples) != 3:
        raise ValueError("The client demo manifest must contain exactly three examples")
    identifiers: set[str] = set()
    for index, example in enumerate(examples):
        if not isinstance(example, dict):
            raise TypeError(f"Demo example {index} is not an object")
        identifier = str(example.get("id", ""))
        if not identifier or identifier in identifiers:
            raise ValueError(f"Demo example {index} has an empty or duplicate id")
        identifiers.add(identifier)
        if example.get("command") not in COMMANDS:
            raise ValueError(f"Demo example {identifier!r} has an invalid command")
        image_path = resolve_project_path(str(example.get("image_path", "")))
        if not image_path.is_file():
            raise FileNotFoundError(f"Demo image is missing: {image_path}")
        for field, length in (("ego_pose", 3), ("ego_state", 3)):
            values = example.get(field)
            if not isinstance(values, list) or len(values) != length:
                raise ValueError(f"Demo example {identifier!r} has an invalid {field}")
        target = np.asarray(example.get("target_trajectory"), dtype=np.float32)
        if target.shape != (expected_waypoints, 2) or not np.isfinite(target).all():
            raise ValueError(
                f"Demo example {identifier!r} target must have shape "
                f"[{expected_waypoints}, 2] and finite values"
            )
    return examples


def run_demo(args: argparse.Namespace) -> Path:
    config = load_config(args.config)
    examples = load_demo_examples(args.manifest, config.data.num_waypoints)
    device = resolve_device(args.device)
    dtype = resolve_precision(args.precision, device)

    print(f"Loading RoadVLA on {device} with {str(dtype).removeprefix('torch.')}")
    model, tokenizer = build_model_and_tokenizer(config)
    load_checkpoint(resolve_project_path(args.checkpoint), model, map_location="cpu")
    model.to(device)
    model.eval()

    transform = RoadImageTransform(config.data.image_size)
    images = [resolve_project_path(str(example["image_path"])) for example in examples]
    pixel_values = torch.stack([transform(load_rgb_image(path)) for path in images]).to(device)
    instructions = [str(example["instruction"]) for example in examples]
    encoded = tokenizer.batch_encode(instructions, max_length=config.data.max_text_length)
    ego_pose = torch.tensor([example["ego_pose"] for example in examples], dtype=torch.float32)
    ego_state = torch.tensor([example["ego_state"] for example in examples], dtype=torch.float32)

    with torch.inference_mode(), autocast_context(device, dtype):
        output = model(
            pixel_values=pixel_values,
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device),
            ego_pose=ego_pose.to(device),
            ego_state=ego_state.to(device),
        )

    destination = resolve_project_path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    visualization_paths: list[Path] = []
    summaries: list[dict[str, Any]] = []
    for index, (example, image_path) in enumerate(zip(examples, images, strict=True)):
        identifier = str(example["id"])
        prediction = output.trajectory[index].float().cpu().numpy()
        target = np.asarray(example["target_trajectory"], dtype=np.float32)
        distances = np.linalg.norm(prediction - target, axis=-1)
        predicted_std = None
        if output.log_std is not None:
            predicted_std = torch.exp(output.log_std[index].float()).cpu().numpy()
        result: dict[str, Any] = {
            "id": identifier,
            "sample_token": example["sample_token"],
            "image": str(image_path),
            "command": example["command"],
            "instruction": example["instruction"],
            "coordinate_frame": "ego",
            "ego_pose": example["ego_pose"],
            "ego_state": example["ego_state"],
            "prediction": prediction.tolist(),
            "target": target.tolist(),
            "metrics": {"ade": float(distances.mean()), "fde": float(distances[-1])},
        }
        if predicted_std is not None:
            result["prediction_std"] = predicted_std.tolist()
        if output.yaw is not None:
            result["predicted_yaw"] = output.yaw[index].float().cpu().tolist()
        if output.speed is not None:
            result["predicted_speed"] = output.speed[index].float().cpu().tolist()
        if output.controls is not None:
            result["predicted_controls"] = output.controls[index].float().cpu().tolist()
        atomic_write_json(destination / f"{identifier}.json", result)
        visualization = save_trajectory_visualization(
            image_path=image_path,
            instruction=str(example["instruction"]),
            prediction_xy=prediction,
            target_xy=target,
            predicted_std=predicted_std,
            output_path=destination / f"{identifier}.png",
            title=f"nuScenes mini — {identifier}",
        )
        visualization_paths.append(visualization)
        summaries.append({"id": identifier, **result["metrics"]})
        print(f"{identifier}: ADE={distances.mean():.4f} m, FDE={distances[-1]:.4f} m")

    overview = create_trajectory_grid(visualization_paths, destination / "overview.png")
    atomic_write_json(
        destination / "summary.json",
        {
            "device": str(device),
            "precision": str(dtype).removeprefix("torch."),
            "checkpoint": str(resolve_project_path(args.checkpoint)),
            "examples": summaries,
            "mean_ade": float(np.mean([item["ade"] for item in summaries])),
            "mean_fde": float(np.mean([item["fde"] for item in summaries])),
            "overview": str(overview),
        },
    )
    print(f"Overview: {overview}")
    return overview


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/base/checkpoints/best.pt")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/demo-nuscenes/examples.json")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo-nuscenes"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    run_demo(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
