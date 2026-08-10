"""Plan an ego trajectory from one image and a navigation text or structured command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from dataset.instructions import normalize_command_type, render_navigation_instruction
from evaluation.visualization import save_trajectory_visualization
from models.checkpoint import load_checkpoint
from models.registry import build_model_and_tokenizer
from utils.config import load_config
from utils.device import autocast_context, resolve_device, resolve_precision
from utils.paths import resolve_project_path
from utils.serialization import atomic_write_json
from utils.transforms import RoadImageTransform, load_rgb_image


def preprocess_image(path: str | Path, image_size: int) -> torch.Tensor:
    image = load_rgb_image(path)
    return RoadImageTransform(image_size)(image).unsqueeze(0)


def run_inference(
    config_path: str | Path,
    image_path: str | Path,
    command_type: str | None,
    checkpoint_path: str | Path,
    ego_x: float = 0.0,
    ego_y: float = 0.0,
    ego_heading: float = 0.0,
    ego_speed: float = 0.0,
    ego_acceleration: float = 0.0,
    ego_yaw_rate: float = 0.0,
    device_name: str = "auto",
    precision: str = "auto",
    overrides: list[str] | None = None,
    instruction_text: str | None = None,
) -> dict[str, object]:
    config = load_config(config_path, overrides=overrides)
    device = resolve_device(device_name if device_name != "auto" else config.project.device)
    dtype = resolve_precision(precision, device)
    model, tokenizer = build_model_and_tokenizer(config)
    load_checkpoint(resolve_project_path(checkpoint_path), model, map_location="cpu")
    model.to(device)
    model.eval()

    pixel_values = preprocess_image(image_path, config.data.image_size).to(device)
    if (command_type is None) == (instruction_text is None):
        raise ValueError("Provide exactly one of command_type or instruction_text")
    input_text = instruction_text.strip() if instruction_text is not None else None
    if input_text == "":
        raise ValueError("instruction_text must not be empty")
    command_type = normalize_command_type(input_text if input_text is not None else command_type or "")
    model_instruction = render_navigation_instruction("inference", command_type)
    displayed_instruction = input_text or model_instruction
    encoded = tokenizer.batch_encode([model_instruction], max_length=config.data.max_text_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    ego_state = torch.tensor(
        [[ego_speed, ego_acceleration, ego_yaw_rate]], dtype=torch.float32, device=device
    )
    ego_pose = torch.tensor(
        [[ego_x, ego_y, ego_heading]], dtype=torch.float32, device=device
    )
    with torch.inference_mode(), autocast_context(device, dtype):
        output = model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            ego_pose=ego_pose,
            ego_state=ego_state,
        )
    trajectory = output.trajectory[0].float().cpu()
    result: dict[str, object] = {
        "image": str(Path(image_path).resolve()),
        "navigation_command": {
            "command_type": command_type,
            "text": displayed_instruction,
            "model_text": model_instruction,
            "source": "inference_input",
            "target_independent": True,
        },
        "coordinate_frame": "ego",
        "coordinate_convention": {"x": "forward_meters", "y": "left_meters"},
        "ego_pose_input": {"x": ego_x, "y": ego_y, "heading_radians": ego_heading},
        "waypoint_interval_seconds": config.data.waypoint_interval,
        "trajectory": [
            {
                "time": (index + 1) * config.data.waypoint_interval,
                "x": float(point[0]),
                "y": float(point[1]),
                "yaw": float(output.yaw[0, index].float().cpu()),
                "speed": float(output.speed[0, index].float().cpu()),
            }
            for index, point in enumerate(trajectory)
        ],
    }
    if output.log_std is not None:
        result["trajectory_std"] = torch.exp(output.log_std[0].float()).cpu().tolist()
    if output.controls is not None:
        result["controls"] = [
            {"acceleration_mps2": float(value[0]), "curvature_1pm": float(value[1])}
            for value in output.controls[0].float().cpu()
        ]
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mini.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    command_group = parser.add_mutually_exclusive_group(required=True)
    command_group.add_argument(
        "--command",
        choices=["turn_left", "turn_right", "go_straight", "follow_lane", "stop"],
    )
    command_group.add_argument(
        "--text",
        help="Navigation text in a supported English or French form, for example 'Tourne à gauche'",
    )
    parser.add_argument("--ego-speed", type=float, default=0.0)
    parser.add_argument("--ego-x", type=float, default=0.0)
    parser.add_argument("--ego-y", type=float, default=0.0)
    parser.add_argument("--ego-heading", type=float, default=0.0)
    parser.add_argument("--ego-acceleration", type=float, default=0.0)
    parser.add_argument("--ego-yaw-rate", type=float, default=0.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--output", type=Path, default=Path("outputs/inference/prediction.json"))
    parser.add_argument("--visualization", type=Path, default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_inference(
        config_path=args.config,
        image_path=args.image,
        command_type=args.command,
        checkpoint_path=args.checkpoint,
        ego_x=args.ego_x,
        ego_y=args.ego_y,
        ego_heading=args.ego_heading,
        ego_speed=args.ego_speed,
        ego_acceleration=args.ego_acceleration,
        ego_yaw_rate=args.ego_yaw_rate,
        device_name=args.device,
        precision=args.precision,
        overrides=args.overrides,
        instruction_text=args.text,
    )
    destination = resolve_project_path(args.output)
    atomic_write_json(destination, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Prediction saved to {destination}")
    if args.visualization:
        trajectory = result.get("trajectory")
        navigation = result.get("navigation_command")
        if not isinstance(trajectory, list) or not isinstance(navigation, Mapping):
            raise RuntimeError("Inference result has an invalid trajectory or command")
        prediction = np.asarray(
            [[float(point["x"]), float(point["y"])] for point in trajectory if isinstance(point, Mapping)],
            dtype=np.float32,
        )
        std_value = result.get("trajectory_std")
        std = np.asarray(std_value, dtype=np.float32) if isinstance(std_value, list) else None
        visualization = save_trajectory_visualization(
            image_path=args.image,
            instruction=str(navigation["text"]),
            prediction_xy=prediction,
            target_xy=None,
            predicted_std=std,
            output_path=resolve_project_path(args.visualization),
        )
        print(f"Visualization saved to {visualization}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
