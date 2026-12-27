"""Plan from calibrated surround views (or a legacy single image) and a navigation command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from dataset.cameras import camera_features
from dataset.instructions import normalize_command_type, render_navigation_instruction
from evaluation.visualization import save_trajectory_visualization
from models.checkpoint import load_checkpoint
from models.registry import build_model_and_tokenizer
from utils.config import ExperimentConfig, load_config
from utils.device import autocast_context, resolve_device, resolve_precision
from utils.paths import resolve_project_path
from utils.serialization import atomic_write_json
from utils.transforms import RoadImageTransform, load_rgb_image

if TYPE_CHECKING:
    from models.planner import Planner


def preprocess_image(path: str | Path, image_size: int) -> torch.Tensor:
    image = load_rgb_image(path)
    return RoadImageTransform(image_size)(image).unsqueeze(0)


def preprocess_views(path: str | Path, config: ExperimentConfig):
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    return _prepare_views(source, config, payload)


def _prepare_views(source, config, payload):
    views = payload["views"]
    if set(views) != set(config.data.cameras):
        raise ValueError(f"--views must provide exactly these cameras: {config.data.cameras}")
    pixels, geometry = [], []
    paths: dict[str, str] = {}
    timestamp = payload["reference_timestamp_us"]
    transform = RoadImageTransform(config.data.image_size)
    for name in config.data.cameras:
        view = views[name]
        image = Path(view["image_path"])
        if not image.is_absolute():
            image = source.parent / image
        image = image.resolve()
        if str(image) in paths.values():
            raise ValueError(f"Duplicate camera image for {name}: {image}")
        paths[name] = str(image)
        features = camera_features(view, timestamp)
        if abs(features[-1]) > config.data.max_camera_time_skew_seconds:
            raise ValueError(f"Camera {name} exceeds configured capture-time offset")
        rgb = load_rgb_image(image)
        if rgb.size != (view["width"], view["height"]):
            raise ValueError(f"Image dimensions for {name} differ from its calibration: {image}")
        pixels.append(transform(rgb))
        geometry.append(features)
    return torch.stack(pixels).unsqueeze(0), torch.tensor([geometry], dtype=torch.float32), paths


def run_inference(
    config_path: str | Path,
    image_path: str | Path | None,
    command_type: str | None,
    checkpoint_path: str | Path,
    ego_x: float | None = None,
    ego_y: float | None = None,
    ego_heading: float | None = None,
    ego_speed: float | None = None,
    ego_acceleration: float | None = None,
    ego_yaw_rate: float | None = None,
    device_name: str = "auto",
    precision: str = "auto",
    overrides: list[str] | None = None,
    instruction_text: str | None = None,
    views_path: str | Path | None = None,
    map_root: str | Path | None = None,
    speed_limit_mps: float | None = None,
    tracks_path: str | Path | None = None,
    stop_line_m: float | None = None,
    *,
    planner: Planner | None = None,
    resume_after_yield: bool = False,
) -> dict[str, object]:
    if planner is None:
        config = load_config(config_path, overrides=overrides)
        device = resolve_device(device_name if device_name != "auto" else config.project.device)
        dtype = resolve_precision(precision, device)
    else:
        if (
            resolve_project_path(config_path) != resolve_project_path("configs/surround.yaml")
            or resolve_project_path(checkpoint_path) != planner.checkpoint
            or overrides
            or device_name != "auto"
            or precision != "auto"
        ):
            raise ValueError(
                "A loaded release planner owns its configuration, checkpoint and device"
            )
        config, device, dtype = planner.c, planner.device, planner.dtype
    camera_geometry = None
    view_paths = None
    supplied = json.loads(Path(views_path).read_text(encoding="utf-8-sig")) if views_path else {}
    state = supplied.get("ego_state", {})
    measured_speed = ego_speed is not None or type(state.get("speed_mps")) in (int, float)
    override_motion = any(v is not None for v in (ego_speed, ego_acceleration, ego_yaw_rate))
    pose = supplied.get("ego_pose", {})
    ego_x = float(pose.get("x", 0.0)) if ego_x is None else ego_x
    ego_y = float(pose.get("y", 0.0)) if ego_y is None else ego_y
    ego_heading = float(pose.get("heading_radians", 0.0)) if ego_heading is None else ego_heading
    ego_speed = float(state.get("speed_mps", 0.0)) if ego_speed is None else ego_speed
    ego_acceleration = (
        float(state.get("acceleration_mps2", 0.0)) if ego_acceleration is None else ego_acceleration
    )
    ego_yaw_rate = float(state.get("yaw_rate_rps", 0.0)) if ego_yaw_rate is None else ego_yaw_rate
    if (
        not np.isfinite(
            [ego_x, ego_y, ego_heading, ego_speed, ego_acceleration, ego_yaw_rate]
        ).all()
        or ego_speed < 0
    ):
        raise ValueError("Ego inputs must be finite, with non-negative speed")
    if (command_type is None) == (instruction_text is None):
        raise ValueError("Provide exactly one of command_type or instruction_text")
    input_text = instruction_text.strip() if instruction_text is not None else None
    if input_text == "":
        raise ValueError("instruction_text must not be empty")
    command_type = normalize_command_type(
        input_text if input_text is not None else command_type or ""
    )
    model_instruction = render_navigation_instruction("inference", command_type)
    displayed_instruction = input_text or model_instruction
    history = state.get("has_history", False)
    if not isinstance(history, bool):
        raise ValueError("ego_state.has_history must be a boolean")
    if history and not measured_speed:
        raise ValueError("A valid speed history requires an explicit speed_mps or --ego-speed")
    if not isinstance(resume_after_yield, bool):
        raise ValueError("resume_after_yield must be a boolean")
    if resume_after_yield and (
        tracks_path is None or command_type == "stop" or stop_line_m is not None
    ):
        raise ValueError("Resuming requires current tracks and a maneuver without a required stop")
    if any(v is not None for v in (tracks_path, stop_line_m, speed_limit_mps)) and not history:
        raise ValueError("Planning constraints require measured speed history")
    if speed_limit_mps is not None and (
        command_type == "stop" or not np.isfinite(speed_limit_mps) or speed_limit_mps < 0
    ):
        raise ValueError("A finite nonnegative speed limit requires a non-stop command")
    if stop_line_m is not None and (not np.isfinite(stop_line_m) or stop_line_m <= 0):
        raise ValueError("Stop line distance must be finite and positive")
    if map_root is not None and (
        not all(k in pose for k in ("x", "y", "heading_radians"))
        or "map_location" not in supplied
    ):
        raise ValueError("Provide a localized ego_pose and map_location in --views")
    tracks = None
    if tracks_path is not None:
        from models.traffic import parse_tracks

        observation = json.loads(Path(tracks_path).read_text(encoding="utf-8-sig"))
        tracks = parse_tracks(observation, supplied.get("reference_timestamp_us"))
    if config.data.cameras:
        if views_path is None or image_path is not None:
            raise ValueError("A surround profile requires --views JSON, without --image")
        pixel_values, camera_geometry, view_paths = _prepare_views(
            Path(views_path).resolve(), config, supplied
        )
        camera_geometry = camera_geometry.to(device)
        image_path = view_paths[config.data.camera]
    else:
        if image_path is None or views_path is not None:
            raise ValueError("A single-camera profile requires --image, without --views")
        pixel_values = preprocess_image(image_path, config.data.image_size)
    pixel_values = pixel_values.to(device)
    if planner is None:
        model, tokenizer = build_model_and_tokenizer(config)
        weights = load_checkpoint(resolve_project_path(checkpoint_path), model, map_location="cpu")
        prior = weights.get("motion_prior")
        progress = weights.get("progress")
        del weights
        model.to(device).eval()
    else:
        model, tokenizer = planner.model, planner.tokenizer
        prior, progress = planner.prior, planner.progress
    encoded = tokenizer.batch_encode([model_instruction], max_length=config.data.max_text_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    ego_state = torch.tensor(
        [[ego_speed, ego_acceleration, ego_yaw_rate]], dtype=torch.float32, device=device
    )
    ego_pose = torch.tensor([[ego_x, ego_y, ego_heading]], dtype=torch.float32, device=device)
    with torch.inference_mode(), autocast_context(device, dtype):
        output = model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            ego_pose=ego_pose,
            ego_state=ego_state,
            camera_geometry=camera_geometry,
        )
    if (
        any(v is not None for v in (map_root, speed_limit_mps, tracks_path, stop_line_m))
        and prior is None
    ):
        raise ValueError("Planning constraints require the released surround planner")
    if prior is not None:
        from models.planner import plan_trajectory

        recent = None if override_motion else supplied.get("recent_motion")
        plan = plan_trajectory(
            output,
            prior.to(device).eval(),
            progress.to(device).eval() if progress is not None else None,
            ego_state,
            [command_type],
            [history],
            recent=[recent],
            speed_limit=speed_limit_mps,
            map_root=resolve_project_path(map_root) if map_root is not None else None,
            pose=ego_pose,
            locations=[supplied.get("map_location")],
        )
        traffic = None
        line = None
        if tracks_path is not None or stop_line_m is not None:
            current_speed = float(recent["speed_mps"]) if recent is not None else ego_speed
        if stop_line_m is not None:
            from models.traffic import plan_for_stop_line

            plan, line = plan_for_stop_line(plan, current_speed, stop_line_m, config.training.loss)
        if tracks is not None:
            from models.traffic import traffic_decision

            plan, traffic = traffic_decision(
                plan,
                current_speed,
                tracks,
                config.training.loss,
                resume_after_yield=resume_after_yield,
            )
        trajectory, yaw, speed = plan.trajectory[0].cpu(), plan.yaw[0].cpu(), plan.speed[0].cpu()
    else:
        trajectory = output.trajectory[0].float().cpu()
        yaw, speed = output.yaw[0].float().cpu(), output.speed[0].float().cpu()
    if not all(torch.isfinite(t).all() for t in (trajectory, yaw, speed)) or (speed < 0).any():
        raise ValueError("Cannot emit invalid waypoints, headings or speeds")
    result: dict[str, object] = {
        "image": str(Path(image_path).resolve()),
        "views": view_paths,
        "navigation_command": {
            "command_type": command_type,
            "text": displayed_instruction,
            "model_text": model_instruction,
            "source": "inference_input",
            "target_independent": True,
        },
        "task": "ego_trajectory_planning",
        "coordinate_frame": "ego",
        "coordinate_convention": {"x": "forward_meters", "y": "left_meters"},
        "ego_pose_input": {"x": ego_x, "y": ego_y, "heading_radians": ego_heading},
        "waypoint_interval_seconds": config.data.waypoint_interval,
        "trajectory": [
            {
                "time": (index + 1) * config.data.waypoint_interval,
                "x": float(point[0]),
                "y": float(point[1]),
                "yaw": float(yaw[index]),
                "speed": float(speed[index]),
            }
            for index, point in enumerate(trajectory)
        ],
    }
    if prior is not None:
        result["lane_guidance_active"] = plan.map_active is not None and bool(plan.map_active[0])
        if map_root is not None:
            result["map_location"] = supplied["map_location"]
        result["motion_correction_active"] = bool(plan.active[0])
        result["heading_hold_mps"] = 0.1
        if line is not None:
            travel = float(speed.double().sum()) * config.data.waypoint_interval
            if not np.isfinite(travel) or travel > line["max_travel_m"] + 1e-5:
                raise ValueError("Final plan exceeds the stop line travel budget")
            result["stop_line"] = {**line, "planned_travel_m": travel}
        if traffic is not None:
            result["traffic_check"] = traffic
        if plan.profile_index is not None:
            selected = int(plan.profile_index[0])
            result["planning"] = {
                "mode": (
                    "speed_profile_selection"
                    if selected >= 0
                    else "stop"
                    if command_type == "stop"
                    else "no_speed_history"
                ),
                "candidate_count": 5 if selected >= 0 else 0,
                "selected_profile_index": selected if selected >= 0 else None,
                "speed_limit_mps": speed_limit_mps,
            }
        return result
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
    parser.add_argument("--config", default="configs/surround.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    images = parser.add_mutually_exclusive_group(required=True)
    images.add_argument("--image", type=Path, help="Legacy single-camera image")
    images.add_argument(
        "--views", type=Path, help="Calibrated camera-view JSON; see docs/INFERENCE.md"
    )
    command_group = parser.add_mutually_exclusive_group(required=True)
    command_group.add_argument(
        "--command",
        choices=["turn_left", "turn_right", "go_straight", "follow_lane", "stop"],
    )
    command_group.add_argument(
        "--text",
        help="Navigation text in a supported English or French form, for example 'Tourne à gauche'",
    )
    parser.add_argument(
        "--map-root",
        type=Path,
        help="nuScenes root for static lane guidance with a localized --views file",
    )
    parser.add_argument(
        "--stop-line-m",
        type=float,
        help="Distance in meters along the route from the ego origin to a required stop line",
    )
    parser.add_argument(
        "--tracks", type=Path, help="Current actor boxes and velocities at the reference timestamp"
    )
    parser.add_argument(
        "--resume-after-yield",
        action="store_true",
        help="With --tracks, allow bounded acceleration after a crossing clears",
    )
    parser.add_argument(
        "--speed-limit-mps",
        type=float,
        help="Limit planned speed in m/s, subject to the braking bound (requires motion history)",
    )
    parser.add_argument("--ego-speed", type=float, default=None)
    parser.add_argument("--ego-x", type=float, default=None)
    parser.add_argument("--ego-y", type=float, default=None)
    parser.add_argument("--ego-heading", type=float, default=None)
    parser.add_argument("--ego-acceleration", type=float, default=None)
    parser.add_argument("--ego-yaw-rate", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--output", type=Path, default=Path("outputs/planning/plan.json"))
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
        views_path=args.views,
        map_root=args.map_root,
        speed_limit_mps=args.speed_limit_mps,
        tracks_path=args.tracks,
        resume_after_yield=args.resume_after_yield,
        stop_line_m=args.stop_line_m,
    )
    destination = resolve_project_path(args.output)
    atomic_write_json(destination, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Plan saved to {destination}")
    if args.visualization:
        trajectory = result.get("trajectory")
        navigation = result.get("navigation_command")
        if not isinstance(trajectory, list) or not isinstance(navigation, Mapping):
            raise RuntimeError("Inference result has an invalid trajectory or command")
        planned_xy = np.asarray(
            [
                [float(point["x"]), float(point["y"])]
                for point in trajectory
                if isinstance(point, Mapping)
            ],
            dtype=np.float32,
        )
        std_value = result.get("trajectory_std")
        std = np.asarray(std_value, dtype=np.float32) if isinstance(std_value, list) else None
        visualization = save_trajectory_visualization(
            image_path=str(result["image"]),
            instruction=str(navigation["text"]),
            prediction_xy=planned_xy,
            target_xy=None,
            predicted_std=std,
            output_path=resolve_project_path(args.visualization),
        )
        print(f"Visualization saved to {visualization}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
