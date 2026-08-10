"""Create a deterministic synthetic road dataset for offline end-to-end tests.

The images are deliberately simple and are not intended to train a useful driving model.
They validate all contracts—image loading, tokenization, fusion, loss, checkpoints, inference,
metrics, and visualization—before downloading nuScenes or pretrained encoders.
"""

from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dataset.geometry import heading_from_xy
from dataset.instructions import build_navigation_command, navigation_command_tags
from dataset.manifest import split_records_by_scene, write_dataset_bundle
from dataset.schema import EgoState, FrameRecord, TrajectoryTarget, Waypoint


def _trajectory(kind: str, count: int, interval: float, speed: float) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(1, count + 1, dtype=np.float32) * interval
    distance = times * speed
    if kind == "left":
        curvature = 0.030
        angle = distance * curvature
        radius = 1.0 / curvature
        x = radius * np.sin(angle)
        y = radius * (1.0 - np.cos(angle))
    elif kind == "right":
        curvature = -0.030
        angle = distance * abs(curvature)
        radius = 1.0 / abs(curvature)
        x = radius * np.sin(angle)
        y = -radius * (1.0 - np.cos(angle))
    elif kind == "slight_left":
        x = distance
        y = 0.025 * distance**1.5
    elif kind == "slight_right":
        x = distance
        y = -0.025 * distance**1.5
    elif kind == "stop":
        x = np.minimum(distance, 1.2)
        y = np.zeros_like(x)
    else:
        x = distance
        y = 0.05 * np.sin(distance / 8.0)
    xy = np.column_stack([x, y]).astype(np.float32)
    segment = np.diff(np.vstack([np.zeros((1, 2), dtype=np.float32), xy]), axis=0)
    speeds = np.linalg.norm(segment, axis=-1) / interval
    return xy, speeds


def _project_road_point(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    depth = max(x, 0.1)
    horizon = height * 0.42
    vertical = horizon + height * 0.50 * (1.0 - min(depth / 45.0, 1.0))
    perspective_scale = 10.0 + 250.0 / (depth + 8.0)
    horizontal = width / 2.0 - y * perspective_scale
    return horizontal, vertical


def _draw_scene(
    destination: Path,
    xy: np.ndarray,
    kind: str,
    seed: int,
    width: int = 640,
    height: int = 360,
) -> None:
    rng = random.Random(seed)
    image = Image.new("RGB", (width, height), (115, 165, 205))
    draw = ImageDraw.Draw(image)
    horizon = int(height * 0.42)
    draw.rectangle((0, horizon, width, height), fill=(64, 68, 70))
    draw.rectangle((0, horizon - 10, width, horizon + 3), fill=(80, 125, 70))

    samples_x = np.linspace(1.0, 50.0, 80)
    if kind == "left":
        center_y = 0.015 * samples_x**1.7
    elif kind == "right":
        center_y = -0.015 * samples_x**1.7
    elif kind == "slight_left":
        center_y = 0.005 * samples_x**1.6
    elif kind == "slight_right":
        center_y = -0.005 * samples_x**1.6
    else:
        center_y = np.zeros_like(samples_x)

    for offset, color, line_width in [(-3.4, (240, 240, 240), 5), (3.4, (240, 240, 240), 5)]:
        projected = [
            _project_road_point(float(x), float(y + offset), width, height)
            for x, y in zip(samples_x, center_y, strict=True)
        ]
        draw.line(projected, fill=color, width=line_width)
    for start in np.arange(3.0, 50.0, 8.0):
        mask = (samples_x >= start) & (samples_x <= start + 4.0)
        projected = [
            _project_road_point(float(x), float(y), width, height)
            for x, y in zip(samples_x[mask], center_y[mask], strict=True)
        ]
        if len(projected) > 1:
            draw.line(projected, fill=(230, 210, 70), width=4)

    if kind == "stop":
        y_pixel = int(height * 0.73)
        draw.line((width * 0.30, y_pixel, width * 0.70, y_pixel), fill=(255, 255, 255), width=9)
    for _ in range(5):
        cx = rng.randint(20, width - 20)
        cy = rng.randint(horizon - 30, horizon + 5)
        radius = rng.randint(5, 15)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(50, 100, 50))

    trajectory_pixels = [
        _project_road_point(float(x), float(y), width, height) for x, y in xy if x > 0.2
    ]
    if len(trajectory_pixels) > 1:
        draw.line(trajectory_pixels, fill=(50, 220, 255), width=3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=92)


def create_demo_dataset(
    output: str | Path,
    samples: int = 48,
    num_waypoints: int = 8,
    interval: float = 0.5,
    seed: int = 7,
    overwrite: bool = False,
) -> dict[str, list[FrameRecord]]:
    output = Path(output).resolve()
    if samples < 12:
        raise ValueError("At least 12 samples are required for meaningful train/val/test splits")
    manifests = [output / f"{split}.jsonl" for split in ("train", "val", "test")]
    if any(path.exists() for path in manifests) and not overwrite:
        raise FileExistsError(f"Demo dataset already exists at {output}; pass --overwrite")
    rng = random.Random(seed)
    kinds = ["straight", "left", "right", "slight_left", "slight_right", "stop"]
    records: list[FrameRecord] = []
    scene_count = max(6, samples // 6)
    for index in range(samples):
        kind = kinds[index % len(kinds)]
        command_type = {
            "left": "turn_left",
            "right": "turn_right",
            "straight": "go_straight",
            "stop": "stop",
            "slight_left": "follow_lane",
            "slight_right": "follow_lane",
        }[kind]
        record_id = f"demo-scene-{index % scene_count:03d}:frame-{index:05d}"
        # The scenario command is selected before trajectory synthesis and is its causal input.
        navigation_command = build_navigation_command(
            identifier=record_id,
            command_type=command_type,
            source="synthetic_scenario",
            source_ref=f"synthetic-scenario:{kind}",
            issued_at_timestamp_us=index * 500_000,
            route_context={"scenario_kind": kind},
        )
        speed = 0.4 if kind == "stop" else rng.uniform(4.5, 9.0)
        xy, speeds = _trajectory(kind, num_waypoints, interval, speed)
        yaws = heading_from_xy(xy)
        tags = navigation_command_tags(navigation_command)
        relative_image = Path("images") / f"frame_{index:05d}.jpg"
        _draw_scene(output / relative_image, xy, kind, seed + index)
        waypoints = tuple(
            Waypoint(
                time=(step + 1) * interval,
                x=float(point[0]),
                y=float(point[1]),
                yaw=float(yaws[step]),
                speed=float(speeds[step]),
            )
            for step, point in enumerate(xy)
        )
        records.append(
            FrameRecord(
                id=record_id,
                image_path=relative_image.as_posix(),
                instruction=navigation_command.text,
                navigation_command=navigation_command,
                trajectory=TrajectoryTarget(
                    waypoints=waypoints,
                    valid_mask=tuple(True for _ in waypoints),
                ),
                timestamp_us=index * 500_000,
                scene_token=f"demo-scene-{index % scene_count:03d}",
                sample_token=f"demo-sample-{index:05d}",
                ego_state=EgoState(
                    translation_global=(float(index), 0.0, 0.0),
                    rotation_global=(1.0, 0.0, 0.0, 0.0),
                    speed_mps=float(speed),
                ),
                location="synthetic-test-track",
                tags=tags,
                metadata={
                    "source": "RoadVLA synthetic demo",
                    "synthetic_kind": kind,
                    "command_policy": "scenario_specification_before_target_generation",
                },
            )
        )
    split_records = split_records_by_scene(
        records, train_fraction=0.70, val_fraction=0.15, seed=seed
    )
    write_dataset_bundle(
        output_dir=output,
        split_records=split_records,
        asset_root=output,
        metadata={
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": "RoadVLA synthetic demo",
            "dataset_version": "synthetic-v1",
            "navigation_command_contract": "target_independent",
            "num_waypoints": num_waypoints,
            "waypoint_interval": interval,
            "horizon_seconds": num_waypoints * interval,
            "warning": "Pipeline test data only; do not use for scientific claims.",
        },
    )
    return split_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--num-waypoints", type=int, default=8)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    splits = create_demo_dataset(
        output=args.output,
        samples=args.samples,
        num_waypoints=args.num_waypoints,
        interval=args.interval,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(f"Demo dataset written to {args.output.resolve()}")
    for name, records in splits.items():
        print(f"  {name}: {len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
