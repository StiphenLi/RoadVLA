"""Convert nuScenes keyframes into command-conditioned RoadVLA planning manifests."""

from __future__ import annotations

import argparse
import hashlib
import math
import platform
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from dataset.cameras import camera_features, extract_camera_views
from dataset.geometry import PoseSequence, quaternion_yaw, resample_future_poses
from dataset.instructions import (
    build_navigation_command,
    find_external_navigation_command,
    infer_navigation_command_from_map,
    load_external_navigation_commands,
    navigation_command_tags,
)
from dataset.manifest import manifest_fingerprint, split_records_by_scene, write_dataset_bundle
from dataset.obstacles import extract_obstacle_targets, save_obstacle_sidecar
from dataset.schema import EgoState, FrameRecord, NavigationCommand, TrajectoryTarget, Waypoint
from utils.config import DataConfig, ExperimentConfig, load_config
from utils.paths import portable_path, resolve_project_path


@dataclass(frozen=True)
class PreprocessOptions:
    min_valid_waypoints: int = 4
    include_scene_context: bool = True
    nearby_object_radius: float = 40.0
    max_samples: int | None = None
    overwrite: bool = False
    navigation_commands: str | None = None
    command_fallback: str | None = None


class NavigationCommandProvider:
    """Resolve commands from external annotations first, then current map context."""

    def __init__(
        self,
        dataroot: Path,
        annotations_path: str | None,
        fallback: str,
        lookahead_meters: float,
        lane_search_radius_meters: float,
    ) -> None:
        self.dataroot = dataroot
        self.annotations_path = annotations_path
        self.annotations = (
            load_external_navigation_commands(resolve_project_path(annotations_path))
            if annotations_path
            else {}
        )
        self.fallback = fallback
        self.lookahead_meters = lookahead_meters
        self.lane_search_radius_meters = lane_search_radius_meters
        self._maps: dict[str, Any] = {}

    def _map_for(self, location: str):
        if location not in self._maps:
            try:
                from nuscenes.map_expansion.map_api import NuScenesMap
            except ImportError as error:
                raise RuntimeError(
                    "nuscenes-devkit map support is required for command_fallback=map_context"
                ) from error
            from shapely.geometry import box
            from shapely.strtree import STRtree

            class IndexedNuScenesMap(NuScenesMap):
                def __init__(self, **kwargs: Any) -> None:
                    super().__init__(**kwargs)
                    self.lane_indexes = {}
                    for layer in ("lane", "lane_connector"):
                        records = getattr(self, layer)
                        tokens = [record["token"] for record in records]
                        polygons = [self.extract_polygon(record["polygon_token"]) for record in records]
                        self.lane_indexes[layer] = (tokens, STRtree(polygons))

                def get_records_in_radius(
                    self, x: float, y: float, radius: float, layer_names: list[str],
                    mode: str = "intersect",
                ) -> dict[str, list[str]]:
                    if mode != "intersect" or any(layer not in self.lane_indexes for layer in layer_names):
                        return super().get_records_in_radius(x, y, radius, layer_names, mode)
                    patch = box(x - radius, y - radius, x + radius, y + radius)
                    result = {}
                    for layer in layer_names:
                        tokens, index = self.lane_indexes[layer]
                        # The devkit resolves equal distances in map record order.
                        matches = sorted(index.query(patch, predicate="intersects"))
                        result[layer] = [tokens[match] for match in matches]
                    return result

            self._maps[location] = IndexedNuScenesMap(dataroot=str(self.dataroot), map_name=location)
        return self._maps[location]

    def resolve(
        self,
        *,
        identifier: str,
        sample_token: str,
        timestamp_us: int,
        location: str,
        ego_translation_global: Iterable[float],
        ego_rotation_global: Iterable[float],
    ) -> NavigationCommand:
        annotation = find_external_navigation_command(
            self.annotations, identifier=identifier, sample_token=sample_token
        )
        if annotation is not None:
            command = build_navigation_command(
                identifier=identifier,
                command_type=annotation.command_type,
                source="external",
                source_ref=annotation.source_ref,
                issued_at_timestamp_us=annotation.issued_at_timestamp_us,
                route_context=annotation.route_context,
                text=annotation.text,
            )
            errors = command.validate(frame_timestamp_us=timestamp_us)
            if errors:
                raise ValueError(
                    f"Invalid external navigation command for {identifier}: " + "; ".join(errors)
                )
            return command
        if self.fallback == "require_external":
            raise KeyError(
                f"No external navigation command for {identifier}; "
                "provide an annotation or use command_fallback=map_context"
            )
        if self.fallback == "trajectory_oracle":
            return NavigationCommand(
                "follow_lane", "Recorded maneuver pending target construction.",
                "trajectory_oracle", "recorded_future_maneuver", target_independent=False,
            )
        if not location:
            command_type, route_context = "follow_lane", {"reason": "missing_map_location"}
            source_ref = "nuScenes-map:unavailable"
        else:
            command_type, route_context = infer_navigation_command_from_map(
                self._map_for(location),
                ego_translation_global=tuple(ego_translation_global),
                ego_rotation_global=tuple(ego_rotation_global),
                lookahead_meters=self.lookahead_meters,
                lane_search_radius_meters=self.lane_search_radius_meters,
            )
            source_ref = f"nuScenes-map:{location}:{route_context.get('lane_token', 'none')}"
        return build_navigation_command(
            identifier=identifier,
            command_type=command_type,
            source="map_context",
            source_ref=source_ref,
            issued_at_timestamp_us=timestamp_us,
            route_context=route_context,
        )


def _load_nuscenes(dataroot: Path, version: str):
    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError as error:
        raise RuntimeError(
            "nuscenes-devkit is required for preprocessing. Install with "
            "`pip install -e .[nuscenes]` or `pip install nuscenes-devkit`."
        ) from error
    return NuScenes(version=version, dataroot=str(dataroot), verbose=True)


def _sample_camera_pose(nusc: Any, sample: dict[str, Any], camera: str) -> tuple[dict, dict]:
    if camera not in sample["data"]:
        raise KeyError(f"Camera {camera!r} not available in sample {sample['token']}")
    sample_data = nusc.get("sample_data", sample["data"][camera])
    pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    return sample_data, pose


def collect_future_pose_sequence(
    nusc: Any,
    sample: dict[str, Any],
    camera: str,
    horizon_seconds: float,
) -> PoseSequence | None:
    current_data, current_pose = _sample_camera_pose(nusc, sample, camera)
    reference_timestamp = int(current_data["timestamp"])
    times: list[float] = [0.0]
    translations: list[list[float]] = [list(current_pose["translation"])]
    yaws: list[float] = [quaternion_yaw(current_pose["rotation"])]
    cursor = sample
    while cursor.get("next"):
        cursor = nusc.get("sample", cursor["next"])
        future_data, future_pose = _sample_camera_pose(nusc, cursor, camera)
        time_seconds = (int(future_data["timestamp"]) - reference_timestamp) / 1_000_000.0
        if time_seconds <= times[-1]:
            continue
        times.append(time_seconds)
        translations.append(list(future_pose["translation"]))
        yaws.append(quaternion_yaw(future_pose["rotation"]))
        if time_seconds >= horizon_seconds:
            break
    if len(times) < 2:
        return None
    return PoseSequence(
        times=np.asarray(times, dtype=np.float64),
        translations=np.asarray(translations, dtype=np.float64),
        yaws=np.asarray(yaws, dtype=np.float64),
    )


def _previous_camera_pose(
    nusc: Any, sample: dict[str, Any], camera: str
) -> tuple[float, np.ndarray, float] | None:
    if not sample.get("prev"):
        return None
    previous = nusc.get("sample", sample["prev"])
    data, pose = _sample_camera_pose(nusc, previous, camera)
    return (
        float(data["timestamp"]) / 1_000_000.0,
        np.asarray(pose["translation"], dtype=np.float64),
        quaternion_yaw(pose["rotation"]),
    )


def estimate_ego_state(
    nusc: Any,
    sample: dict[str, Any],
    camera: str,
) -> EgoState:
    """Estimate state using the current pose and pose history only."""
    current_data, current_pose = _sample_camera_pose(nusc, sample, camera)
    current_time = float(current_data["timestamp"]) / 1_000_000.0
    current_translation = np.asarray(current_pose["translation"], dtype=np.float64)
    current_yaw = quaternion_yaw(current_pose["rotation"])
    previous = _previous_camera_pose(nusc, sample, camera)
    if previous is None:
        speed = 0.0
        acceleration = 0.0
        yaw_rate = 0.0
    else:
        previous_time, previous_translation, previous_yaw = previous
        previous_dt = max(current_time - previous_time, 1e-6)
        speed = float(
            np.linalg.norm(current_translation[:2] - previous_translation[:2]) / previous_dt
        )
        yaw_rate = float(
            (current_yaw - previous_yaw + math.pi) % (2 * math.pi) - math.pi
        ) / previous_dt
        previous_sample = nusc.get("sample", sample["prev"])
        before_previous = _previous_camera_pose(nusc, previous_sample, camera)
        if before_previous is None:
            acceleration = 0.0
        else:
            before_time, before_translation, _ = before_previous
            before_dt = max(previous_time - before_time, 1e-6)
            before_speed = np.linalg.norm(
                previous_translation[:2] - before_translation[:2]
            ) / before_dt
            acceleration = float((speed - before_speed) / max((previous_dt + before_dt) / 2.0, 1e-6))
    translation = current_pose["translation"]
    rotation = current_pose["rotation"]
    return EgoState(
        translation_global=(float(translation[0]), float(translation[1]), float(translation[2])),
        rotation_global=(
            float(rotation[0]),
            float(rotation[1]),
            float(rotation[2]),
            float(rotation[3]),
        ),
        speed_mps=max(0.0, speed),
        acceleration_mps2=acceleration,
        yaw_rate_rps=yaw_rate,
    )


def nearby_annotation_categories(
    nusc: Any,
    sample: dict[str, Any],
    ego_translation: Iterable[float],
    radius: float,
) -> list[str]:
    ego_xy = np.asarray(list(ego_translation), dtype=np.float64)[:2]
    categories: list[str] = []
    for annotation_token in sample.get("anns", []):
        annotation = nusc.get("sample_annotation", annotation_token)
        translation = np.asarray(annotation["translation"], dtype=np.float64)[:2]
        if np.linalg.norm(translation - ego_xy) <= radius:
            category = str(annotation.get("category_name", ""))
            if category:
                categories.append(category)
    return categories


def scene_location(nusc: Any, scene: dict[str, Any]) -> str:
    if not scene.get("log_token"):
        return ""
    return str(nusc.get("log", scene["log_token"]).get("location", ""))


def _camera_metadata(nusc: Any, sample_data: dict[str, Any]) -> dict[str, Any]:
    calibrated = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    return {
        "camera_intrinsic": calibrated.get("camera_intrinsic", []),
        "camera_translation_ego": calibrated.get("translation", []),
        "camera_rotation_ego": calibrated.get("rotation", []),
        "width": sample_data.get("width"),
        "height": sample_data.get("height"),
        "is_key_frame": sample_data.get("is_key_frame", True),
    }


def process_sample(
    nusc: Any,
    sample: dict[str, Any],
    scene: dict[str, Any],
    data_config: DataConfig,
    options: PreprocessOptions,
    dataroot: Path,
    command_provider: NavigationCommandProvider,
) -> FrameRecord | None:
    sample_data, current_pose = _sample_camera_pose(nusc, sample, data_config.camera)
    future = collect_future_pose_sequence(
        nusc, sample, data_config.camera, data_config.horizon_seconds
    )
    if future is None:
        return None
    target_times = np.arange(1, data_config.num_waypoints + 1) * data_config.waypoint_interval
    trajectory = resample_future_poses(
        future,
        reference_translation=current_pose["translation"],
        reference_rotation=current_pose["rotation"],
        target_times=target_times,
        allow_extrapolation=False,
    )
    if int(trajectory.valid_mask.sum()) < options.min_valid_waypoints:
        return None
    ego_state = estimate_ego_state(nusc, sample, data_config.camera)
    location = scene_location(nusc, scene)
    categories = nearby_annotation_categories(
        nusc,
        sample,
        current_pose["translation"],
        radius=options.nearby_object_radius,
    )
    identifier = f"{scene['token']}:{sample['token']}:{data_config.camera}"
    navigation_command = command_provider.resolve(
        identifier=identifier,
        sample_token=str(sample["token"]),
        timestamp_us=int(sample_data["timestamp"]),
        location=location,
        ego_translation_global=current_pose["translation"],
        ego_rotation_global=current_pose["rotation"],
    )
    tags = navigation_command_tags(navigation_command)
    waypoints = tuple(
        Waypoint(
            time=float(time_value),
            x=float(xy[0]),
            y=float(xy[1]),
            yaw=float(yaw),
            speed=float(speed),
        )
        for time_value, xy, yaw, speed in zip(
            trajectory.times,
            trajectory.xy,
            trajectory.yaws,
            trajectory.speeds,
            strict=True,
        )
    )
    image_absolute = dataroot / sample_data["filename"]
    if not image_absolute.is_file():
        raise FileNotFoundError(f"nuScenes image is missing: {image_absolute}")
    metadata: dict[str, Any] = {
        "source": "nuScenes",
        "source_version": data_config.version,
        "command_policy": {
            "source": navigation_command.source,
            "source_ref": navigation_command.source_ref,
            "target_independent": navigation_command.target_independent,
        },
        **_camera_metadata(nusc, sample_data),
    }
    if options.include_scene_context:
        metadata.update(
            {
                "scene_name": scene.get("name", ""),
                "scene_description": scene.get("description", ""),
                "nearby_categories": sorted(set(categories)),
            }
        )
    record = FrameRecord(
        id=identifier,
        image_path=portable_path(image_absolute, dataroot),
        instruction=navigation_command.text,
        navigation_command=navigation_command,
        trajectory=TrajectoryTarget(
            waypoints=waypoints,
            valid_mask=tuple(bool(value) for value in trajectory.valid_mask),
        ),
        timestamp_us=int(sample_data["timestamp"]),
        scene_token=str(scene["token"]),
        sample_token=str(sample["token"]),
        ego_state=ego_state,
        location=location,
        camera=data_config.camera,
        tags=tags,
        metadata=metadata,
    )
    if navigation_command.source == "trajectory_oracle":
        from dataset.instructions import render_navigation_instruction
        from dataset.maneuver_sampling import ORACLE_COMMANDS, observed_maneuver

        command = ORACLE_COMMANDS[observed_maneuver(record)]
        text = render_navigation_instruction(identifier, command)
        navigation = NavigationCommand(
            command, text, "trajectory_oracle", "recorded_future_maneuver",
            target_independent=False,
        )
        record = replace(record, instruction=text, navigation_command=navigation,
                         tags=navigation_command_tags(navigation), metadata={
                             **metadata, "command_policy": {
                                 "source": "trajectory_oracle", "source_ref": navigation.source_ref,
                                 "target_independent": False,
                             },
                         })
    if data_config.cameras:
        views = extract_camera_views(nusc, sample, data_config.cameras, current_pose)
        for name, view in views.items():
            if not (dataroot / view["image_path"]).is_file():
                raise FileNotFoundError(f"Required {name} image missing: {view['image_path']}")
            features = camera_features(view, int(sample_data["timestamp"]))
            if abs(features[-1]) > data_config.max_camera_time_skew_seconds:
                raise ValueError(f"Camera {name} exceeds allowed capture-time offset")
        record = replace(record, camera_views=views)
    if data_config.collision_supervision:
        record = replace(record, obstacles=extract_obstacle_targets(
            nusc, sample, current_pose, int(sample_data["timestamp"]),
            data_config.num_waypoints, data_config.waypoint_interval,
        ))
    errors = record.validate(expected_waypoints=data_config.num_waypoints)
    if errors:
        raise ValueError(f"Invalid preprocessed record {identifier}: " + "; ".join(errors))
    return record


def preprocess(
    config: ExperimentConfig,
    options: PreprocessOptions,
) -> dict[str, list[FrameRecord]]:
    dataroot = resolve_project_path(config.data.root)
    output_dir = resolve_project_path(config.data.processed_dir)
    if not (dataroot / config.data.version).is_dir():
        downloader = (
            "dataset.download_nuscenes_trainval"
            if config.data.version == "v1.0-trainval"
            else "dataset.download_nuscenes_mini"
        )
        raise FileNotFoundError(
            f"nuScenes tables not found at {dataroot / config.data.version}. "
            f"Run `python -m {downloader}` first."
        )
    existing = [output_dir / f"{split}.jsonl" for split in ("train", "val", "test")]
    if any(path.exists() for path in existing) and not options.overwrite:
        raise FileExistsError(
            f"Processed manifests already exist under {output_dir}. Pass --overwrite to replace them."
        )
    nusc = _load_nuscenes(dataroot, config.data.version)
    annotations_path = options.navigation_commands or config.data.navigation_commands
    command_fallback = options.command_fallback or config.data.command_fallback
    command_provider = NavigationCommandProvider(
        dataroot=dataroot,
        annotations_path=annotations_path,
        fallback=command_fallback,
        lookahead_meters=config.data.map_command_lookahead_meters,
        lane_search_radius_meters=config.data.map_lane_search_radius_meters,
    )
    records: list[FrameRecord] = []
    samples_seen = 0
    scenes = sorted(nusc.scene, key=lambda value: value.get("name", value["token"]))
    progress = tqdm(total=sum(scene["nbr_samples"] for scene in scenes), desc="Preprocessing")
    try:
        for scene in scenes:
            sample_token = scene["first_sample_token"]
            while sample_token:
                sample = nusc.get("sample", sample_token)
                record = process_sample(
                    nusc,
                    sample,
                    scene,
                    config.data,
                    options,
                    dataroot,
                    command_provider,
                )
                samples_seen += 1
                if record is not None:
                    if record.obstacles is not None:
                        name = hashlib.sha256(record.id.encode("utf-8")).hexdigest()
                        sidecar = save_obstacle_sidecar(dict(record.obstacles), output_dir / "obstacles" / f"{name}.npz", output_dir)
                        record = replace(record, obstacles=sidecar)
                    records.append(record)
                progress.update(1)
                sample_token = sample.get("next", "")
                if options.max_samples is not None and samples_seen >= options.max_samples:
                    sample_token = ""
                    break
            if options.max_samples is not None and samples_seen >= options.max_samples:
                break
    finally:
        progress.close()
    if not records:
        raise RuntimeError(
            "Preprocessing produced no records. Lower --min-valid-waypoints or verify the dataset."
        )

    split_records = split_records_by_scene(
        records,
        train_fraction=config.data.train_fraction,
        val_fraction=config.data.val_fraction,
        seed=config.project.seed,
    )
    all_split_records = [item for values in split_records.values() for item in values]
    metadata: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "nuScenes",
        "dataset_version": config.data.version,
        "camera": config.data.camera,
        "cameras": config.data.cameras or [config.data.camera],
        "collision_supervision": config.data.collision_supervision,
        "coordinate_convention": {"x": "forward", "y": "left", "yaw": "counter-clockwise"},
        "horizon_seconds": config.data.horizon_seconds,
        "waypoint_interval": config.data.waypoint_interval,
        "num_waypoints": config.data.num_waypoints,
        "min_valid_waypoints": options.min_valid_waypoints,
        "nearby_object_radius": options.nearby_object_radius,
        "navigation_command_annotations": annotations_path,
        "navigation_command_fallback": command_fallback,
        "navigation_command_contract": (
            "recorded_maneuver_supervision" if command_fallback == "trajectory_oracle"
            else "target_independent"
        ),
        "map_command_lookahead_meters": config.data.map_command_lookahead_meters,
        "python": platform.python_version(),
        "fingerprint": manifest_fingerprint(all_split_records),
    }
    write_dataset_bundle(output_dir, split_records, asset_root=dataroot, metadata=metadata)
    return split_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/surround.yaml")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--min-valid-waypoints", type=int, default=4)
    parser.add_argument("--nearby-object-radius", type=float, default=40.0)
    parser.add_argument("--no-scene-context", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--navigation-commands",
        default=None,
        help="Target-independent external command JSON/JSONL; overrides data.navigation_commands",
    )
    parser.add_argument(
        "--command-fallback",
        choices=["map_context", "require_external", "trajectory_oracle"],
        default=None,
        help="Behavior when no external command exists; overrides data.command_fallback",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config, overrides=args.overrides)
    options = PreprocessOptions(
        min_valid_waypoints=args.min_valid_waypoints,
        include_scene_context=not args.no_scene_context,
        nearby_object_radius=args.nearby_object_radius,
        max_samples=args.max_samples,
        overwrite=args.overwrite,
        navigation_commands=args.navigation_commands,
        command_fallback=args.command_fallback,
    )
    splits = preprocess(config, options)
    print("Preprocessing complete:")
    for split, records in splits.items():
        print(f"  {split}: {len(records)} records")
    print(f"Output: {resolve_project_path(config.data.processed_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
