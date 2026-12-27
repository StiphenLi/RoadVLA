"""Validate the manifests together before allocating GPU memory or loading backbones."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from PIL import Image
from tqdm import tqdm

from dataset.cameras import camera_features
from dataset.maneuver_sampling import ORACLE_COMMANDS, observed_maneuver
from dataset.obstacles import load_obstacle_targets
from dataset.schema import FrameRecord
from utils.config import ExperimentConfig
from utils.paths import resolve_manifest_asset, resolve_project_path
from utils.serialization import iter_jsonl


def validate_manifests(
    config: ExperimentConfig,
    splits: Sequence[str] = ("train", "val", "test"),
    *,
    check_images: bool = False,
    require_full_corpus: bool = False,
    show_progress: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    scene_owner: dict[str, str] = {}
    id_owner: dict[str, str] = {}
    summaries: dict[str, Any] = {}
    dataset_root = resolve_project_path(config.data.root)
    for split in splits:
        path = resolve_project_path(getattr(config.data, f"{split}_manifest"))
        records = (FrameRecord.from_dict(value) for value in iter_jsonl(path))
        record_count = 0
        commands: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        annotated = 0
        scenes = set()
        for record in tqdm(
            records, desc=f"Checking {split} records", unit="record", mininterval=1, disable=not show_progress
        ):
            record_count += 1
            prefix = f"{split}:{record.id}"
            errors.extend(f"{prefix}: {error}" for error in record.validate(config.data.num_waypoints))
            if record.id in id_owner:
                errors.append(f"{prefix}: duplicate record id (also in {id_owner[record.id]})")
            if record.split != split:
                errors.append(f"{prefix}: record split is {record.split!r}")
            if not record.scene_token or not record.sample_token:
                errors.append(f"{prefix}: scene_token and sample_token are required")
            previous = scene_owner.setdefault(record.scene_token, split)
            if previous != split:
                errors.append(f"{prefix}: scene is shared with {previous} (data leakage)")
            previous = id_owner.setdefault(record.id, split)
            if previous != split:
                errors.append(f"{prefix}: id is shared with {previous}")
            if record.camera != config.data.camera:
                errors.append(f"{prefix}: camera differs from config")
            version = record.metadata.get("source_version")
            if version is not None and version != config.data.version:
                errors.append(f"{prefix}: source_version={version!r} differs from config")
            if len(record.trajectory.waypoints) != config.data.num_waypoints:
                errors.append(f"{prefix}: wrong number of waypoints")
            for index, waypoint in enumerate(record.trajectory.waypoints):
                if not math.isclose(
                    waypoint.time, (index + 1) * config.data.waypoint_interval, abs_tol=1e-5
                ):
                    errors.append(f"{prefix}: waypoint timestamps differ from config")
                    break
            ego = record.ego_state
            if not all(math.isfinite(value) for value in (
                *ego.translation_global, *ego.rotation_global,
                ego.acceleration_mps2, ego.yaw_rate_rps,
            )) or sum(value * value for value in ego.rotation_global) < 1e-12:
                errors.append(f"{prefix}: invalid ego pose or motion state")
            sizes = {}
            paths = [record.image_path]
            if config.data.cameras:
                paths = []
                for camera in config.data.cameras:
                    view = record.camera_views.get(camera)
                    if view is None:
                        errors.append(f"{prefix}: missing required camera {camera}; reprocess data")
                        continue
                    features = camera_features(view, record.timestamp_us)
                    if abs(features[-1]) > config.data.max_camera_time_skew_seconds:
                        errors.append(f"{prefix}: excessive timestamp offset for {camera}")
                    paths.append(view["image_path"])
                    sizes[view["image_path"]] = view["width"], view["height"]
            seen = set()
            for relative in paths:
                image = resolve_manifest_asset(relative, path, dataset_root)
                if image in seen:
                    errors.append(f"{prefix}: duplicate camera image: {image}")
                seen.add(image)
                if not image.is_file() or image.stat().st_size == 0:
                    errors.append(f"{prefix}: missing or empty image: {image}")
                elif check_images:
                    try:
                        with Image.open(image) as source:
                            if relative in sizes and source.size != sizes[relative]:
                                errors.append(f"{prefix}: image dimensions differ from calibration: {image}")
                            source.convert("RGB").load()
                    except (OSError, ValueError) as error:
                        errors.append(f"{prefix}: unreadable image: {error}")
            if config.data.collision_supervision:
                target = record.obstacles
                if target is None:
                    errors.append(f"{prefix}: missing collision targets; reprocess data")
                else:
                    target = load_obstacle_targets(dict(target), path, verify_digest=True)
                    if not math.isclose(target["interval_seconds"], config.data.waypoint_interval, abs_tol=1e-6):
                        errors.append(f"{prefix}: obstacle time grid differs from config")
                    if not any(observed and valid for observed, valid in zip(
                        target["observation_mask"][1:], record.trajectory.valid_mask, strict=True,
                    )):
                        errors.append(f"{prefix}: no observed valid future collision timestamp")
                    annotated += 1
            command = (
                ORACLE_COMMANDS[observed_maneuver(record)]
                if config.data.use_trajectory_oracle_commands
                else record.navigation_command.command_type
            )
            commands[command] += 1
            sources["trajectory_oracle" if config.data.use_trajectory_oracle_commands else record.navigation_command.source] += 1
            maneuver = observed_maneuver(record)
            if (command == "turn_left" and maneuver == "right_turn") or (
                command == "turn_right" and maneuver == "left_turn"
            ):
                errors.append(f"{prefix}: navigation command contradicts the recorded turn")
            scenes.add(record.scene_token)
        summaries[split] = {
            "records": record_count, "scenes": len(scenes), "commands": dict(commands),
            "command_sources": dict(sources), "collision_annotated_records": annotated,
            "cameras": config.data.cameras or [config.data.camera],
        }
        if not record_count:
            errors.append(f"{split}: empty manifest: {path}")
    if require_full_corpus and config.data.version == "v1.0-trainval":
        scene_path = dataset_root / config.data.version / "scene.json"
        official_scenes = {row["token"] for row in json.loads(scene_path.read_text(encoding="utf-8"))}
        if len(official_scenes) != 850:
            errors.append(f"trainval metadata has {len(official_scenes)} scenes; expected 850")
        if set(scene_owner) != official_scenes:
            errors.append(
                "Manifests do not cover exactly the trainval scenes: "
                f"{len(official_scenes - set(scene_owner))} missing, "
                f"{len(set(scene_owner) - official_scenes)} unexpected. "
                "Reprocess without --max-samples."
            )
    if errors:
        raise ValueError(
            f"Dataset preflight failed ({len(errors)} error(s)):\n- " + "\n- ".join(errors[:20])
        )
    return summaries
