"""Future annotated footprints for supervision only; never model observations."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from dataset.geometry import quaternion_to_matrix, quaternion_yaw


def extract_obstacle_targets(
    nusc, sample, reference_pose, reference_timestamp_us: int,
    num_waypoints: int, interval: float, max_gap_seconds: float = 0.75,
) -> dict[str, Any]:
    """Interpolate tracked boxes only between adjacent annotations, without extrapolation.

    Coordinates are fixed to the reference ego frame, not to each future ego pose.
    Include t=0 to check the first predicted segment. Keep all annotated instances,
    including actors appearing later; there is no nearest-N truncation.
    """
    grid = np.arange(num_waypoints + 1, dtype=np.float64) * interval
    cursor = nusc.get("sample", sample["prev"]) if sample.get("prev") else sample
    observations: dict[str, list[tuple[float, list[float]]]] = defaultdict(list)
    frame_times = []
    categories = {}
    reference_yaw = quaternion_yaw(reference_pose["rotation"])
    reference_translation = np.asarray(reference_pose["translation"], dtype=np.float64)
    reference_rotation = quaternion_to_matrix(reference_pose["rotation"])
    while True:
        time = (int(cursor["timestamp"]) - reference_timestamp_us) / 1_000_000.0
        frame_times.append(time)
        for token in cursor.get("anns", []):
            annotation = nusc.get("sample_annotation", token)
            xyz = (np.asarray(annotation["translation"]) - reference_translation) @ reference_rotation
            yaw = quaternion_yaw(annotation["rotation"]) - reference_yaw
            width, length, _ = annotation["size"]
            identity = str(annotation["instance_token"])
            observations[identity].append((time, [float(xyz[0]), float(xyz[1]),
                                                 float(yaw), float(length), float(width)]))
            categories[identity] = annotation.get("category_name", "unknown")
        if time >= grid[-1] or not cursor.get("next"):
            break
        cursor = nusc.get("sample", cursor["next"])
    coverage = np.zeros(len(grid), dtype=bool)
    times = np.asarray(frame_times)
    for index, time in enumerate(grid):
        right = int(np.searchsorted(times, time))
        exact = right < len(times) and abs(times[right] - time) < 1e-6
        bracket = 0 < right < len(times) and times[right] - times[right - 1] <= max_gap_seconds
        coverage[index] = exact or bracket
    agents = []
    for identity, values in sorted(observations.items()):
        times = np.asarray([item[0] for item in values])
        boxes = np.asarray([item[1] for item in values])
        boxes[:, 2] = np.unwrap(boxes[:, 2])
        result = np.zeros((len(grid), 5), dtype=np.float64)
        valid = np.zeros(len(grid), dtype=bool)
        for index, time in enumerate(grid):
            right = int(np.searchsorted(times, time))
            if right < len(times) and abs(times[right] - time) < 1e-6:
                result[index], valid[index] = boxes[right], True
            elif 0 < right < len(times) and times[right] - times[right - 1] <= max_gap_seconds:
                alpha = (time - times[right - 1]) / (times[right] - times[right - 1])
                result[index] = boxes[right - 1] * (1 - alpha) + boxes[right] * alpha
                valid[index] = True
        result[:, 2] = (result[:, 2] + np.pi) % (2 * np.pi) - np.pi
        if valid.any():
            agents.append({"instance_token": identity, "category": categories[identity],
                           "boxes": result.tolist(), "valid_mask": valid.tolist()})
    return {"source": "nuscenes_annotations", "coordinate_frame": "ego",
            "interval_seconds": interval, "observation_mask": coverage.tolist(),
            "agents": agents}


def validate_obstacle_targets(target: dict, num_waypoints: int) -> list[str]:
    errors = []
    expected = num_waypoints + 1
    interval = float(target.get("interval_seconds", 0))
    if not np.isfinite(interval) or interval <= 0:
        errors.append("obstacles.interval_seconds must be finite and positive")
    if target.get("coordinate_frame") != "ego":
        errors.append("obstacles.coordinate_frame must be ego")
    if "path" in target:
        path = Path(str(target["path"]))
        if path.is_absolute() or ".." in path.parts or path.suffix != ".npz":
            errors.append("obstacles.path must be a relative .npz path inside the processed directory")
        if target.get("num_steps") != expected or int(target.get("num_agents", -1)) < 0:
            errors.append("obstacles sidecar shape metadata is invalid")
        if len(str(target.get("sha256", ""))) != 64:
            errors.append("obstacles sidecar requires a SHA-256 digest")
        return errors
    if len(target.get("observation_mask", [])) != expected:
        errors.append("obstacles.observation_mask must include t=0 and all future steps")
    if any(type(value) is not bool for value in target.get("observation_mask", [])):
        errors.append("obstacles.observation_mask must contain booleans")
    identities = set()
    for agent in target.get("agents", []):
        identity = agent.get("instance_token")
        if not identity or identity in identities:
            errors.append("obstacles require unique nonempty instance tokens")
        identities.add(identity)
        boxes = np.asarray(agent.get("boxes", []), dtype=np.float64)
        valid = np.asarray(agent.get("valid_mask", []), dtype=bool)
        if any(type(value) is not bool for value in agent.get("valid_mask", [])):
            errors.append("obstacle valid_mask must contain booleans")
        if boxes.shape != (expected, 5) or valid.shape != (expected,):
            errors.append("obstacle boxes/masks have incompatible shapes")
        elif not np.isfinite(boxes).all() or (boxes[valid, 3:] <= 0).any():
            errors.append("obstacle boxes must be finite, with positive valid dimensions")
    return errors


def save_obstacle_sidecar(target: dict, path: str | Path, processed_dir: str | Path) -> dict[str, Any]:
    """Keep the manifest compact: arrays are loaded per sample, not copied into each worker."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    agents = target["agents"]
    steps = len(target["observation_mask"])
    boxes = np.asarray([actor["boxes"] for actor in agents], dtype=np.float32).reshape(-1, steps, 5)
    masks = np.asarray([actor["valid_mask"] for actor in agents], dtype=bool).reshape(-1, steps)
    descriptor, temporary = tempfile.mkstemp(prefix=".obstacles-", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            np.savez_compressed(
                output, boxes=boxes, valid_mask=masks,
                observation_mask=np.asarray(target["observation_mask"], dtype=bool),
                instance_tokens=np.asarray([actor["instance_token"] for actor in agents], dtype=str),
                categories=np.asarray([actor.get("category", "unknown") for actor in agents], dtype=str),
            )
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"path": destination.resolve().relative_to(Path(processed_dir).resolve()).as_posix(),
            "source": target["source"], "coordinate_frame": "ego",
            "interval_seconds": target["interval_seconds"], "num_steps": steps,
            "num_agents": len(agents), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def load_obstacle_targets(target: dict, manifest_path: str | Path, *, verify_digest: bool = False) -> dict[str, Any]:
    if "path" not in target:
        return target
    root = Path(manifest_path).resolve().parent
    path = (root / target["path"]).resolve()
    path.relative_to(root)
    if verify_digest and hashlib.sha256(path.read_bytes()).hexdigest() != target["sha256"]:
        raise ValueError(f"Collision annotation checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as source:
        boxes, masks = source["boxes"], source["valid_mask"]
        coverage = source["observation_mask"]
        identities, categories = source["instance_tokens"], source["categories"]
        expected = (target["num_agents"], target["num_steps"])
        if (boxes.shape != (*expected, 5) or masks.shape != expected
                or coverage.shape != (expected[1],) or len(identities) != expected[0]
                or len(categories) != expected[0] or masks.dtype != bool or coverage.dtype != bool):
            raise ValueError(f"Collision annotation sidecar has invalid array shapes/types: {path}")
        result = {
            "source": target["source"], "coordinate_frame": "ego",
            "interval_seconds": target["interval_seconds"], "observation_mask": coverage.tolist(),
            "agents": [{"instance_token": str(identity), "category": str(category),
                        "boxes": box.tolist(), "valid_mask": mask.tolist()}
                       for identity, category, box, mask in zip(identities, categories, boxes, masks, strict=True)],
        }
    errors = validate_obstacle_targets(result, target["num_steps"] - 1)
    if errors:
        raise ValueError(f"Invalid collision annotation {path}: {'; '.join(errors)}")
    return result
