"""Ordered nuScenes views and calibrated camera features, independent of the devkit."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from dataset.geometry import quaternion_to_matrix

NUSCENES_CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)
CAMERA_FEATURE_DIM = 22


def camera_features(view: Mapping[str, Any], reference_timestamp_us: int) -> list[float]:
    """3 translations / 10 m, 9 rotation entries, 9 normalized intrinsics, 1 time offset.

    ego_from_camera already accounts for the ego pose at each camera's capture time.
    Intrinsics must correspond to the original image before its square resize.
    """
    transform = np.asarray(view["ego_from_camera"], dtype=np.float64)
    intrinsic = np.asarray(view["intrinsic"], dtype=np.float64).copy()
    width, height = view["width"], view["height"]
    if any(type(v) is not int for v in (width, height, reference_timestamp_us, view["timestamp_us"])):
        raise ValueError("Expected integer image dimensions and timestamps in microseconds")
    if transform.shape != (4, 4) or intrinsic.shape != (3, 3) or min(width, height) <= 0:
        raise ValueError("Invalid camera transform, intrinsics or image dimensions")
    if not np.isfinite(transform).all() or not np.isfinite(intrinsic).all():
        raise ValueError("Camera calibration must be finite")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)):
        raise ValueError("ego_from_camera must be a rigid transform")
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Camera focal lengths must be positive")
    if not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-6) or np.linalg.det(intrinsic) <= 0:
        raise ValueError("Expected a nonsingular camera intrinsic matrix with last row [0, 0, 1]")
    intrinsic[0] /= width
    intrinsic[1] /= height
    offset = (int(view["timestamp_us"]) - reference_timestamp_us) / 1_000_000.0
    return np.concatenate([
        transform[:3, 3] / 10.0, rotation.reshape(-1), intrinsic.reshape(-1), [offset],
    ]).astype(np.float32).tolist()


def extract_camera_views(nusc, sample, cameras, reference_pose) -> dict[str, dict[str, Any]]:
    """Transform camera extrinsics to one common ego frame (including capture-time motion)."""
    reference = np.eye(4)
    reference[:3, :3] = quaternion_to_matrix(reference_pose["rotation"])
    reference[:3, 3] = reference_pose["translation"]
    ego_from_global = np.linalg.inv(reference)
    views = {}
    for name in cameras:
        if name not in sample["data"]:
            raise ValueError(f"Missing required camera {name} in sample {sample['token']}")
        data = nusc.get("sample_data", sample["data"][name])
        pose = nusc.get("ego_pose", data["ego_pose_token"])
        calibrated = nusc.get("calibrated_sensor", data["calibrated_sensor_token"])
        global_from_ego = np.eye(4)
        global_from_ego[:3, :3] = quaternion_to_matrix(pose["rotation"])
        global_from_ego[:3, 3] = pose["translation"]
        ego_from_camera = np.eye(4)
        ego_from_camera[:3, :3] = quaternion_to_matrix(calibrated["rotation"])
        ego_from_camera[:3, 3] = calibrated["translation"]
        views[name] = {
            "image_path": str(data["filename"]), "timestamp_us": int(data["timestamp"]),
            "intrinsic": calibrated["camera_intrinsic"],
            "ego_from_camera": (ego_from_global @ global_from_ego @ ego_from_camera).tolist(),
            "width": int(data["width"]), "height": int(data["height"]),
        }
    return views
