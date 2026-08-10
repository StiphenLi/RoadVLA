"""Geometry utilities with no dependency on the nuScenes devkit.

nuScenes stores rotations as quaternions in `(w, x, y, z)` order and poses in a global
frame. These helpers transform future ego poses into the current ego coordinate frame and
resample irregular pose sequences onto the fixed action horizon expected by the model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

FloatSequence = Sequence[float] | np.ndarray


def normalize_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def normalize_quaternion(quaternion: FloatSequence) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    if value.shape != (4,):
        raise ValueError(f"Quaternion must have shape (4,), got {value.shape}")
    norm = np.linalg.norm(value)
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero")
    return value / norm


def quaternion_conjugate(quaternion: FloatSequence) -> np.ndarray:
    w, x, y, z = normalize_quaternion(quaternion)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quaternion_multiply(left: FloatSequence, right: FloatSequence) -> np.ndarray:
    w1, x1, y1, z1 = normalize_quaternion(left)
    w2, x2, y2, z2 = normalize_quaternion(right)
    result = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return normalize_quaternion(result)


def quaternion_to_matrix(quaternion: FloatSequence) -> np.ndarray:
    w, x, y, z = normalize_quaternion(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_yaw(quaternion: FloatSequence) -> float:
    w, x, y, z = normalize_quaternion(quaternion)
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(sin_yaw, cos_yaw))


def yaw_to_quaternion(yaw: float) -> np.ndarray:
    half = yaw / 2.0
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def transform_global_to_ego(
    points_global: np.ndarray,
    ego_translation_global: FloatSequence,
    ego_rotation_global: FloatSequence,
) -> np.ndarray:
    points = np.asarray(points_global, dtype=np.float64)
    original_shape = points.shape
    if original_shape[-1] not in {2, 3}:
        raise ValueError(f"Points must end in dimension 2 or 3, got {original_shape}")
    if original_shape[-1] == 2:
        points = np.concatenate([points, np.zeros((*original_shape[:-1], 1))], axis=-1)
    translation = np.asarray(ego_translation_global, dtype=np.float64)
    rotation = quaternion_to_matrix(ego_rotation_global)
    local = (points - translation) @ rotation
    return local[..., : original_shape[-1]]


def transform_ego_to_global(
    points_ego: np.ndarray,
    ego_translation_global: FloatSequence,
    ego_rotation_global: FloatSequence,
) -> np.ndarray:
    points = np.asarray(points_ego, dtype=np.float64)
    original_shape = points.shape
    if original_shape[-1] not in {2, 3}:
        raise ValueError(f"Points must end in dimension 2 or 3, got {original_shape}")
    if original_shape[-1] == 2:
        points = np.concatenate([points, np.zeros((*original_shape[:-1], 1))], axis=-1)
    translation = np.asarray(ego_translation_global, dtype=np.float64)
    rotation = quaternion_to_matrix(ego_rotation_global)
    global_points = points @ rotation.T + translation
    return global_points[..., : original_shape[-1]]


def finite_difference(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if len(values) != len(times):
        raise ValueError("values and times must have equal length")
    if len(values) < 2:
        return np.zeros_like(values)
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
    result = np.empty_like(values)
    result[0] = (values[1] - values[0]) / (times[1] - times[0])
    result[-1] = (values[-1] - values[-2]) / (times[-1] - times[-2])
    if len(values) > 2:
        denominator = times[2:] - times[:-2]
        shape = (-1,) + (1,) * (values.ndim - 1)
        result[1:-1] = (values[2:] - values[:-2]) / denominator.reshape(shape)
    return result


@dataclass(frozen=True)
class PoseSequence:
    times: np.ndarray
    translations: np.ndarray
    yaws: np.ndarray

    def validate(self) -> None:
        if self.times.ndim != 1:
            raise ValueError("times must be a 1D array")
        if self.translations.shape != (len(self.times), 3):
            raise ValueError("translations must have shape [T, 3]")
        if self.yaws.shape != (len(self.times),):
            raise ValueError("yaws must have shape [T]")
        if len(self.times) < 2:
            raise ValueError("pose sequence requires at least two poses")
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("pose sequence times must be strictly increasing")


@dataclass(frozen=True)
class ResampledTrajectory:
    times: np.ndarray
    xy: np.ndarray
    yaws: np.ndarray
    speeds: np.ndarray
    valid_mask: np.ndarray


def unwrap_angles(angles: np.ndarray) -> np.ndarray:
    return np.unwrap(np.asarray(angles, dtype=np.float64))


def resample_future_poses(
    poses: PoseSequence,
    reference_translation: FloatSequence,
    reference_rotation: FloatSequence,
    target_times: Iterable[float],
    allow_extrapolation: bool = False,
) -> ResampledTrajectory:
    poses.validate()
    target = np.asarray(list(target_times), dtype=np.float64)
    if target.ndim != 1 or len(target) == 0:
        raise ValueError("target_times must be a non-empty 1D sequence")
    if np.any(target <= 0) or np.any(np.diff(target) <= 0):
        raise ValueError("target_times must be positive and strictly increasing")

    local_xyz = transform_global_to_ego(
        poses.translations,
        ego_translation_global=reference_translation,
        ego_rotation_global=reference_rotation,
    )
    reference_yaw = quaternion_yaw(reference_rotation)
    local_yaws = unwrap_angles(poses.yaws) - reference_yaw
    local_yaws = unwrap_angles(local_yaws)

    minimum, maximum = poses.times[0], poses.times[-1]
    valid = (target >= minimum) & (target <= maximum)
    clipped = np.clip(target, minimum, maximum) if not allow_extrapolation else target

    xy = np.column_stack(
        [
            np.interp(clipped, poses.times, local_xyz[:, 0]),
            np.interp(clipped, poses.times, local_xyz[:, 1]),
        ]
    )
    yaws = np.interp(clipped, poses.times, local_yaws)
    yaws = np.asarray(normalize_angle(yaws), dtype=np.float64)

    augmented_times = np.concatenate([[0.0], target])
    augmented_xy = np.vstack([np.zeros((1, 2), dtype=np.float64), xy])
    segment_distance = np.linalg.norm(np.diff(augmented_xy, axis=0), axis=-1)
    segment_dt = np.diff(augmented_times)
    speeds = segment_distance / np.maximum(segment_dt, 1e-6)

    return ResampledTrajectory(
        times=target,
        xy=xy.astype(np.float32),
        yaws=np.asarray(yaws, dtype=np.float32),
        speeds=speeds.astype(np.float32),
        valid_mask=valid,
    )


def trajectory_curvature(xy: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    points = np.asarray(xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("xy must have shape [T, 2]")
    if len(points) < 3:
        return np.zeros(len(points), dtype=np.float64)
    dx = np.gradient(points[:, 0])
    dy = np.gradient(points[:, 1])
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    numerator = np.abs(dx * ddy - dy * ddx)
    denominator = np.power(dx * dx + dy * dy + epsilon, 1.5)
    return numerator / denominator


def heading_from_xy(xy: np.ndarray) -> np.ndarray:
    """Derive waypoint headings from ego-frame positions."""
    points = np.asarray(xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("xy must have shape [T, 2] with at least one waypoint")
    previous = np.vstack([np.zeros((1, 2)), points[:-1]])
    delta = points - previous
    headings = np.arctan2(delta[:, 1], delta[:, 0])
    stationary = np.linalg.norm(delta, axis=-1) < 1e-3
    for index in range(1, len(headings)):
        if stationary[index]:
            headings[index] = headings[index - 1]
    return np.asarray(normalize_angle(headings), dtype=np.float64)


def lateral_longitudinal_errors(prediction: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.shape[-1] != 2:
        raise ValueError("prediction and target must have identical shape [..., T, 2]")
    previous = np.concatenate([np.zeros_like(target[..., :1, :]), target[..., :-1, :]], axis=-2)
    tangent = target - previous
    norms = np.linalg.norm(tangent, axis=-1, keepdims=True)
    forward = tangent / np.maximum(norms, 1e-6)
    default_forward = np.zeros_like(forward[..., 0, :])
    default_forward[..., 0] = 1.0
    previous_forward = default_forward
    for index in range(forward.shape[-2]):
        moving = norms[..., index, :] > 1e-6
        forward[..., index, :] = np.where(moving, forward[..., index, :], previous_forward)
        previous_forward = forward[..., index, :]
    left = np.stack([-forward[..., 1], forward[..., 0]], axis=-1)
    error = prediction - target
    longitudinal = np.sum(error * forward, axis=-1)
    lateral = np.sum(error * left, axis=-1)
    return lateral, longitudinal
