from __future__ import annotations

import math

import numpy as np

from dataset.geometry import (
    PoseSequence,
    quaternion_to_matrix,
    resample_future_poses,
    transform_ego_to_global,
    transform_global_to_ego,
    yaw_to_quaternion,
)


def test_pose_transform_round_trip():
    points = np.array([[1.0, 2.0], [3.0, -4.0]])
    translation = [12.0, -3.0, 1.0]
    rotation = yaw_to_quaternion(math.pi / 3)
    global_points = transform_ego_to_global(points, translation, rotation)
    restored = transform_global_to_ego(global_points, translation, rotation)
    np.testing.assert_allclose(restored, points, atol=1e-7)


def test_quaternion_rotation_is_orthonormal():
    rotation = quaternion_to_matrix(yaw_to_quaternion(-0.72))
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-8)


def test_resample_straight_future():
    poses = PoseSequence(
        times=np.array([0.0, 0.5, 1.0, 1.5]),
        translations=np.array([[10, 4, 0], [12, 4, 0], [14, 4, 0], [16, 4, 0]], float),
        yaws=np.zeros(4),
    )
    result = resample_future_poses(
        poses,
        reference_translation=[10, 4, 0],
        reference_rotation=[1, 0, 0, 0],
        target_times=[0.5, 1.0, 1.5, 2.0],
    )
    np.testing.assert_allclose(result.xy[:3, 0], [2, 4, 6])
    np.testing.assert_allclose(result.xy[:, 1], 0)
    assert result.valid_mask.tolist() == [True, True, True, False]


def test_resample_respects_reference_yaw():
    rotation = yaw_to_quaternion(math.pi / 2)
    poses = PoseSequence(
        times=np.array([0.0, 1.0]),
        translations=np.array([[0, 0, 0], [0, 5, 0]], float),
        yaws=np.array([math.pi / 2, math.pi / 2]),
    )
    result = resample_future_poses(poses, [0, 0, 0], rotation, [1.0])
    np.testing.assert_allclose(result.xy[0], [5.0, 0.0], atol=1e-6)

