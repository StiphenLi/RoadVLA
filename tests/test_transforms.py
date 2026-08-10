from __future__ import annotations

import math

import torch

from utils.transforms import normalize_ego_pose


def test_ego_pose_normalization_preserves_heading_periodicity():
    pose = torch.tensor([[100.0, -50.0, math.pi / 2]])
    normalized = normalize_ego_pose(pose, position_scale_meters=1000.0)
    torch.testing.assert_close(
        normalized,
        torch.tensor([[0.1, -0.05, 1.0, 0.0]]),
        atol=1e-6,
        rtol=0,
    )
