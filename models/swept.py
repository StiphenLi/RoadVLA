"""Interval checks for fixed-heading, constant-velocity external tracks.

The published nuScenes score remains a sampled annotation metric. This module is
only used at planning time for the optional input of measured actor tracks.
"""

import math

import numpy as np
import torch


def _basis(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)


def _possible(center, step, angle, turn, actors, config, margin):
    """Intersect time intervals of overlap on four fixed separating axes."""
    ego = _basis(angle)
    other = _basis(actors[:, 2])
    axes = np.concatenate((ego, other), axis=1)
    offset = config.ego_center_offset_meters
    half = np.array([config.ego_length_meters, config.ego_width_meters]) * 0.5
    radii = np.abs(axes @ ego.transpose(0, 2, 1)) @ half
    radii += (np.abs(axes @ other.transpose(0, 2, 1)) @ (actors[:, 3:5, None] * 0.5))[..., 0]
    # Freeze orientation at the midpoint. Each corner moves by at most its
    # radius about the pose origin times half the absolute angular change.
    radius = math.hypot(half[0] + abs(offset), half[1])
    bound = radius * np.abs(turn[:, None]) * 0.5
    radii += margin + 1e-8
    origin = center - offset * ego[:, 0]
    gap = (axes @ origin[..., None])[..., 0]
    delta = (axes @ step[..., None])[..., 0]
    at_midpoint = (np.abs(gap) <= radii).all(axis=1)
    # Relative time runs from -0.5 to +0.5. On each axis solve
    # |gap + t * delta| <= expanded radius, including touching.
    expanded = radii + bound
    still = np.abs(delta) < 1e-12
    moving = np.where(still, 1.0, delta)
    t0, t1 = (-expanded - gap) / moving, (expanded - gap) / moving
    enter = np.where(still, -0.5, np.minimum(t0, t1)).max(axis=1)
    leave = np.where(still, 0.5, np.maximum(t0, t1)).min(axis=1)
    possible = (np.maximum(enter, -0.5) <= np.minimum(leave, 0.5)) & (
        ~still | (np.abs(gap) <= expanded + 1e-12)
    ).all(axis=1)
    return possible, at_midpoint


def blocked_intervals(paths, yaw, tracks, config, *, margin=0.0):
    """Return a CPU mask per candidate and half-second interval, including t=0."""
    xy = paths.detach().cpu().double().numpy()
    headings = yaw.detach().cpu().double().numpy()
    actors = tracks.detach().cpu().double().numpy()
    if (
        xy.ndim != 3 or xy.shape[1:] != (12, 2) or headings.shape != xy.shape[:2]
        or actors.ndim != 2 or actors.shape[1] != 7 or not 1 <= len(actors) <= 256
        or not all(np.isfinite(x).all() for x in (xy, headings, actors))
        or (actors[:, 3:5] <= 0).any() or not math.isfinite(margin) or margin < 0
    ):
        raise ValueError("Invalid trajectory or actor geometry for interval checks")
    result = np.zeros(headings.shape, dtype=bool)
    displacement = np.diff(xy, axis=1, prepend=np.zeros_like(xy[:, :1]))
    raw = np.diff(headings, axis=1, prepend=np.zeros_like(headings[:, :1]))
    rotation = np.arctan2(np.sin(raw), np.cos(raw))
    mid = np.arange(12) * 0.5 + 0.25
    centers = actors[None, :, :2] + mid[:, None, None] * actors[None, :, 5:]
    center = centers[None] - (xy - displacement / 2)[:, :, None]
    step = actors[None, None, :, 5:] / 2 - displacement[:, :, None]
    # Cull distant pairs before building per-actor axes.
    extent = math.hypot(
        config.ego_length_meters / 2 + abs(config.ego_center_offset_meters),
        config.ego_width_meters / 2,
    )
    reach = extent + np.linalg.norm(actors[:, 3:5], axis=-1) / 2 + 2 * margin + 1e-7
    i, j, k = np.nonzero(
        np.linalg.norm(center, axis=-1) <= reach + np.linalg.norm(step, axis=-1) / 2
    )
    center, step = center[i, j, k], step[i, j, k]
    turn = rotation[i, j]
    angle = headings[i, j] - turn / 2
    # Constant headings need only one pass. Subdivide ambiguous rotating
    # intervals to ~2 ms and conservatively reject any unresolved overlap.
    for depth in range(9):
        if not len(i):
            break
        possible, overlap = _possible(center, step, angle, turn, actors[k], config, margin)
        hit = possible & (overlap | (turn == 0) | (depth == 8))
        result[i[hit], j[hit]] = True
        keep = possible & ~result[i, j]
        if not keep.any():
            break
        i, j, k = (np.tile(index[keep], 2) for index in (i, j, k))
        left, right = center[keep] - step[keep] / 4, center[keep] + step[keep] / 4
        center = np.concatenate((left, right))
        angle = np.concatenate((angle[keep] - turn[keep] / 4, angle[keep] + turn[keep] / 4))
        step = np.tile(step[keep] / 2, (2, 1))
        turn = np.tile(turn[keep] / 2, 2)
    return torch.from_numpy(result)
