"""Local lane guidance from static nuScenes map geometry and the current ego pose."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from dataset.download_nuscenes_maps import MAP_LOCATIONS
from models.speed_adjust import AdjustedPlan

GUIDED_COMMANDS = {"follow_lane", "turn_left", "turn_right"}


def offsets(path):
    return np.diff(path, axis=0, prepend=np.zeros((1, 2)))


def lengths(path):
    return np.linalg.norm(path, axis=1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def arc_blend(path, guide, weight):
    """Change directions but preserve the planned distance in each interval."""
    delta = offsets(path)
    direction = (1 - weight) * delta + weight * offsets(guide)
    original = lengths(delta)
    norm = lengths(direction)
    ratio = np.divide(original, norm, out=np.zeros_like(norm), where=norm > 1.0e-7)
    return np.cumsum(np.where((norm > 1.0e-7)[:, None], direction * ratio[:, None], delta), axis=0)


class LaneGraph:
    def __init__(self, lines, outgoing):
        from scipy.spatial import cKDTree

        if not lines or any(
            len(p) < 2 or p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            for p in lines.values()
        ):
            raise ValueError("Map contains no usable centerlines")
        self.lines = lines
        self.outgoing = outgoing
        self.tokens = list(lines)
        counts = [len(p) for p in lines.values()]
        self.index = np.repeat(np.arange(len(counts)), counts)
        self.start = np.cumsum([0] + counts[:-1])
        self.poses = np.concatenate(list(lines.values()))
        self.tree = cKDTree(self.poses[:, :2])
        self.distance = {
            token: float(lengths(np.diff(p[:, :2], axis=0)).sum()) for token, p in lines.items()
        }

    def paths(self, token, index, need):
        """Follow valid directed connections, bounding cycles and branching at junctions."""
        segment = self.lines[token][index:]
        remaining = need - float(lengths(np.diff(segment[:, :2], axis=0)).sum())
        stack: list[tuple[tuple[str, ...], list[np.ndarray], float]] = [
            ((token,), [segment], remaining)
        ]
        for _ in range(96):
            if not stack:
                break
            visited, parts, remaining = stack.pop()
            if remaining <= 0:
                yield np.concatenate(parts)
                continue
            if len(parts) >= 12:
                continue
            end = parts[-1][-1]
            for node in self.outgoing.get(visited[-1], ()):
                if node in visited or node not in self.lines:
                    continue
                nxt = self.lines[node]
                if (
                    np.linalg.norm(nxt[0, :2] - end[:2]) > 1.5
                    or abs(wrap(nxt[0, 2] - end[2])) > 0.55
                ):
                    continue
                stack.append((visited + (node,), parts + [nxt], remaining - self.distance[node]))

    def guide(self, pose, path, command):
        total = np.cumsum(lengths(offsets(path)))
        if total[-1] < 4 or command not in GUIDED_COMMANDS:
            return None
        origin = pose[:2]
        yaw = pose[2]
        co, si = math.cos(yaw), math.sin(yaw)
        to_ego = np.array([[co, -si], [si, co]])
        dist, idx = self.tree.query(origin, k=min(48, len(self.poses)))
        best_cost = math.inf
        best = None
        seen = set()
        direction = {"turn_left": 1, "turn_right": -1}.get(command, 0)
        for error, i in zip(dist, idx, strict=True):
            if error > 2.6:
                break
            lane = int(self.index[i])
            if lane in seen:
                continue
            seen.add(lane)
            angle = abs(wrap(self.poses[i, 2] - yaw))
            if angle > 0.55:
                continue
            for line in self.paths(self.tokens[lane], int(i - self.start[lane]), float(total[-1])):
                local = (line[:, :2] - origin) @ to_ego
                step = lengths(np.diff(local, axis=0))
                arc = np.concatenate(([0.0], np.cumsum(step)))
                use = np.concatenate(([True], step > 1.0e-5))
                follow = np.column_stack([np.interp(total, arc[use], p[use]) for p in local.T])
                # Start at the actual pose, ease the lateral offset toward the lane.
                follow -= local[0] * np.exp(-total[:, None] / 10)
                end_angle = math.atan2(follow[-1, 1], follow[-1, 0])
                # Rank routes by local alignment, path agreement and turn direction.
                dev = lengths(follow - path)
                cost = 1.6 * error + 5 * angle + float(dev.mean()) + 0.1 * dev[-1]
                if direction:
                    cost += max(0, 0.32 - direction * end_angle) * 10

                if cost < best_cost:
                    best = follow
                    best_cost = cost
        if best is None or best_cost > 11:
            return None
        return best


@lru_cache(maxsize=4)
def load_graph(root: Path, location: str):
    if location not in MAP_LOCATIONS:
        raise ValueError("Unknown nuScenes map location")
    from nuscenes.map_expansion.arcline_path_utils import discretize_lane

    filename = root / "maps" / "expansion" / (location + ".json")
    data = json.loads(filename.read_text(encoding="utf-8"))
    lines = {
        k: np.asarray(discretize_lane(v, 0.5), dtype=np.float64)
        for k, v in data["arcline_path_3"].items()
        if v
    }
    return LaneGraph(
        {k: v for k, v in lines.items() if len(v) >= 2},
        {k: v["outgoing"] for k, v in data["connectivity"].items()},
    )


def guidance_weight(command: str, guide: np.ndarray) -> float:
    if command in {"turn_left", "turn_right"}:
        return 0.85
    if command == "follow_lane":
        return 0.75 if abs(math.atan2(guide[-1, 1], guide[-1, 0])) > 0.12 else 0.35
    return 0.0


@torch.inference_mode()
def guide_plan(
    plan: AdjustedPlan, pose: torch.Tensor, commands, locations, root: Path
) -> AdjustedPlan:
    """Use static lane topology only. Keep the original distances and unmodified fallback."""
    xy = plan.trajectory
    n = len(xy)
    if xy.ndim != 3 or xy.shape[1:] != (12, 2):
        raise ValueError("Expected twelve XY positions per plan")
    if len(commands) != n or len(locations) != n or pose.shape != (n, 3):
        raise ValueError("Expected one command, current map pose and location per plan")
    if not torch.isfinite(pose).all() or not torch.isfinite(xy).all():
        raise ValueError("Map guidance requires finite positions")
    if any(loc not in MAP_LOCATIONS for loc in locations):
        raise ValueError("Map guidance needs a valid nuScenes map location")
    poses = pose.detach().cpu().double().numpy()
    corrected = xy.detach().cpu().double().numpy().copy()
    used = np.zeros(n, dtype=bool)
    for i, command in enumerate(commands):
        if command not in GUIDED_COMMANDS:
            continue
        line = load_graph(root, locations[i]).guide(poses[i], corrected[i], command)
        if line is None:
            continue
        corrected[i] = arc_blend(corrected[i], line, guidance_weight(command, line))
        used[i] = True
    active = torch.as_tensor(used, device=xy.device)
    points = torch.as_tensor(corrected, device=xy.device, dtype=xy.dtype)
    d = torch.diff(points, dim=1, prepend=torch.zeros_like(points[:, :1]))
    angles = torch.atan2(d[..., 1], d[..., 0])
    moving = d.norm(dim=-1) >= 0.05
    steps = torch.arange(1, 13, device=xy.device)
    previous = torch.where(moving, steps, 0).cummax(dim=1).values
    yaw = torch.cat([torch.zeros_like(angles[:, :1]), angles], 1).gather(1, previous)
    return AdjustedPlan(
        points,
        plan.speed,
        torch.where(active[:, None], yaw, plan.yaw),
        plan.active,
        active,
        plan.profile_index,
    )
