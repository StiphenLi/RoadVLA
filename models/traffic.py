"""Retiming for caller-supplied current observations in the fixed ego frame."""

import math

import torch

from models.collision import rectangle_separation
from models.speed_adjust import AdjustedPlan
from models.swept import blocked_intervals


def parse_tracks(observation, timestamp_us) -> torch.Tensor:
    """Validate measured actor states before loading a model or planning."""
    if (
        not isinstance(observation, dict)
        or set(observation) != {"timestamp_us", "actors"}
        or type(timestamp_us) is not int
        or type(observation["timestamp_us"]) is not int
        or observation["timestamp_us"] != timestamp_us
    ):
        raise ValueError("Supply current actors at the reference timestamp only")
    actors = observation["actors"]
    if not isinstance(actors, list) or not 1 <= len(actors) <= 256:
        raise ValueError("Expected 1 to 256 current actors")
    fields = ("x", "y", "yaw", "length", "width", "vx", "vy")
    rows = []
    for actor in actors:
        if not isinstance(actor, dict) or set(actor) != set(fields):
            raise ValueError(f"Expected exactly {fields} for each current actor")
        row = [actor[k] for k in fields]
        if (
            any(type(x) not in (float, int) or not math.isfinite(x) for x in row)
            or min(row[3:5]) <= 0
        ):
            raise ValueError("Expected finite observations and positive actor dimensions")
        rows.append(row)
    tracks = torch.tensor(rows, dtype=torch.float32)
    if not torch.isfinite(tracks).all() or (tracks[:, 3:5] <= 0).any():
        raise ValueError("Actor geometry exceeds the supported numeric range")
    return tracks


def _route(path):
    xy = torch.cat((torch.zeros_like(path[:1]), path), 0)
    arc = torch.cat((path.new_zeros(1), xy.diff(dim=0).norm(dim=-1).cumsum(0)))
    return xy, arc


def _sample(xy, arc, distance):
    upper = torch.searchsorted(arc, distance).clamp(1, 12)
    lower = upper - 1
    fraction = (distance - arc[lower]) / (arc[upper] - arc[lower]).clamp_min(1.0e-8)
    return torch.lerp(xy[lower], xy[upper], fraction.clamp(0, 1)[..., None])


def _motion(paths):
    delta = torch.diff(paths, dim=1, prepend=torch.zeros_like(paths[:, :1]))
    speed = 2 * delta.norm(dim=-1)
    angle = torch.atan2(delta[..., 1], delta[..., 0])
    idx = torch.where(speed >= 0.1, torch.arange(1, 13), 0).cummax(1).values
    yaw = torch.cat((torch.zeros_like(angle[:, :1]), angle), 1).gather(1, idx)
    return speed, yaw


def _approach(arc, speed, budget, brake):
    """Keep the longest feasible prefix, then coast and brake along the route."""
    dt = 0.5
    for i, step in enumerate(arc.diff().tolist()):
        remaining = budget - float(arc[i])
        target = step / dt
        if step + target * target / (2 * brake) <= remaining:
            speed = target
            continue
        # Solve v*dt + v²/(2*b) = remaining. If that speed requires slowing
        # down now, start braking within this interval from the previous speed.
        cruise = math.sqrt((brake * dt) ** 2 + 2 * brake * remaining) - brake * dt
        speed = max(speed, cruise)
        delay = max(0.0, remaining / speed - speed / (2 * brake)) if speed else 0.0
        times = torch.arange(1, len(arc) - i, dtype=arc.dtype) * dt
        braking = (times - delay).clamp(0, speed / brake)
        distance = speed * (times.clamp_max(delay) + braking) - 0.5 * brake * braking.square()
        intervals = distance.diff(prepend=distance.new_zeros(1)).clamp_min(0)
        # Respect earlier limits, even when a nominal segment is stationary.
        advance = torch.minimum(arc[i:].diff(), intervals).cumsum(0)
        return torch.cat((arc[1 : i + 1], (arc[i] + advance).clamp_max(budget)))
    return None


@torch.inference_mode()
def plan_for_stop_line(path: AdjustedPlan, current_speed, distance_m, config):
    """Constrain progress to a caller-supplied station on the current route."""
    if path.trajectory.shape != (1, 12, 2) or not torch.isfinite(path.trajectory).all():
        raise ValueError("Expected one finite six-second plan")
    if not math.isfinite(current_speed) or current_speed < 0:
        raise ValueError("A stop line requires a valid measured speed")
    if not math.isfinite(distance_m) or distance_m <= 0:
        raise ValueError("Stop line distance must be finite and positive")
    radius = math.hypot(
        abs(config.ego_center_offset_meters) + config.ego_length_meters / 2,
        config.ego_width_meters / 2,
    )
    buffer = 1.0
    budget = distance_m - radius - buffer
    if budget < 0 or current_speed * current_speed > 10.0 * budget:
        raise ValueError("Stop line too close for the footprint, margin and 5 m/s² braking limit")
    brake = max(2.0, current_speed * current_speed / (2 * budget)) if budget else 2.0
    xy, arc = _route(path.trajectory[0].cpu().double())
    stations = _approach(arc, current_speed, budget, brake)
    info = {
        "distance_m": distance_m,
        "footprint_radius_m": radius,
        "buffer_m": buffer,
        "max_travel_m": budget,
        "applied": stations is not None,
        "braking_envelope_mps2": brake if stations is not None else None,
    }
    if stations is None:
        return path, info
    points = _sample(xy, arc, stations)[None].to(path.trajectory)
    speed, yaw = _motion(points.cpu())
    return AdjustedPlan(
        points, speed.to(points), yaw.to(points), path.active, path.map_active, path.profile_index
    ), info


def _retime(path, speed):
    """Preserve the route. Test nominal progress and progressively earlier braking."""
    xy, arc = _route(path)
    braking = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])[:, None]
    time = torch.arange(1, 13) * 0.5
    u = torch.minimum(time, speed / braking)
    stopping_distance = speed * u - 0.5 * braking * u.square()
    increments = torch.diff(
        stopping_distance, dim=1, prepend=torch.zeros_like(stopping_distance[:, :1])
    )
    distance = torch.minimum(arc.diff(), increments.clamp_min(0.0)).cumsum(1)
    points = _sample(xy, arc, distance)
    return torch.cat((path[None], points), 0), distance


def _resume(path, distance, earliest, tracks, current_speed, config):
    """Keep the chosen braking prefix, then approach nominal speed from below."""
    if earliest >= 12:
        return None
    xy, arc = _route(path)
    attempts = torch.arange(earliest, 12)
    increments = distance.diff(prepend=distance.new_zeros(1)).expand(len(attempts), -1).clone()
    for j in range(earliest, 12):
        # At most +2 m/s² over 0.5 s means +0.5 m of travel per interval.
        # Speeds use endpoint displacement. On bends it is shorter than
        # the distance measured along the polyline.
        end = increments[:, :j].sum(1)
        start = end - increments[:, j - 1]
        previous = (_sample(xy, arc, end) - _sample(xy, arc, start)).norm(dim=1)
        step = torch.minimum(previous + 0.5, arc[j + 1] - arc[j])
        increments[:, j] = torch.where(attempts <= j, step, increments[:, j])
    points = _sample(xy, arc, increments.cumsum(1))
    speed, yaw = _motion(points)
    change = 2 * speed.diff(dim=1, prepend=speed.new_full((len(attempts), 1), current_speed))
    feasible = ((change >= -5.0001) & (change <= 3.0001)).all(1)
    after = torch.arange(12)[None, :] >= attempts[:, None]
    feasible &= (~after | (change <= 2.0001)).all(1)
    feasible &= (speed <= 2 * arc.diff() + 1e-5).all(1)
    feasible &= (speed.sum(1) * 0.5 > distance[-1] + 1e-3)
    feasible &= ~blocked_intervals(points, yaw, tracks, config, margin=0.5).any(1)
    if not feasible.any():
        return None
    winner = int(feasible.int().argmax())
    return points[winner], speed[winner], yaw[winner], float(attempts[winner]) * 0.5


@torch.inference_mode()
def traffic_decision(
    path: AdjustedPlan, current_speed, tracks, config, *, resume_after_yield=False
):
    """Check all tracks and optionally recover progress after the conflict interval."""
    if (
        path.trajectory.shape != (1, 12, 2) or path.yaw.shape != (1, 12)
        or not torch.isfinite(path.trajectory).all() or not torch.isfinite(path.yaw).all()
        or not math.isfinite(current_speed) or current_speed < 0
    ):
        raise ValueError("Traffic planning requires one plan with a valid measured speed")
    ego = torch.tensor(
        [config.ego_center_offset_meters, 0, 0, config.ego_length_meters, config.ego_width_meters]
    )
    if (rectangle_separation(ego, tracks[:, :5]) <= 0).any():
        raise ValueError("Current footprints overlap. No clear initial pose")
    nominal = path.trajectory[0].cpu().float()
    paths, stations = _retime(nominal, current_speed)
    speed, yaw = _motion(paths)
    yaw[0] = path.yaw[0].cpu()
    blocked = blocked_intervals(paths, yaw, tracks, config)
    clear = ~blocked.any(1)
    if not clear.any():
        raise ValueError("No tested speed profile clears the supplied tracks. No plan emitted")
    selected = int(clear.int().argmax())
    info: dict[str, int | float | None] = {
        "actors": len(tracks),
        "braking_profile_mps2": selected,
        "resume_after_s": None,
    }
    if not selected:
        return path, info
    chosen = paths[selected], speed[selected], yaw[selected]
    stationary = (tracks[:, 5:] == 0).all(1)
    if resume_after_yield and stationary.any():
        # An unrelated moving track must not trigger recovery from a fixed blockage.
        resume_after_yield = not blocked_intervals(
            paths[:1], yaw[:1], tracks[stationary], config
        ).any()
    if resume_after_yield:
        earliest = int(torch.where(blocked[0])[0][-1]) + 1
        recovery = _resume(nominal, stations[selected - 1], earliest, tracks, current_speed, config)
        if recovery is not None:
            chosen = recovery[:3]
            info["resume_after_s"] = recovery[3]
    points, velocity, angles = (v[None].to(path.trajectory) for v in chosen)
    return AdjustedPlan(
        points, velocity, angles, path.active, path.map_active, path.profile_index
    ), info


def plan_with_traffic(path: AdjustedPlan, current_speed, observation, timestamp_us, config):
    """Preserve the braking-only API for callers that consume a profile index."""
    tracks = parse_tracks(observation, timestamp_us)
    plan, info = traffic_decision(path, current_speed, tracks, config)
    return plan, info["braking_profile_mps2"]
