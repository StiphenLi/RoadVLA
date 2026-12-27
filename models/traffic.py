"""Retiming for caller-supplied current observations in the fixed ego frame."""

import math

import torch

from models.collision import rectangle_separation, sampled_collision_geometry
from models.speed_adjust import AdjustedPlan


def _tracks(observation, timestamp_us):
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
    return torch.tensor(rows, dtype=torch.float32)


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
    return torch.cat((path[None], points), 0)


@torch.inference_mode()
def plan_with_traffic(path: AdjustedPlan, current_speed, observation, timestamp_us, config):
    """Use only instantaneous measured boxes and inertial velocities, never logged futures."""
    if len(path.trajectory) != 1 or not math.isfinite(current_speed) or current_speed < 0:
        raise ValueError("Traffic planning requires one plan with a valid measured speed")
    tracks = _tracks(observation, timestamp_us)
    ego = torch.tensor(
        [config.ego_center_offset_meters, 0, 0, config.ego_length_meters, config.ego_width_meters]
    )
    if (rectangle_separation(ego, tracks[:, :5]) <= 0).any():
        raise ValueError("Current footprints overlap. No clear initial pose")
    boxes = tracks[:, None, :5].expand(-1, 13, -1).clone()
    boxes[:, :, :2] += tracks[:, None, 5:] * (torch.arange(13) * 0.5)[None, :, None]
    paths = _retime(path.trajectory[0].cpu().float(), current_speed)
    speed, yaw = _motion(paths)
    yaw[0] = path.yaw[0].cpu()
    n = len(paths)
    steps = torch.ones(n, 13, dtype=torch.bool)
    gap, valid, _ = sampled_collision_geometry(
        paths,
        yaw,
        boxes.expand(n, -1, -1, -1),
        steps[:, None, :].expand(n, len(tracks), 13),
        steps,
        steps[:, 1:],
        config,
    )
    clear = ~((gap <= 0) & valid).flatten(1).any(1)
    if not clear.any():
        raise ValueError("No tested speed profile clears the supplied tracks. No plan emitted")
    selected = int(clear.int().argmax())
    if not selected:
        return path, 0

    def pick(tensor):
        return tensor[selected : selected + 1].to(path.trajectory)

    return AdjustedPlan(
        pick(paths), pick(speed), pick(yaw), path.active, path.map_active, path.profile_index
    ), selected
