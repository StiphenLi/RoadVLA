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


def _retime(path, speed):
    """Preserve the route. Test nominal progress and progressively earlier braking."""
    xy = torch.cat((torch.zeros_like(path[:1]), path), 0)
    arc = torch.cat((torch.zeros(1), xy.diff(dim=0).norm(dim=-1).cumsum(0)))
    braking = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])[:, None]
    time = torch.arange(1, 13) * 0.5
    u = torch.minimum(time, speed / braking)
    stopping_distance = speed * u - 0.5 * braking * u.square()
    increments = torch.diff(
        stopping_distance, dim=1, prepend=torch.zeros_like(stopping_distance[:, :1])
    )
    distance = torch.minimum(arc.diff(), increments.clamp_min(0.0)).cumsum(1)
    upper = torch.searchsorted(arc, distance).clamp(1, 12)
    lower = upper - 1
    fraction = (distance - arc[lower]) / (arc[upper] - arc[lower]).clamp_min(1.0e-8)
    points = torch.lerp(xy[lower], xy[upper], fraction.clamp(0, 1)[..., None])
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
    delta = torch.diff(paths, dim=1, prepend=torch.zeros_like(paths[:, :1]))
    speed = 2 * delta.norm(dim=-1)
    angle = torch.atan2(delta[..., 1], delta[..., 0])
    idx = torch.where(speed >= 0.1, torch.arange(1, 13), 0).cummax(1).values
    yaw = torch.cat((torch.zeros_like(angle[:, :1]), angle), 1).gather(1, idx)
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
