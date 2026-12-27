"""Estimate motion strictly from the current CAM_FRONT pose and its predecessors."""

import json
import math
from pathlib import Path

from dataset.geometry import quaternion_yaw


def _records(path: Path):
    """Stream a nuScenes array of objects without retaining the entire sensor table."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buf = ""
        separator = "["
        while True:
            chunk = stream.read(1024 * 1024)
            buf += chunk
            pos = 0
            while pos < len(buf):
                if buf[pos].isspace():
                    pos += 1
                elif buf[pos] == "]" and separator in {",", "first"}:
                    if buf[pos + 1 :].strip() or any(line.strip() for line in stream):
                        raise ValueError(f"Trailing data in {path}")
                    return
                elif separator in {"[", ","}:
                    if buf[pos] != separator:
                        raise ValueError(f"Expected {separator} in {path}")
                    pos += 1
                    separator = "first" if separator == "[" else "object"
                else:
                    if buf[pos] != "{":
                        raise ValueError(f"Expected an object in {path}")
                    try:
                        item, pos = decoder.raw_decode(buf, pos)
                    except json.JSONDecodeError:
                        if not chunk or len(buf) - pos > 1024 * 1024:
                            raise
                        break
                    yield item
                    separator = ","
            buf = buf[pos:]
            if not chunk:
                raise ValueError(f"Truncated array in {path}")


def _measure(start, links, poses):
    # Two camera intervals for velocity and six earlier intervals for a stable baseline.
    history: list[tuple[int, float, float, float]] = []
    token = start
    while token and len(history) < 9:
        pose, token = links[token]
        point = poses[pose]
        if history and not 0 < history[-1][0] - point[0] < 160_000:
            break
        history.append(point)
    if len(history) < 3:
        return None
    now, previous = history[0], history[2]
    dt = (now[0] - previous[0]) * 1e-6
    speed = math.dist(now[1:3], previous[1:3]) / dt
    turn = math.remainder(now[3] - previous[3], 2 * math.pi)
    result = {"speed_mps": speed, "yaw_rate_rps": turn / dt}
    if len(history) >= 5:
        # Compare the last four intervals of travel to the midpoint body heading.
        # This removes the rotation of the vehicle during the measurement window.
        past = history[4]
        course = math.atan2(now[2] - past[2], now[1] - past[1])
        half_turn = math.remainder(now[3] - past[3], 2 * math.pi) / 2
        result["course_offset_rad"] = math.remainder(course - now[3] + half_turn, 2 * math.pi)
    if len(history) == 9:
        earlier = history[8]
        span = (previous[0] - earlier[0]) * 1e-6
        past_speed = math.dist(previous[1:3], earlier[1:3]) / span
        result["acceleration_mps2"] = 2 * (speed - past_speed) / (span + dt)
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("Invalid camera pose history")
    return result


def motion_index(root: Path, version: str = "v1.0-trainval"):
    """Index a single local dataset. No sweep images or annotation tables are opened."""
    source = root / version
    starts = {}
    links = {}
    for row in _records(source / "sample_data.json"):
        if row["filename"].startswith(("samples/CAM_FRONT/", "sweeps/CAM_FRONT/")):
            links[row["token"]] = row["ego_pose_token"], row["prev"]
            if row["is_key_frame"]:
                key = row["sample_token"]
                if key in starts:
                    raise ValueError("Duplicate front keyframe")
                starts[key] = row["token"], row["timestamp"]
    if not starts:
        raise ValueError("No front camera keyframes in sample_data.json")
    needed = {pose for pose, _ in links.values()}
    poses = {}
    for row in _records(source / "ego_pose.json"):
        if row["token"] in needed:
            poses[row["token"]] = (
                row["timestamp"],
                *row["translation"][:2],
                quaternion_yaw(row["rotation"]),
            )
    index = {}
    for key, (token, stamp) in starts.items():
        if poses[links[token][0]][0] != stamp:
            raise ValueError("Front image and ego pose timestamps differ")
        index[key] = stamp, _measure(token, links, poses)
    return index


def lookup_motion(index, sample_token: str, timestamp_us: int):
    """Require exact sample and timestamp agreement with the input manifest."""
    stamp, motion = index[sample_token]
    if stamp != timestamp_us:
        raise ValueError("Motion timestamp does not match the current observation")
    return motion
