"""Stable on-disk schema for command-conditioned ego-planning records.

JSONL is used deliberately: it is inspectable, streamable, diffable for small fixtures, and
does not lock the project into a particular dataframe implementation. Coordinates follow the
autonomous-driving convention used throughout the repository: +x points forward, +y left,
and yaw increases counter-clockwise. All future quantities are expressed in the current ego
frame at the camera keyframe timestamp.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "roadvla.frame.v3"

NAVIGATION_COMMAND_TYPES = frozenset(
    {"turn_left", "turn_right", "go_straight", "follow_lane", "stop"}
)
NAVIGATION_COMMAND_SOURCES = frozenset({"external", "map_context", "synthetic_scenario", "trajectory_oracle"})


@dataclass(frozen=True)
class NavigationCommand:
    """Navigation intent with explicit provenance, including offline maneuver supervision."""

    command_type: str
    text: str
    source: str
    source_ref: str
    target_independent: bool = True
    issued_at_timestamp_us: int | None = None
    route_context: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, frame_timestamp_us: int | None = None) -> list[str]:
        errors: list[str] = []
        if self.command_type not in NAVIGATION_COMMAND_TYPES:
            errors.append(
                "navigation_command.command_type must be one of "
                f"{sorted(NAVIGATION_COMMAND_TYPES)}"
            )
        if not self.text.strip():
            errors.append("navigation_command.text must not be empty")
        if self.source not in NAVIGATION_COMMAND_SOURCES:
            errors.append(
                "navigation_command.source must be one of "
                f"{sorted(NAVIGATION_COMMAND_SOURCES)}"
            )
        if not self.source_ref.strip():
            errors.append("navigation_command.source_ref must not be empty")
        if self.source == "trajectory_oracle":
            if self.target_independent is not False:
                errors.append("trajectory_oracle commands must declare target_independent=false")
        elif self.target_independent is not True:
            errors.append("external/map/synthetic commands must be target-independent")
        if self.issued_at_timestamp_us is not None:
            if self.issued_at_timestamp_us < 0:
                errors.append("navigation_command.issued_at_timestamp_us must be non-negative")
            if (
                frame_timestamp_us is not None
                and self.issued_at_timestamp_us > frame_timestamp_us
            ):
                errors.append("navigation command was issued after the frame timestamp")
        return errors

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> NavigationCommand:
        issued_at = value.get("issued_at_timestamp_us")
        return cls(
            command_type=str(value["command_type"]),
            text=str(value["text"]),
            source=str(value["source"]),
            source_ref=str(value["source_ref"]),
            target_independent=value.get("target_independent", False),
            issued_at_timestamp_us=int(issued_at) if issued_at is not None else None,
            route_context=dict(value.get("route_context", {})),
        )


@dataclass(frozen=True)
class Waypoint:
    time: float
    x: float
    y: float
    yaw: float = 0.0
    speed: float = 0.0

    def validate(self, index: int | None = None) -> list[str]:
        prefix = f"waypoints[{index}]" if index is not None else "waypoint"
        errors: list[str] = []
        values = {
            "time": self.time,
            "x": self.x,
            "y": self.y,
            "yaw": self.yaw,
            "speed": self.speed,
        }
        for name, value in values.items():
            if not math.isfinite(value):
                errors.append(f"{prefix}.{name} is not finite")
        if self.time <= 0:
            errors.append(f"{prefix}.time must be positive")
        if self.speed < 0:
            errors.append(f"{prefix}.speed must be non-negative")
        return errors

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Waypoint:
        return cls(
            time=float(value["time"]),
            x=float(value["x"]),
            y=float(value["y"]),
            yaw=float(value.get("yaw", 0.0)),
            speed=float(value.get("speed", 0.0)),
        )


@dataclass(frozen=True)
class TrajectoryTarget:
    waypoints: tuple[Waypoint, ...]
    valid_mask: tuple[bool, ...]
    coordinate_frame: str = "ego"

    def validate(self, expected_waypoints: int | None = None) -> list[str]:
        errors: list[str] = []
        if expected_waypoints is not None and len(self.waypoints) != expected_waypoints:
            errors.append(
                f"trajectory has {len(self.waypoints)} waypoints; expected {expected_waypoints}"
            )
        if len(self.valid_mask) != len(self.waypoints):
            errors.append("trajectory.valid_mask length differs from waypoints length")
        seen_invalid = False
        for is_valid in self.valid_mask:
            if not is_valid:
                seen_invalid = True
            elif seen_invalid:
                errors.append("trajectory.valid_mask must be a valid prefix followed by padding")
                break
        if self.coordinate_frame != "ego":
            errors.append("trajectory.coordinate_frame must be 'ego'")
        previous_time = -math.inf
        for index, waypoint in enumerate(self.waypoints):
            errors.extend(waypoint.validate(index))
            if waypoint.time <= previous_time:
                errors.append("waypoint times must be strictly increasing")
            previous_time = waypoint.time
        if not any(self.valid_mask):
            errors.append("trajectory must contain at least one valid waypoint")
        return errors

    def as_xy(self) -> list[list[float]]:
        return [[point.x, point.y] for point in self.waypoints]

    def as_yaw(self) -> list[float]:
        return [point.yaw for point in self.waypoints]

    def as_speed(self) -> list[float]:
        return [point.speed for point in self.waypoints]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TrajectoryTarget:
        waypoints = tuple(Waypoint.from_dict(point) for point in value["waypoints"])
        mask_value = value.get("valid_mask", [True] * len(waypoints))
        return cls(
            waypoints=waypoints,
            valid_mask=tuple(bool(item) for item in mask_value),
            coordinate_frame=str(value.get("coordinate_frame", "ego")),
        )


@dataclass(frozen=True)
class EgoState:
    translation_global: tuple[float, float, float]
    rotation_global: tuple[float, float, float, float]
    speed_mps: float
    acceleration_mps2: float = 0.0
    yaw_rate_rps: float = 0.0

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EgoState:
        translation = value.get("translation_global", [0.0, 0.0, 0.0])
        rotation = value.get("rotation_global", [1.0, 0.0, 0.0, 0.0])
        return cls(
            translation_global=tuple(float(item) for item in translation),  # type: ignore[arg-type]
            rotation_global=tuple(float(item) for item in rotation),  # type: ignore[arg-type]
            speed_mps=float(value.get("speed_mps", 0.0)),
            acceleration_mps2=float(value.get("acceleration_mps2", 0.0)),
            yaw_rate_rps=float(value.get("yaw_rate_rps", 0.0)),
        )


@dataclass(frozen=True)
class FrameRecord:
    id: str
    image_path: str
    instruction: str
    navigation_command: NavigationCommand
    trajectory: TrajectoryTarget
    timestamp_us: int
    scene_token: str
    sample_token: str
    ego_state: EgoState
    location: str = ""
    camera: str = "CAM_FRONT"
    split: str = "train"
    tags: tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    camera_views: Mapping[str, Any] = field(default_factory=dict)
    obstacles: Mapping[str, Any] | None = None

    def validate(self, expected_waypoints: int | None = None) -> list[str]:
        errors: list[str] = []
        if self.schema_version not in {SCHEMA_VERSION, "roadvla.frame.v2"}:
            errors.append(
                f"unsupported schema_version={self.schema_version!r}; expected {SCHEMA_VERSION!r}"
            )
        if not self.id.strip():
            errors.append("id must not be empty")
        if not self.image_path.strip():
            errors.append("image_path must not be empty")
        if not self.instruction.strip():
            errors.append("instruction must not be empty")
        errors.extend(self.navigation_command.validate(self.timestamp_us))
        if self.instruction != self.navigation_command.text:
            errors.append("instruction must equal navigation_command.text")
        if self.timestamp_us < 0:
            errors.append("timestamp_us must be non-negative")
        if self.split not in {"train", "val", "test"}:
            errors.append(f"split must be train, val, or test; got {self.split!r}")
        if self.ego_state.speed_mps < 0 or not math.isfinite(self.ego_state.speed_mps):
            errors.append("ego_state.speed_mps must be finite and non-negative")
        errors.extend(self.trajectory.validate(expected_waypoints))
        if self.camera_views:
            from dataset.cameras import NUSCENES_CAMERAS, camera_features

            for name, view in self.camera_views.items():
                try:
                    if name not in NUSCENES_CAMERAS or not view.get("image_path"):
                        raise ValueError("unknown camera or empty image path")
                    camera_features(view, self.timestamp_us)
                except (ValueError, TypeError, KeyError) as error:
                    errors.append(f"camera_views.{name}: {error}")
        if self.obstacles is not None:
            from dataset.obstacles import validate_obstacle_targets

            errors.extend(validate_obstacle_targets(dict(self.obstacles), len(self.trajectory.waypoints)))
        return errors

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["tags"] = list(self.tags)
        value["trajectory"]["valid_mask"] = list(self.trajectory.valid_mask)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FrameRecord:
        return cls(
            id=str(value["id"]),
            image_path=str(value["image_path"]),
            instruction=str(value["instruction"]),
            navigation_command=NavigationCommand.from_dict(value["navigation_command"]),
            trajectory=TrajectoryTarget.from_dict(value["trajectory"]),
            timestamp_us=int(value["timestamp_us"]),
            scene_token=str(value.get("scene_token", "")),
            sample_token=str(value.get("sample_token", "")),
            ego_state=EgoState.from_dict(value.get("ego_state", {})),
            location=str(value.get("location", "")),
            camera=str(value.get("camera", "CAM_FRONT")),
            split=str(value.get("split", "train")),
            tags=tuple(str(item) for item in value.get("tags", [])),
            metadata=dict(value.get("metadata", {})),
            schema_version=str(value.get("schema_version", SCHEMA_VERSION)),
            camera_views=dict(value.get("camera_views", {})),
            obstacles=dict(value["obstacles"]) if value.get("obstacles") is not None else None,
        )


def validate_records(
    records: Iterable[FrameRecord], expected_waypoints: int | None = None
) -> dict[str, list[str]]:
    failures: dict[str, list[str]] = {}
    seen: set[str] = set()
    for record in records:
        errors = record.validate(expected_waypoints)
        if record.id in seen:
            errors.append(f"duplicate record id: {record.id}")
        seen.add(record.id)
        if errors:
            failures[record.id] = errors
    return failures
