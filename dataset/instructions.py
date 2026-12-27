"""External and map-derived navigation commands for command-conditioned ego planning.

This module handles target-independent annotations and the legacy map-context heuristic.
Recorded-maneuver supervision is built explicitly in preprocess_nuscenes and labeled as
trajectory_oracle. A map heuristic is not proof of the driver's intended branch at a junction.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dataset.geometry import transform_global_to_ego
from dataset.schema import NAVIGATION_COMMAND_TYPES, NavigationCommand

_ALIASES = {
    "left": "turn_left",
    "turn left": "turn_left",
    "turn_left": "turn_left",
    "a gauche": "turn_left",
    "à gauche": "turn_left",
    "tourne a gauche": "turn_left",
    "tourne à gauche": "turn_left",
    "tourner a gauche": "turn_left",
    "tourner à gauche": "turn_left",
    "right": "turn_right",
    "turn right": "turn_right",
    "turn_right": "turn_right",
    "a droite": "turn_right",
    "à droite": "turn_right",
    "tourne a droite": "turn_right",
    "tourne à droite": "turn_right",
    "tourner a droite": "turn_right",
    "tourner à droite": "turn_right",
    "straight": "go_straight",
    "go straight": "go_straight",
    "continue straight": "go_straight",
    "go_straight": "go_straight",
    "continue tout droit": "go_straight",
    "continuer tout droit": "go_straight",
    "tout droit": "go_straight",
    "va tout droit": "go_straight",
    "follow lane": "follow_lane",
    "follow_lane": "follow_lane",
    "lane follow": "follow_lane",
    "suis la voie": "follow_lane",
    "suivre la voie": "follow_lane",
    "stop": "stop",
    "arrete": "stop",
    "arrête": "stop",
    "arrete toi": "stop",
    "arrête toi": "stop",
}

_TEMPLATES = {
    "turn_left": (
        "Navigation command: turn left at the next permitted junction.",
        "Plan a safe left turn at the next permitted junction.",
    ),
    "turn_right": (
        "Navigation command: turn right at the next permitted junction.",
        "Plan a safe right turn at the next permitted junction.",
    ),
    "go_straight": (
        "Navigation command: continue straight.",
        "Continue straight along the route.",
    ),
    "follow_lane": (
        "Navigation command: follow the current lane.",
        "Follow the current lane safely.",
    ),
    "stop": (
        "Navigation command: stop and hold position.",
        "Plan to stop and hold position.",
    ),
}


def navigation_prompts() -> tuple[str, ...]:
    """Return all supported command templates in a stable order."""
    return tuple(text for group in _TEMPLATES.values() for text in group)


def normalize_command_type(value: str) -> str:
    normalized = " ".join(value.strip().lower().replace("-", " ").split())
    command_type = _ALIASES.get(normalized, normalized.replace(" ", "_"))
    if command_type not in NAVIGATION_COMMAND_TYPES:
        raise ValueError(
            f"Unsupported navigation command {value!r}; expected one of "
            f"{sorted(NAVIGATION_COMMAND_TYPES)}"
        )
    return command_type


def render_navigation_instruction(identifier: str, command_type: str) -> str:
    command_type = normalize_command_type(command_type)
    templates = _TEMPLATES[command_type]
    digest = hashlib.sha256(identifier.encode("utf-8")).digest()
    return templates[int.from_bytes(digest[:4], "little") % len(templates)]


def build_navigation_command(
    *,
    identifier: str,
    command_type: str,
    source: str,
    source_ref: str,
    issued_at_timestamp_us: int | None = None,
    route_context: Mapping[str, Any] | None = None,
    text: str | None = None,
) -> NavigationCommand:
    normalized = normalize_command_type(command_type)
    command = NavigationCommand(
        command_type=normalized,
        text=text.strip() if text is not None else render_navigation_instruction(identifier, normalized),
        source=source,
        source_ref=source_ref,
        target_independent=True,
        issued_at_timestamp_us=issued_at_timestamp_us,
        route_context=dict(route_context or {}),
    )
    errors = command.validate()
    if errors:
        raise ValueError("Invalid navigation command: " + "; ".join(errors))
    return command


def navigation_command_tags(command: NavigationCommand) -> tuple[str, ...]:
    return (f"command:{command.command_type}", f"command_source:{command.source}")


@dataclass(frozen=True)
class ExternalNavigationAnnotation:
    command_type: str
    source_ref: str
    text: str | None = None
    issued_at_timestamp_us: int | None = None
    route_context: Mapping[str, Any] = field(default_factory=dict)


def _reject_label_fields(value: Any, path: str = "root") -> None:
    """Reject common target-label fields before external commands enter preprocessing."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).strip().lower().replace("-", "_")
            unsafe = (
                normalized != "target_independent"
                and ("future" in normalized or "target" in normalized)
            ) or normalized == "trajectory" or any(
                fragment in normalized
                for fragment in (
                    "future_waypoint",
                    "future_trajectory",
                    "trajectory_target",
                    "target_waypoint",
                    "derived_from_future",
                )
            )
            if unsafe:
                raise ValueError(
                    f"External navigation commands contain forbidden label field {path}.{key}"
                )
            _reject_label_fields(child, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            _reject_label_fields(child, f"{path}[{index}]")


def load_external_navigation_commands(
    path: str | Path,
) -> dict[str, ExternalNavigationAnnotation]:
    """Load leakage-auditable JSON/JSONL commands indexed by record id or sample token.

    JSON uses a top-level ``commands`` mapping. JSONL uses one object per command with either
    ``id`` or ``sample_token``. Every source must explicitly declare
    ``target_independent: true``.
    """
    source_path = Path(path).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Navigation command annotations not found: {source_path}")
    if source_path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in source_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        default_source_ref = str(source_path)
        default_target_independent = False
        keyed_rows = []
        for row in rows:
            key = row.get("id") or row.get("sample_token")
            if not key:
                raise ValueError("Every JSONL command requires id or sample_token")
            keyed_rows.append((str(key), row))
    else:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping) or not isinstance(payload.get("commands"), Mapping):
            raise ValueError("Navigation command JSON requires a top-level commands mapping")
        default_source_ref = str(payload.get("source_ref", source_path))
        default_target_independent = payload.get("target_independent", False)
        keyed_rows = [(str(key), value) for key, value in payload["commands"].items()]

    _reject_label_fields(rows if source_path.suffix.lower() == ".jsonl" else payload)
    result: dict[str, ExternalNavigationAnnotation] = {}
    for key, raw in keyed_rows:
        if isinstance(raw, str):
            raw = {"command_type": raw}
        if not isinstance(raw, Mapping):
            raise TypeError(f"Navigation command {key!r} must be a string or mapping")
        target_independent = raw.get("target_independent", default_target_independent)
        if target_independent is not True:
            raise ValueError(
                f"Navigation command {key!r} must explicitly declare target_independent=true"
            )
        command_type = normalize_command_type(str(raw.get("command_type", raw.get("command", ""))))
        issued_at = raw.get("issued_at_timestamp_us")
        annotation = ExternalNavigationAnnotation(
            command_type=command_type,
            source_ref=str(raw.get("source_ref", default_source_ref)),
            text=str(raw["text"]).strip() if raw.get("text") else None,
            issued_at_timestamp_us=int(issued_at) if issued_at is not None else None,
            route_context=dict(raw.get("route_context", {})),
        )
        result[key] = annotation
        for alias_key in (raw.get("id"), raw.get("sample_token")):
            if alias_key:
                result[str(alias_key)] = annotation
    return result


def find_external_navigation_command(
    annotations: Mapping[str, ExternalNavigationAnnotation],
    identifier: str,
    sample_token: str,
) -> ExternalNavigationAnnotation | None:
    return annotations.get(identifier) or annotations.get(sample_token)


def _discretize_lane(map_api: Any, lane_token: str, resolution_meters: float) -> np.ndarray:
    if hasattr(map_api, "discretize_lanes"):
        values = map_api.discretize_lanes([lane_token], resolution_meters)
        poses = values.get(lane_token, [])
    elif hasattr(map_api, "discretize_lane"):
        poses = map_api.discretize_lane(lane_token, resolution_meters)
    else:
        raise AttributeError("nuScenes map API does not expose lane discretization")
    array = np.asarray(poses, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    return array[:, :2]


def infer_navigation_command_from_map(
    map_api: Any,
    ego_translation_global: Sequence[float],
    ego_rotation_global: Sequence[float],
    lookahead_meters: float = 35.0,
    lane_search_radius_meters: float = 5.0,
) -> tuple[str, dict[str, Any]]:
    """Infer route intent from current map topology without reading logged ego motion."""
    ego_translation = np.asarray(ego_translation_global, dtype=np.float64)
    if ego_translation.shape[0] < 2:
        raise ValueError("ego_translation_global must contain at least x and y")
    try:
        lane_token = map_api.get_closest_lane(
            float(ego_translation[0]),
            float(ego_translation[1]),
            radius=float(lane_search_radius_meters),
        )
    except Exception as error:
        return "follow_lane", {"reason": "map_lookup_failed", "error": type(error).__name__}
    if not lane_token:
        return "follow_lane", {"reason": "no_lane_within_radius"}

    lane_tokens = [str(lane_token)]
    ambiguous = False
    for _ in range(3):
        try:
            outgoing = list(map_api.get_outgoing_lane_ids(lane_tokens[-1]))
        except ValueError:
            # nuScenes can reference a successor missing from its connectivity table.
            return "follow_lane", {
                "lane_token": str(lane_token),
                "missing_lane_token": lane_tokens[-1],
                "reason": "missing_lane_connectivity",
            }
        if len(outgoing) != 1:
            ambiguous = len(outgoing) > 1
            break
        successor = str(outgoing[0])
        if successor in lane_tokens:
            break
        lane_tokens.append(successor)

    route_parts: list[np.ndarray] = []
    for index, token in enumerate(lane_tokens):
        points = _discretize_lane(map_api, token, resolution_meters=1.0)
        if not len(points):
            continue
        if index == 0:
            nearest = int(np.argmin(np.linalg.norm(points - ego_translation[:2], axis=1)))
            points = points[nearest:]
        if route_parts and len(points) and np.linalg.norm(route_parts[-1][-1] - points[0]) < 0.5:
            points = points[1:]
        if len(points):
            route_parts.append(points)
    if not route_parts:
        return "follow_lane", {"lane_token": str(lane_token), "reason": "empty_lane_geometry"}

    route_global = np.vstack(route_parts)
    route_local = transform_global_to_ego(
        route_global,
        ego_translation_global=ego_translation_global,
        ego_rotation_global=ego_rotation_global,
    )
    origin = np.zeros((1, 2), dtype=np.float64)
    cumulative = np.cumsum(np.linalg.norm(np.diff(np.vstack([origin, route_local]), axis=0), axis=1))
    usable = (route_local[:, 0] >= -1.0) & (cumulative <= lookahead_meters)
    route_local = route_local[usable]
    if len(route_local) < 2:
        return "follow_lane", {"lane_token": str(lane_token), "reason": "insufficient_route_geometry"}

    endpoint = route_local[-1]
    angle_degrees = math.degrees(math.atan2(float(endpoint[1]), max(float(endpoint[0]), 1e-6)))
    lateral = float(endpoint[1])
    if angle_degrees >= 12.0 and lateral >= 1.0:
        command_type = "turn_left"
    elif angle_degrees <= -12.0 and lateral <= -1.0:
        command_type = "turn_right"
    elif ambiguous:
        command_type = "follow_lane"
    else:
        command_type = "go_straight"
    context = {
        "lane_token": str(lane_token),
        "lane_chain": lane_tokens,
        "ambiguous_outgoing_routes": ambiguous,
        "route_preview_meters": float(min(cumulative[usable][-1], lookahead_meters)),
        "route_endpoint_ego": [float(endpoint[0]), lateral],
        "route_heading_change_degrees": angle_degrees,
        "decision_basis": "current_pose_and_map_topology_only",
    }
    return command_type, context
