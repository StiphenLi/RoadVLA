"""Export current observations only from a manifest to the surround inference JSON format."""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset.geometry import quaternion_yaw
from dataset.manifest import read_manifest
from dataset.recent_motion import lookup_motion, motion_index
from utils.config import load_config
from utils.paths import resolve_manifest_asset, resolve_project_path
from utils.serialization import atomic_write_json


def export_sample(config, split: str, index: int, output: str | Path, *, with_motion: bool = False):
    manifest = resolve_project_path(getattr(config.data, f"{split}_manifest"))
    records = read_manifest(manifest)
    if not 0 <= index < len(records):
        raise IndexError("Select a record in the specified split")
    record = records[index]
    has_history = any(
        r.scene_token == record.scene_token and r.timestamp_us < record.timestamp_us
        for r in records[:index]
    )
    if not config.data.cameras:
        raise ValueError("This exporter requires a multi-camera profile")
    views = {}
    for camera in config.data.cameras:
        view = dict(record.camera_views[camera])
        view["image_path"] = str(
            resolve_manifest_asset(
                view["image_path"], manifest, resolve_project_path(config.data.root)
            )
        )
        views[camera] = view
    ego = record.ego_state
    payload = {
        "map_location": record.location,
        "reference_timestamp_us": record.timestamp_us,
        "views": views,
        "ego_pose": {
            "x": ego.translation_global[0],
            "y": ego.translation_global[1],
            "heading_radians": quaternion_yaw(ego.rotation_global),
        },
        "ego_state": {
            "speed_mps": ego.speed_mps,
            "acceleration_mps2": ego.acceleration_mps2,
            "yaw_rate_rps": ego.yaw_rate_rps,
            "has_history": has_history,
        },
    }
    if with_motion and has_history:
        table = motion_index(resolve_project_path(config.data.root), config.data.version)
        recent = lookup_motion(table, record.sample_token, record.timestamp_us)
        if recent is not None:
            payload["recent_motion"] = recent
    atomic_write_json(output, payload)
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/surround.yaml")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/inference/views.json"))
    parser.add_argument(
        "--with-motion",
        action="store_true",
        help="Estimate recent speed and turn rate from local CAM_FRONT pose history",
    )
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args(argv)
    export_sample(
        load_config(args.config, args.overrides),
        args.split,
        args.index,
        resolve_project_path(args.output),
        with_motion=args.with_motion,
    )
    print(f"Current observations saved to {args.output}; no future labels exported")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
