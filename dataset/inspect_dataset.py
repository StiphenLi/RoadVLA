"""Validate a RoadVLA JSONL manifest and its referenced image assets."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from dataset.manifest import read_manifest
from utils.paths import resolve_manifest_asset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, default=None, help="Dataset asset root")
    parser.add_argument("--waypoints", type=int, default=None)
    parser.add_argument("--strict", action="store_true", help="Fail if any record or image is invalid")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = args.manifest.resolve()
    try:
        records = read_manifest(manifest, validate=True)
    except (OSError, TypeError, ValueError, KeyError) as validation_error:
        print(f"Manifest validation failed: {validation_error}")
        return 1

    errors: list[str] = []
    missing_images: list[Path] = []
    for record in records:
        if args.waypoints is not None and len(record.trajectory.waypoints) != args.waypoints:
            errors.append(
                f"{record.id}: {len(record.trajectory.waypoints)} waypoints; expected {args.waypoints}"
            )
        image = resolve_manifest_asset(
            record.image_path, manifest_path=manifest, dataset_root=args.root
        )
        if not image.is_file():
            missing_images.append(image)

    scenes = {record.scene_token for record in records}
    commands = Counter(record.navigation_command.command_type for record in records)
    valid_points = sum(sum(record.trajectory.valid_mask) for record in records)
    total_points = sum(len(record.trajectory.valid_mask) for record in records)
    print(f"Manifest: {manifest}")
    print(f"Records: {len(records)}")
    print(f"Scenes: {len(scenes)}")
    print(f"Commands: {dict(sorted(commands.items()))}")
    print(f"Valid waypoints: {valid_points}/{total_points}")
    print(f"Missing images: {len(missing_images)}")
    for record_error in errors[:20]:
        print(f"ERROR: {record_error}")
    for image in missing_images[:20]:
        print(f"MISSING: {image}")
    if errors or (args.strict and missing_images):
        return 1
    print("Dataset inspection passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
