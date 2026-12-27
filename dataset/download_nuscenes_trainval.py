"""Download nuScenes trainval while retaining selected camera keyframe images.

The official trainval blobs are distributed as ten large compressed tar archives.  They must
still be downloaded in full, but this module extracts each archive sequentially and keeps only
the selected ``samples/CAM_*`` directories. Use --cameras all for the surround profile.
Archives are removed after extraction by default; raw LiDAR/radar/sweeps are not retained.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from tqdm import tqdm

from dataset.cameras import NUSCENES_CAMERAS
from dataset.download_nuscenes_mini import download_with_resume
from utils.serialization import atomic_write_json

VERSION = "v1.0-trainval"
BASE_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
META_ARCHIVE = f"{VERSION}_meta.tgz"
BLOB_ARCHIVES = tuple(f"{VERSION}{part:02d}_blobs.tgz" for part in range(1, 11))
RETAINED_PREFIX = PurePosixPath("samples/CAM_FRONT")
TABLE_NAMES = (
    "attribute",
    "calibrated_sensor",
    "category",
    "ego_pose",
    "instance",
    "log",
    "map",
    "sample",
    "sample_annotation",
    "sample_data",
    "scene",
    "sensor",
    "visibility",
)


def _normalized_member_path(member_name: str) -> PurePosixPath:
    path = PurePosixPath(member_name)
    parts = tuple(part for part in path.parts if part not in ("", "."))
    if path.is_absolute() or not parts or ".." in parts:
        raise RuntimeError(f"Unsafe path in archive: {member_name}")
    return PurePosixPath(*parts)


def _target_path(destination: Path, member_name: str) -> tuple[PurePosixPath, Path]:
    relative = _normalized_member_path(member_name)
    target = (destination / Path(*relative.parts)).resolve()
    try:
        target.relative_to(destination.resolve())
    except ValueError as error:
        raise RuntimeError(f"Unsafe path in archive: {member_name}") from error
    return relative, target


def extract_camera_samples(
    archive_path: str | Path, destination: str | Path, *,
    cameras: Sequence[str] = ("CAM_FRONT",), receipt_url: str | None = None,
) -> int:
    """Stream one official blob archive, retaining only the requested keyframe cameras."""

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    extracted = 0
    files = []
    prefixes = {PurePosixPath("samples") / camera for camera in cameras}
    description = f"Extracting {Path(archive_path).name}"
    with tarfile.open(archive_path, mode="r|gz") as archive, tqdm(
        desc=description, unit="image"
    ) as progress:
        for member in archive:
            relative, target = _target_path(destination, member.name)
            if relative in prefixes and member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not any(prefix in relative.parents for prefix in prefixes):
                continue
            if member.issym() or member.islnk():
                raise RuntimeError(f"Archive contains unsupported link: {member.name}")
            if not member.isfile():
                continue
            files.append([relative.as_posix(), member.size])
            if target.is_file() and target.stat().st_size == member.size:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.part-{os.getpid()}")
            try:
                with source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                if temporary.stat().st_size != member.size:
                    raise RuntimeError(
                        f"Extracted size mismatch for {member.name}: "
                        f"expected {member.size}, got {temporary.stat().st_size}"
                    )
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            extracted += 1
            progress.update(1)
    if receipt_url is not None:
        if not files:
            raise RuntimeError(f"Archive contains no requested camera images: {archive_path}")
        atomic_write_json(
            destination / ".roadvla-downloads" / f"{Path(archive_path).name}.json",
            {"url": receipt_url, "files": files, "cameras": list(cameras)},
        )
    return extracted


def extract_cam_front(archive_path, destination, *, receipt_url=None) -> int:
    """Backward-compatible single-view extraction API."""
    return extract_camera_samples(archive_path, destination, receipt_url=receipt_url)


def _load_table(root: Path, name: str) -> list[dict[str, Any]]:
    path = root / VERSION / f"{name}.json"
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise RuntimeError(f"Invalid nuScenes table (expected a list): {path}")
    return value


def expected_camera_files(root: str | Path, cameras: Sequence[str]) -> list[Path]:
    """Return requested keyframe files referenced by the official metadata tables."""

    root = Path(root)
    sensors = {row["token"]: row for row in _load_table(root, "sensor")}
    calibrated = {row["token"]: row for row in _load_table(root, "calibrated_sensor")}
    expected: list[Path] = []
    for row in _load_table(root, "sample_data"):
        calibration = calibrated.get(row.get("calibrated_sensor_token"))
        sensor = sensors.get(calibration.get("sensor_token")) if calibration else None
        if sensor and sensor.get("channel") in cameras and row.get("is_key_frame"):
            filename = _normalized_member_path(str(row["filename"]))
            prefix = PurePosixPath("samples") / sensor["channel"]
            if prefix not in filename.parents:
                raise RuntimeError(f"Unexpected camera filename in metadata: {filename}")
            expected.append(Path(*filename.parts))
    return expected


def expected_cam_front_files(root: str | Path) -> list[Path]:
    return expected_camera_files(root, ("CAM_FRONT",))


def verify_metadata(root: str | Path) -> list[str]:
    root = Path(root)
    errors: list[str] = []
    for table in TABLE_NAMES:
        path = root / VERSION / f"{table}.json"
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing nuScenes table: {path}")
    return errors


def verify_dataset(
    root: str | Path, cameras: Sequence[str] = ("CAM_FRONT",), *, show_progress: bool = False
) -> tuple[list[str], int, int]:
    root = Path(root)
    errors = verify_metadata(root)
    if errors:
        return errors, 0, 0
    try:
        expected = expected_cam_front_files(root) if tuple(cameras) == ("CAM_FRONT",) else expected_camera_files(root, cameras)
    except (KeyError, OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        return [f"Could not validate nuScenes metadata: {error}"], 0, 0
    if not expected:
        return ["Metadata references no requested camera keyframes"], 0, 0
    missing: list[Path] = []
    for relative in tqdm(
        expected, desc="Checking keyframes", unit="image", mininterval=1, disable=not show_progress
    ):
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(relative)
    if missing:
        preview = ", ".join(str(path) for path in missing[:5])
        errors.append(f"Missing {len(missing)} camera keyframes (first: {preview})")
    for camera in cameras:
        if not any(path.parts[1] == camera for path in expected):
            errors.append(f"Metadata references no {camera} keyframes")
    return errors, len(expected), len(expected) - len(missing)


def _extract_metadata(archive_path: Path, root: Path) -> None:
    from dataset.download_nuscenes_mini import safe_extract_tar

    safe_extract_tar(archive_path, root)
    errors = verify_metadata(root)
    if errors:
        raise RuntimeError("Extracted trainval metadata is incomplete:\n- " + "\n- ".join(errors))


def _download_with_aria2(url: str, archive: Path) -> None:
    executable = shutil.which("aria2c")
    if executable is None:
        raise RuntimeError("aria2c was requested but is not installed")
    partial = archive.with_suffix(archive.suffix + ".part")
    command = [
        executable,
        "--continue=true",
        "--max-connection-per-server=16",
        "--split=16",
        "--min-split-size=16M",
        "--file-allocation=none",
        "--auto-file-renaming=false",
        "--allow-overwrite=true",
        "--summary-interval=10",
        f"--dir={partial.parent}",
        f"--out={partial.name}",
        url,
    ]
    subprocess.run(command, check=True)
    os.replace(partial, archive)
    partial.with_suffix(partial.suffix + ".aria2").unlink(missing_ok=True)


def _download_archive(
    url: str, archive: Path, retries: int, force: bool, download_tool: str
) -> None:
    if archive.is_file() and not force:
        print(f"Using existing archive: {archive}")
        return
    print(f"Downloading official archive: {url}")
    use_aria2 = download_tool == "aria2" or (
        download_tool == "auto" and shutil.which("aria2c") is not None
    )
    if use_aria2:
        _download_with_aria2(url, archive)
    else:
        download_with_resume(
            url,
            archive,
            retries=max(1, retries),
            description=archive.name,
        )


def _completed_archive(
    root: Path, archive_name: str, url: str, cameras: Sequence[str] = ("CAM_FRONT",),
) -> bool:
    """A completion receipt is valid only while all its extracted files remain intact."""
    receipt = root / ".roadvla-downloads" / f"{archive_name}.json"
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        files = payload["files"]
        return bool(files) and set(cameras).issubset(payload.get("cameras", ["CAM_FRONT"])) and payload["url"] == url and all(
            (root / name).is_file() and (root / name).stat().st_size == size
            for name, size in files
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Temporary archive directory (defaults to ROOT.parent/nuscenes-archives)",
    )
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument(
        "--download-tool",
        choices=("auto", "aria2", "python"),
        default="auto",
        help="aria2 uses parallel ranged requests when installed; python is the portable fallback",
    )
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cameras", nargs="+", default=["CAM_FRONT"],
                        help="Camera names, or 'all' for all six cameras (no sweeps)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cameras = list(NUSCENES_CAMERAS) if args.cameras == ["all"] else args.cameras
    if not cameras or len(set(cameras)) != len(cameras) or any(name not in NUSCENES_CAMERAS for name in cameras):
        raise ValueError("--cameras must contain unique nuScenes names or just 'all'")
    root = args.root.resolve()
    archive_dir = (args.archive_dir or root.parent / "nuscenes-archives").resolve()
    if args.verify_only:
        errors, expected_count, available = verify_dataset(root, cameras)
        if errors:
            print("Selective nuScenes trainval verification failed:", file=sys.stderr)
            print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
            print(f"Camera keyframes: {available}/{expected_count}", file=sys.stderr)
            return 1
        print(f"Selective nuScenes trainval is valid: {root}")
        print(f"Camera keyframes: {available}/{expected_count}; views={cameras}")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    if not args.force:
        errors, expected_count, available = verify_dataset(root, cameras)
        if not errors and expected_count > 0:
            print(f"Selective nuScenes trainval already complete: {available}/{expected_count}")
            return 0
    metadata_archive = archive_dir / META_ARCHIVE
    if verify_metadata(root) or args.force:
        _download_archive(
            f"{args.base_url.rstrip('/')}/{META_ARCHIVE}",
            metadata_archive,
            args.retries,
            args.force,
            args.download_tool,
        )
        _extract_metadata(metadata_archive, root)
        if not args.keep_archives:
            metadata_archive.unlink(missing_ok=True)
    else:
        print(f"nuScenes trainval metadata already exists: {root / VERSION}")

    expected = expected_cam_front_files(root) if cameras == ["CAM_FRONT"] else expected_camera_files(root, cameras)
    print(f"Metadata references {len(expected)} requested camera keyframes.")
    for index, archive_name in enumerate(BLOB_ARCHIVES, start=1):
        archive = archive_dir / archive_name
        url = f"{args.base_url.rstrip('/')}/{archive_name}"
        if not args.force and _completed_archive(root, archive_name, url, cameras):
            print(f"Part {index}/{len(BLOB_ARCHIVES)} already extracted and verified; skipping.")
            continue
        _download_archive(
            url,
            archive,
            args.retries,
            args.force,
            args.download_tool,
        )
        extracted = extract_camera_samples(archive, root, cameras=cameras, receipt_url=url)
        available = sum(1 for path in expected if (root / path).is_file())
        print(
            f"Part {index}/{len(BLOB_ARCHIVES)} complete: {extracted} new images; "
            f"{available}/{len(expected)} keyframes available."
        )
        if not args.keep_archives:
            archive.unlink(missing_ok=True)

    errors, expected_count, available = verify_dataset(root, cameras)
    if errors:
        raise RuntimeError("Selective trainval dataset is incomplete:\n- " + "\n- ".join(errors))
    print(f"Selective nuScenes trainval ready at: {root}")
    print(f"Camera keyframes: {available}/{expected_count}; views={cameras}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
