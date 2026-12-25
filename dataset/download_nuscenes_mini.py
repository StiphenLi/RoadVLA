"""Download and safely extract the official nuScenes mini archive.

The official mini split is publicly downloadable and is intended for tutorials and pipeline
validation. It is not a substitute for the full trainval split in research experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import BinaryIO

from tqdm import tqdm

DEFAULT_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
ARCHIVE_NAME = "v1.0-mini.tgz"


class DownloadProgress:
    def __init__(self, total: int | None, initial: int = 0, description: str = "Download") -> None:
        self.bar = tqdm(
            total=total,
            initial=initial,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=description,
        )

    def update(self, size: int) -> None:
        self.bar.update(size)

    def close(self) -> None:
        self.bar.close()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _content_length(response: BinaryIO) -> int | None:
    header = getattr(response, "headers", {}).get("Content-Length")
    try:
        return int(header) if header is not None else None
    except ValueError:
        return None


def download_with_resume(
    url: str,
    destination: str | Path,
    retries: int = 3,
    timeout: int = 60,
    chunk_size: int = 1024 * 1024,
    description: str = "Download",
) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")

    for attempt in range(1, retries + 1):
        initial = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "RoadVLA/0.1 (nuScenes mini downloader)"}
        if initial:
            headers["Range"] = f"bytes={initial}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if initial and status != 206:
                    initial = 0
                    partial.unlink(missing_ok=True)
                remaining = _content_length(response)
                total = initial + remaining if remaining is not None else None
                progress = DownloadProgress(
                    total=total, initial=initial, description=description
                )
                mode = "ab" if initial else "wb"
                try:
                    with partial.open(mode) as output:
                        while True:
                            block = response.read(chunk_size)
                            if not block:
                                break
                            output.write(block)
                            progress.update(len(block))
                        output.flush()
                        os.fsync(output.fileno())
                        if total is not None and output.tell() != total:
                            raise OSError(
                                f"Incomplete download: expected {total} bytes, got {output.tell()}"
                            )
                finally:
                    progress.close()
            os.replace(partial, destination)
            return destination
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            if attempt >= retries:
                raise RuntimeError(
                    f"Download failed after {retries} attempts: {url}\nLast error: {error}"
                ) from error
            wait_seconds = min(2**attempt, 10)
            print(f"Download attempt {attempt} failed: {error}; retrying in {wait_seconds}s")
            time.sleep(wait_seconds)
    raise AssertionError("unreachable")


def _safe_member_path(destination: Path, member_name: str) -> Path:
    target = (destination / member_name).resolve()
    base = destination.resolve()
    try:
        target.relative_to(base)
    except ValueError as error:
        raise RuntimeError(f"Unsafe path in archive: {member_name}") from error
    return target


def safe_extract_tar(archive_path: str | Path, destination: str | Path) -> None:
    archive_path = Path(archive_path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            _safe_member_path(destination, member.name)
            if member.issym() or member.islnk():
                raise RuntimeError(f"Archive contains unsupported link: {member.name}")
        with tqdm(total=len(members), desc="Extracting", unit="file") as progress:
            for member in members:
                if sys.version_info >= (3, 12):
                    archive.extract(member, path=destination, set_attrs=True, filter="data")
                else:
                    archive.extract(member, path=destination, set_attrs=True)
                progress.update(1)


def dataset_is_ready(root: str | Path) -> bool:
    root = Path(root)
    required = [
        root / "v1.0-mini" / "scene.json",
        root / "v1.0-mini" / "sample.json",
        root / "v1.0-mini" / "ego_pose.json",
        root / "samples" / "CAM_FRONT",
        root / "maps",
    ]
    return all(path.exists() for path in required)


def verify_dataset(root: str | Path) -> list[str]:
    root = Path(root)
    errors: list[str] = []
    table_names = (
        "scene",
        "sample",
        "sample_data",
        "ego_pose",
        "calibrated_sensor",
        "sensor",
        "log",
        "map",
        "sample_annotation",
        "instance",
        "category",
    )
    for table in table_names:
        path = root / "v1.0-mini" / f"{table}.json"
        if not path.is_file():
            errors.append(f"Missing nuScenes table: {path}")
    camera_dir = root / "samples" / "CAM_FRONT"
    image_count = sum(1 for _ in camera_dir.glob("*.jpg")) if camera_dir.exists() else 0
    if image_count == 0:
        errors.append(f"No CAM_FRONT JPEG files found under {camera_dir}")
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--sha256", default=None, help="Optional expected archive SHA-256")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    if args.verify_only:
        errors = verify_dataset(root)
        if errors:
            print("Dataset verification failed:", file=sys.stderr)
            print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
            return 1
        print(f"nuScenes mini is valid: {root}")
        return 0
    if dataset_is_ready(root) and not args.force:
        print(f"nuScenes mini already exists and looks complete: {root}")
        return 0

    archive = (args.archive or root.parent / ARCHIVE_NAME).resolve()
    if args.force and root.exists():
        print(
            "--force does not delete the dataset directory. Existing files will be overwritten "
            "during extraction."
        )
    if not archive.is_file() or args.force:
        print(f"Downloading official archive from {args.url}")
        download_with_resume(
            args.url,
            archive,
            retries=max(1, args.retries),
            description="nuScenes mini",
        )
    else:
        print(f"Using existing archive: {archive}")

    if args.sha256:
        actual = sha256_file(archive)
        if actual.lower() != args.sha256.lower():
            raise RuntimeError(f"SHA-256 mismatch: expected {args.sha256}, got {actual}")
        print(f"Archive checksum verified: {actual}")

    safe_extract_tar(archive, root)
    errors = verify_dataset(root)
    if errors:
        raise RuntimeError("Extracted dataset is incomplete:\n- " + "\n- ".join(errors))
    if not args.keep_archive:
        archive.unlink(missing_ok=True)
    print(f"nuScenes mini ready at: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
