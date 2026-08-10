"""Download, verify, and safely extract the official nuScenes map expansion."""

from __future__ import annotations

import argparse
import shutil
import stat
import sys
import zipfile
from pathlib import Path

from tqdm import tqdm

from dataset.download_nuscenes_mini import download_with_resume, sha256_file

DEFAULT_URL = (
    "https://motional-nuscenes.s3-ap-northeast-1.amazonaws.com/"
    "public/v1.0/nuScenes-map-expansion-v1.3.zip"
)
DEFAULT_SHA256 = "9dbc80a095b6b28d9b79fc9a43471a750dc92ca78c6d0db288fd92b34be5a144"
ARCHIVE_NAME = "nuScenes-map-expansion-v1.3.zip"
MAP_LOCATIONS = (
    "boston-seaport",
    "singapore-hollandvillage",
    "singapore-onenorth",
    "singapore-queenstown",
)


def verify_map_expansion(root: str | Path) -> list[str]:
    maps_root = Path(root) / "maps"
    errors = []
    for location in MAP_LOCATIONS:
        path = maps_root / "expansion" / f"{location}.json"
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing nuScenes map expansion: {path}")
    return errors


def _safe_destination(destination: Path, member_name: str) -> Path:
    target = (destination / member_name).resolve()
    try:
        target.relative_to(destination.resolve())
    except ValueError as error:
        raise RuntimeError(f"Unsafe path in map archive: {member_name}") from error
    return target


def safe_extract_zip(archive_path: str | Path, destination: str | Path) -> None:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        for member in members:
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise RuntimeError(f"Map archive contains unsupported link: {member.filename}")
            _safe_destination(destination, member.filename)
        with tqdm(total=len(members), desc="Extracting maps", unit="file") as progress:
            for member in members:
                target = _safe_destination(destination, member.filename)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                progress.update(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--sha256", default=DEFAULT_SHA256)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    if args.verify_only:
        errors = verify_map_expansion(root)
        if errors:
            print("Map expansion verification failed:", file=sys.stderr)
            print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
            return 1
        print(f"nuScenes map expansion is valid: {root / 'maps' / 'expansion'}")
        return 0
    if not verify_map_expansion(root) and not args.force:
        print(f"nuScenes map expansion already exists: {root / 'maps' / 'expansion'}")
        return 0

    archive = (args.archive or root.parent / ARCHIVE_NAME).resolve()
    if not archive.is_file() or args.force:
        print(f"Downloading official map expansion from {args.url}")
        download_with_resume(
            args.url,
            archive,
            retries=max(1, args.retries),
            description="nuScenes maps",
        )
    else:
        print(f"Using existing archive: {archive}")

    actual = sha256_file(archive)
    if actual.lower() != args.sha256.lower():
        raise RuntimeError(f"SHA-256 mismatch: expected {args.sha256}, got {actual}")
    print(f"Map archive checksum verified: {actual}")
    safe_extract_zip(archive, root / "maps")
    errors = verify_map_expansion(root)
    if errors:
        raise RuntimeError("Extracted map expansion is incomplete:\n- " + "\n- ".join(errors))
    if not args.keep_archive:
        archive.unlink(missing_ok=True)
    print(f"nuScenes map expansion ready at: {root / 'maps' / 'expansion'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
