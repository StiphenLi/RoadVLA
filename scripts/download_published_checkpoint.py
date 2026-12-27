"""Fetch just the surround checkpoint through Git LFS and verify its content."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

NAME = "checkpoints/roadvla-surround.safetensors"
SHA256 = "22de29dcc02735696bf981d0d22edf4be62b47a6132bb985aa50a7d33a6d4241"
SIZE = 248931868


def verify(path: Path) -> None:
    if not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError(f"Missing or incomplete checkpoint: {path}. Run git lfs pull.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("Checkpoint SHA-256 mismatch. Check local modifications.")
    print(f"Verified {NAME} ({SIZE:,} bytes)   SHA-256 {SHA256}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = root / NAME
    if not options.verify_only and (not target.exists() or target.stat().st_size < 1024):
        subprocess.run(
            ["git", "lfs", "pull", "--include=" + NAME, "--exclude="], cwd=root, check=True
        )
    verify(target)


if __name__ == "__main__":
    main()
