"""Portable path handling for manifests created on another machine."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_project_path(path: str | Path) -> Path:
    value = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if value.is_absolute():
        return value.resolve()
    return (project_root() / value).resolve()


def portable_path(path: str | Path, relative_to: str | Path) -> str:
    source = Path(path).resolve()
    base = Path(relative_to).resolve()
    try:
        return source.relative_to(base).as_posix()
    except ValueError:
        return source.as_posix()


def resolve_manifest_asset(
    asset_path: str,
    manifest_path: str | Path,
    dataset_root: str | Path | None = None,
) -> Path:
    path = Path(asset_path)
    if path.is_absolute():
        return path
    candidates = []
    if dataset_root is not None:
        candidates.append(Path(dataset_root) / path)
    candidates.append(Path(manifest_path).resolve().parent / path)
    candidates.append(project_root() / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()

