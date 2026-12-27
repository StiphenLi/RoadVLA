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
    # Most camera paths are relative to the dataset. Avoid resolving both
    # fallback roots on every image when the first candidate exists.
    primary = Path(dataset_root) / path if dataset_root is not None else None
    if primary is not None and primary.exists():
        return primary.resolve()
    local = Path(manifest_path).resolve().parent / path
    if local.exists():
        return local.resolve()
    project = project_root() / path
    if project.exists():
        return project.resolve()
    return (primary if primary is not None else local).resolve()
