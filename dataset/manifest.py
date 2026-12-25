"""Read, validate, split, and write RoadVLA JSONL manifests."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from dataset.schema import FrameRecord, validate_records
from utils.paths import portable_path
from utils.serialization import atomic_write_json, atomic_write_jsonl, iter_jsonl

SPLITS = ("train", "val", "test")


def read_manifest(path: str | Path, validate: bool = True) -> list[FrameRecord]:
    """Load a JSONL manifest and optionally enforce all schema constraints."""
    records = [FrameRecord.from_dict(value) for value in iter_jsonl(path)]
    if validate:
        failures = validate_records(records)
        if failures:
            preview = "; ".join(
                f"{identifier}: {', '.join(errors)}"
                for identifier, errors in list(failures.items())[:10]
            )
            raise ValueError(f"Invalid manifest {Path(path)} ({len(failures)} record(s)): {preview}")
    return records


def write_manifest(path: str | Path, records: Iterable[FrameRecord]) -> int:
    """Validate and atomically write records as compact JSONL."""
    materialized = list(records)
    failures = validate_records(materialized)
    if failures:
        preview = "; ".join(
            f"{identifier}: {', '.join(errors)}"
            for identifier, errors in list(failures.items())[:10]
        )
        raise ValueError(f"Refusing to write invalid manifest ({len(failures)} record(s)): {preview}")
    return atomic_write_jsonl(path, (record.to_dict() for record in materialized))


def manifest_fingerprint(records: Iterable[FrameRecord]) -> str:
    """Hash sorted per-record digests; bounded strings, independent of collection order.

    This v3 fingerprint format includes obstacle-sidecar digests via their manifest entries.
    Historical v2 fingerprints used concatenated canonical strings and are not comparable.
    """
    digest = hashlib.sha256()
    canonical = [
        hashlib.sha256(json.dumps(
            FrameRecord.from_dict(record.to_dict()).to_dict(),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")).digest()
        for record in records
    ]
    for value in sorted(canonical):
        digest.update(value)
    return digest.hexdigest()


def assign_scene_split(
    scene_token: str,
    *,
    seed: int,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> str:
    """Assign a scene deterministically without consulting any frame target."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 <= val_fraction < 1.0 or train_fraction + val_fraction >= 1.0:
        raise ValueError("val_fraction must be non-negative and leave room for test")
    value = hashlib.sha256(f"{seed}:{scene_token}".encode()).digest()
    unit = int.from_bytes(value[:8], "big") / float(1 << 64)
    if unit < train_fraction:
        return "train"
    if unit < train_fraction + val_fraction:
        return "val"
    return "test"


def _scene_split_map(
    scene_tokens: Sequence[str], train_fraction: float, val_fraction: float, seed: int
) -> dict[str, str]:
    unique = sorted(set(scene_tokens))
    if not unique:
        return {}
    shuffled = unique.copy()
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 3:
        return {
            token: assign_scene_split(
                token,
                seed=seed,
                train_fraction=train_fraction,
                val_fraction=val_fraction,
            )
            for token in shuffled
        }
    train_count = max(1, round(len(shuffled) * train_fraction))
    val_count = max(1, round(len(shuffled) * val_fraction))
    if train_count + val_count >= len(shuffled):
        train_count = max(1, len(shuffled) - val_count - 1)
    mapping: dict[str, str] = {}
    for index, token in enumerate(shuffled):
        if index < train_count:
            mapping[token] = "train"
        elif index < train_count + val_count:
            mapping[token] = "val"
        else:
            mapping[token] = "test"
    return mapping


def split_records_by_scene(
    records: Sequence[FrameRecord],
    *,
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[str, list[FrameRecord]]:
    """Split records at scene level and stamp each immutable record with its split."""
    mapping = _scene_split_map(
        [record.scene_token for record in records], train_fraction, val_fraction, seed
    )
    result: dict[str, list[FrameRecord]] = {split: [] for split in SPLITS}
    for record in records:
        split = mapping[record.scene_token]
        result[split].append(replace(record, split=split))
    return result


def _dataset_stats(split_records: Mapping[str, Sequence[FrameRecord]]) -> dict[str, Any]:
    all_records = [record for split in SPLITS for record in split_records.get(split, ())]
    command_counts = Counter(record.navigation_command.command_type for record in all_records)
    source_counts = Counter(record.navigation_command.source for record in all_records)
    return {
        "total_records": len(all_records),
        "total_scenes": len({record.scene_token for record in all_records}),
        "splits": {
            split: {
                "records": len(split_records.get(split, ())),
                "scenes": len(
                    {record.scene_token for record in split_records.get(split, ())}
                ),
            }
            for split in SPLITS
        },
        "navigation_commands": dict(sorted(command_counts.items())),
        "navigation_command_sources": dict(sorted(source_counts.items())),
        "fingerprint": manifest_fingerprint(all_records),
        "fingerprint_format": "sha256-sorted-record-sha256-v3",
    }


def write_dataset_bundle(
    output_dir: str | Path,
    split_records: Mapping[str, Sequence[FrameRecord]],
    *,
    asset_root: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write the three manifests plus portable metadata and summary statistics."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        write_manifest(destination / f"{split}.jsonl", split_records.get(split, ()))
    stats = _dataset_stats(split_records)
    metadata_value = dict(metadata or {})
    metadata_value.update(
        {
            "asset_root": portable_path(asset_root, destination),
            "splits": {split: len(split_records.get(split, ())) for split in SPLITS},
            "fingerprint": stats["fingerprint"],
            "fingerprint_format": stats["fingerprint_format"],
        }
    )
    atomic_write_json(destination / "metadata.json", metadata_value)
    atomic_write_json(destination / "stats.json", stats)
