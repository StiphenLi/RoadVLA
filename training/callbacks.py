"""History, TensorBoard, early stopping, and checkpoint retention helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class HistoryWriter:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.output_dir / "history.jsonl"

    def append(self, record: dict[str, Any]) -> None:
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")

    def export_csv(self) -> Path:
        if not self.jsonl_path.exists():
            return self.output_dir / "history.csv"
        records = [json.loads(line) for line in self.jsonl_path.read_text(encoding="utf-8").splitlines()]
        keys = sorted(set().union(*(record.keys() for record in records))) if records else []
        destination = self.output_dir / "history.csv"
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(records)
        return destination


class TensorBoardWriter:
    def __init__(self, output_dir: str | Path, enabled: bool = True) -> None:
        self.writer = None
        if enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=str(Path(output_dir) / "tensorboard"))
            except ImportError:
                self.writer = None

    def log(self, values: dict[str, float], step: int, prefix: str = "") -> None:
        if self.writer is None:
            return
        for name, value in values.items():
            self.writer.add_scalar(f"{prefix}/{name}".strip("/"), value, step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()


@dataclass
class EarlyStopping:
    patience: int
    mode: str = "min"
    min_delta: float = 0.0
    best: float | None = None
    bad_epochs: int = 0

    def update(self, value: float) -> tuple[bool, bool]:
        improved = False
        if self.best is None:
            improved = True
        elif self.mode == "min":
            improved = value < self.best - self.min_delta
        elif self.mode == "max":
            improved = value > self.best + self.min_delta
        else:
            raise ValueError("EarlyStopping mode must be min or max")
        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience


class CheckpointRetention:
    def __init__(self, directory: str | Path, keep_last: int) -> None:
        self.directory = Path(directory)
        self.keep_last = max(1, keep_last)

    def prune(self) -> list[Path]:
        checkpoints = sorted(
            self.directory.glob("epoch-*.pt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        removed = []
        for path in checkpoints[self.keep_last :]:
            path.unlink()
            removed.append(path)
        return removed

