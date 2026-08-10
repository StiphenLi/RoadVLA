"""Logging setup with human-readable console output and optional JSON lines."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key in ("epoch", "step", "split", "metric"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    json_file: str | Path | None = None,
) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(getattr(logging, level.upper()))

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"))
    root.addHandler(console)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
        root.addHandler(handler)

    if json_file is not None:
        path = Path(json_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class MetricLogger:
    """Accumulate weighted scalar means for compact training logs."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self.weights: dict[str, float] = {}

    def update(self, values: dict[str, float], weight: float = 1.0) -> None:
        for name, value in values.items():
            self.totals[name] = self.totals.get(name, 0.0) + float(value) * weight
            self.weights[name] = self.weights.get(name, 0.0) + weight

    def averages(self) -> dict[str, float]:
        return {
            name: total / max(self.weights.get(name, 0.0), 1e-12)
            for name, total in self.totals.items()
        }

    def reset(self) -> None:
        self.totals.clear()
        self.weights.clear()

    def synchronize(self, device: torch.device) -> None:
        """Sum weighted metric state across distributed ranks."""

        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return
        local_names = sorted(set(self.totals) | set(self.weights))
        gathered_names: list[list[str] | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered_names, local_names)
        names = sorted(
            {name for rank_names in gathered_names if rank_names for name in rank_names}
        )
        if not names:
            return
        values = torch.tensor(
            [[self.totals.get(name, 0.0), self.weights.get(name, 0.0)] for name in names],
            dtype=torch.float64,
            device=device,
        )
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
        for index, name in enumerate(names):
            self.totals[name] = float(values[index, 0].cpu())
            self.weights[name] = float(values[index, 1].cpu())

    def __str__(self) -> str:
        return " | ".join(f"{name}={value:.4f}" for name, value in self.averages().items())

