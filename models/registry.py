"""Central construction functions used by train, evaluation, and inference."""

from __future__ import annotations

from typing import Any

from models.roadvla import RoadVLA
from models.tokenizer import build_tokenizer
from utils.config import ExperimentConfig


def build_model_and_tokenizer(config: ExperimentConfig) -> tuple[RoadVLA, Any]:
    tokenizer = build_tokenizer(config.model.language)
    model = RoadVLA(config)
    return model, tokenizer


def model_summary(model: RoadVLA) -> str:
    report = model.parameter_report()
    lines = [
        "RoadVLA parameter summary",
        f"  total:     {report['total']:,}",
        f"  trainable: {report['trainable']:,} ({report['trainable_percent']:.2f}%)",
        f"  frozen:    {report['frozen']:,}",
    ]
    for component in ("vision_encoder", "language_encoder", "fusion", "action_head"):
        lines.append(
            f"  {component:16s} {report[f'{component}_trainable']:,} / "
            f"{report[f'{component}_total']:,} trainable"
        )
    return "\n".join(lines)

