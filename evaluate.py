"""Evaluate a RoadVLA checkpoint on a manifest split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dataset.nuscenes_dataset import build_dataloader, build_dataset
from dataset.validation import validate_manifests
from evaluation.evaluator import Evaluator
from models.checkpoint import load_checkpoint
from models.losses import CompositeTrajectoryLoss
from models.registry import build_model_and_tokenizer
from utils.config import load_config
from utils.device import resolve_device, resolve_precision
from utils.paths import resolve_project_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/surround.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config, overrides=args.overrides)
    validate_manifests(config, splits=(args.split,))
    device = resolve_device(args.device if args.device != "auto" else config.project.device)
    dtype = resolve_precision(args.precision, device)
    model, tokenizer = build_model_and_tokenizer(config)
    load_checkpoint(resolve_project_path(args.checkpoint), model, map_location="cpu")
    model.to(device)
    dataset = build_dataset(config.data, args.split, training=False)
    dataloader = build_dataloader(
        dataset,
        tokenizer,
        config.data,
        training=False,
        distributed=False,
    )
    loss_function = CompositeTrajectoryLoss(
        config.training.loss,
        waypoint_interval=config.data.waypoint_interval,
    )
    output_dir = args.output_dir or Path(config.evaluation.output_dir) / args.split
    evaluator = Evaluator(
        model=model,
        dataloader=dataloader,
        config=config,
        device=device,
        dtype=dtype,
        output_dir=resolve_project_path(output_dir),
        loss_function=loss_function,
    )
    metrics = evaluator.run()
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Report: {resolve_project_path(output_dir) / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

