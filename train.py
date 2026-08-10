"""Train RoadVLA on a processed nuScenes or synthetic manifest."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import cast

import torch
from torch import nn

from dataset.create_demo_data import create_demo_dataset
from dataset.nuscenes_dataset import build_dataloaders
from models.registry import build_model_and_tokenizer, model_summary
from training.distributed import cleanup_distributed, initialize_distributed
from training.engine import Trainer
from training.optimizer import build_optimizer, build_scheduler
from training.seed import seed_everything
from utils.config import load_config
from utils.device import resolve_precision
from utils.logging import configure_logging, get_logger
from utils.paths import resolve_project_path

LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        help="Override a config value, e.g. --set training.epochs=2",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--create-demo",
        action="store_true",
        help="Create data/demo first; intended with configs/tiny.yaml",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config, overrides=args.overrides)
    if args.resume is not None:
        config.training.resume = str(args.resume)
    output_dir = resolve_project_path(config.project.output_dir)
    config.project.output_dir = str(output_dir)
    configure_logging(
        log_file=output_dir / "train.log",
        json_file=output_dir / "train.jsonl",
    )
    distributed = initialize_distributed(config.project.device)
    try:
        seed_everything(
            config.project.seed + distributed.rank,
            deterministic=config.project.deterministic,
        )
        if args.create_demo and distributed.is_main:
            demo_root = resolve_project_path(config.data.root)
            create_demo_dataset(
                demo_root,
                samples=48,
                num_waypoints=config.data.num_waypoints,
                interval=config.data.waypoint_interval,
                seed=config.project.seed,
                overwrite=False,
            )
        if distributed.enabled:
            torch.distributed.barrier()

        roadvla, tokenizer = build_model_and_tokenizer(config)
        model: nn.Module = roadvla
        model.to(distributed.device)
        if distributed.is_main:
            LOGGER.info("Using device=%s", distributed.device)
            LOGGER.info("\n%s", model_summary(roadvla))

        dataloaders = build_dataloaders(
            config,
            tokenizer,
            include_test=False,
            distributed=distributed.enabled,
        )
        optimizer = build_optimizer(model, config.training)
        steps_per_epoch = math.ceil(
            len(dataloaders["train"]) / config.training.gradient_accumulation_steps
        )
        scheduler = build_scheduler(
            optimizer,
            total_steps=max(1, steps_per_epoch * config.training.epochs),
            warmup_steps=config.training.warmup_steps,
            min_learning_rate_ratio=config.training.min_learning_rate_ratio,
        )
        if config.training.compile:
            if not hasattr(torch, "compile"):
                raise RuntimeError("training.compile=true requires PyTorch 2+")
            model = cast(nn.Module, torch.compile(model))
        if distributed.enabled:
            if distributed.device.type == "cuda":
                model = torch.nn.parallel.DistributedDataParallel(
                    model, device_ids=[distributed.local_rank]
                )
            else:
                model = torch.nn.parallel.DistributedDataParallel(model)

        dtype = resolve_precision(config.training.precision, distributed.device)
        trainer = Trainer(
            model=model,
            train_loader=dataloaders["train"],
            val_loader=dataloaders["val"],
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            distributed=distributed,
            dtype=dtype,
        )
        if config.training.resume:
            trainer.resume(resolve_project_path(config.training.resume))
        final = trainer.fit()
        if distributed.is_main:
            LOGGER.info("Training complete. Final metrics: %s", final)
            LOGGER.info("Best checkpoint: %s", output_dir / "checkpoints" / "best.pt")
        return 0
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    sys.exit(main())

