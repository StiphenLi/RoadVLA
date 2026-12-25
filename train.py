"""Train RoadVLA on a processed nuScenes manifest."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import cast

import torch
from torch import nn

from dataset.nuscenes_dataset import build_dataloaders
from dataset.validation import validate_manifests
from models.checkpoint import load_checkpoint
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
    parser.add_argument("--config", default="configs/surround.yaml")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        help="Override a config value, e.g. --set training.epochs=2",
    )
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", type=Path, default=None)
    checkpoint.add_argument("--init-checkpoint", type=Path, help="Load model weights for a new run")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config, overrides=args.overrides)
    if args.resume is not None:
        config.training.resume = str(args.resume)
    if args.init_checkpoint is not None and config.training.resume:
        raise ValueError("--init-checkpoint cannot be combined with training.resume")
    validate_manifests(
        config, splits=("train", "val", "test") if config.data.cameras else ("train", "val"),
        require_full_corpus=bool(config.data.cameras and config.data.version == "v1.0-trainval"),
    )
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
        roadvla, tokenizer = build_model_and_tokenizer(config)
        if args.init_checkpoint is not None:
            checkpoint_path = resolve_project_path(args.init_checkpoint)
            load_checkpoint(checkpoint_path, roadvla, allow_camera_upgrade=True)
            if distributed.is_main:
                LOGGER.info("Initialized model weights from %s", checkpoint_path)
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

