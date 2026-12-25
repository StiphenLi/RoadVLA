"""Native PyTorch training engine for RoadVLA."""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from tqdm import tqdm

from evaluation.collision import add_selection_score, planning_diagnostics
from evaluation.metrics import TrajectoryMetricAccumulator, compute_batch_metrics
from models.checkpoint import load_checkpoint, save_checkpoint
from models.losses import CompositeTrajectoryLoss
from training.callbacks import CheckpointRetention, EarlyStopping, HistoryWriter, TensorBoardWriter
from training.distributed import DistributedContext, unwrap_model
from training.optimizer import current_learning_rates
from training.seed import capture_rng_state, restore_rng_state
from utils.config import ExperimentConfig, LossConfig, save_config
from utils.device import autocast_context, move_to_device
from utils.logging import MetricLogger, get_logger

LOGGER = get_logger(__name__)


@dataclass
class TrainerState:
    epoch: int = 0
    global_step: int = 0
    optimizer_steps: int = 0
    best_metric: float = math.inf


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        optimizer: torch.optim.Optimizer,
        scheduler,
        config: ExperimentConfig,
        distributed: DistributedContext,
        dtype: torch.dtype,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.distributed = distributed
        self.device = distributed.device
        self.dtype = dtype
        self.output_dir = Path(config.project.output_dir).resolve()
        self.loss_function = CompositeTrajectoryLoss(
            config.training.loss,
            waypoint_interval=config.data.waypoint_interval,
        )
        self.state = TrainerState()
        scaler_enabled = self.device.type == "cuda" and dtype == torch.float16
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
        except (AttributeError, TypeError):  # Compatibility with older supported builds.
            self.scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
        self.history = HistoryWriter(self.output_dir)
        self.tensorboard = TensorBoardWriter(self.output_dir, enabled=distributed.is_main)
        self.early_stopping = EarlyStopping(config.training.early_stopping_patience, mode="min")
        self.retention = CheckpointRetention(
            self.output_dir / "checkpoints", config.training.keep_last_checkpoints
        )
        if distributed.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            save_config(config, self.output_dir / "resolved_config.yaml")

    def resume(self, checkpoint_path: str | Path) -> None:
        payload = load_checkpoint(
            checkpoint_path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            # Keep checkpoint metadata and RNG states on CPU. Loading the full payload on a
            # CUDA device also moves the saved CPU RNG state, which torch.set_rng_state rejects.
            # Model and optimizer loading copy/migrate their tensors to the parameter devices.
            map_location="cpu",
        )
        saved_training = payload.get("config", {}).get("training", {})
        saved_loss = {**asdict(LossConfig()), **saved_training.get("loss", {})}
        if (saved_loss != asdict(self.config.training.loss)
                or saved_training.get("selection_metric", "ade") != self.config.training.selection_metric
                or saved_training.get("selection_collision_weight", 20.0) != self.config.training.selection_collision_weight):
            raise ValueError("Resume requires the saved loss and selection objective; use --init-checkpoint for a new objective")
        self.state.epoch = int(payload.get("epoch", -1)) + 1
        if self.state.epoch >= self.config.training.epochs:
            raise ValueError("This checkpoint has completed the configured epoch budget; start a new fine-tuning run")
        self.state.global_step = int(payload.get("global_step", 0))
        self.state.optimizer_steps = self.state.global_step
        extra = payload.get("extra", {})
        trainer_state = extra.get("trainer_state", {}) if isinstance(extra, dict) else {}
        self.state.optimizer_steps = int(
            trainer_state.get("optimizer_steps", self.state.global_step)
        )
        checkpoint_metrics = payload.get("metrics", {})
        fallback_value = (
            checkpoint_metrics.get(f"val_{self.config.training.selection_metric}") if isinstance(checkpoint_metrics, dict) else None
        )
        fallback_best = float(fallback_value) if isinstance(fallback_value, (int, float)) else math.inf
        self.state.best_metric = float(trainer_state.get("best_metric", fallback_best))
        early_stopping = extra.get("early_stopping", {}) if isinstance(extra, dict) else {}
        if isinstance(early_stopping, dict):
            best = early_stopping.get("best")
            self.early_stopping.best = float(best) if best is not None else None
            self.early_stopping.bad_epochs = int(early_stopping.get("bad_epochs", 0))
        rng_states = extra.get("rng_states", []) if isinstance(extra, dict) else []
        if isinstance(rng_states, list) and self.distributed.rank < len(rng_states):
            rank_state = rng_states[self.distributed.rank]
            if isinstance(rank_state, dict):
                restore_rng_state(rank_state)
        LOGGER.info("Resumed from %s at epoch %d", checkpoint_path, self.state.epoch)

    def _forward_loss(self, batch: dict[str, Any], model: nn.Module | None = None):
        policy = self.model if model is None else model
        output = policy(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            ego_pose=batch["ego_pose"],
            ego_state=batch["ego_state"],
            camera_geometry=batch.get("camera_geometry"),
        )
        loss = self.loss_function(
            output,
            target_xy=batch["trajectory"],
            target_yaw=batch["trajectory_yaw"],
            target_mask=batch["trajectory_mask"],
            target_speed=batch["trajectory_speed"],
            obstacle_boxes=batch.get("obstacle_boxes"),
            obstacle_mask=batch.get("obstacle_mask"),
            obstacle_observation_mask=batch.get("obstacle_observation_mask"),
        )
        return output, loss

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        if hasattr(self.train_loader.sampler, "set_epoch"):
            self.train_loader.sampler.set_epoch(epoch)
        accumulation = self.config.training.gradient_accumulation_steps
        self.optimizer.zero_grad(set_to_none=True)
        metrics = MetricLogger()
        initial_optimizer_steps = self.state.optimizer_steps
        started = time.perf_counter()
        progress = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc=f"Train {epoch + 1}",
            disable=not self.distributed.is_main,
            leave=False,
        )
        for batch_index, batch in progress:
            moved = move_to_device(batch, self.device)
            window_start = (batch_index // accumulation) * accumulation
            window_size = min(accumulation, len(self.train_loader) - window_start)
            should_step = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(
                self.train_loader
            )
            sync_context = nullcontext()
            if self.distributed.enabled and not should_step and hasattr(self.model, "no_sync"):
                sync_context = cast(Any, self.model).no_sync()
            with sync_context:
                with autocast_context(self.device, self.dtype):
                    output, loss_output = self._forward_loss(moved)
                    scaled_loss = loss_output.total / window_size
                self.scaler.scale(scaled_loss).backward()

            batch_size = moved["trajectory"].shape[0]
            metrics.update(loss_output.detached(), weight=batch_size)
            if should_step:
                self.scaler.unscale_(self.optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.training.max_grad_norm
                )
                if torch.isfinite(gradient_norm):
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.state.global_step += 1
                    self.state.optimizer_steps += 1
                else:
                    LOGGER.warning("Non-finite gradient norm at batch %d; optimizer step skipped", batch_index)
                    self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            if self.distributed.is_main and (
                batch_index % self.config.training.log_every == 0 or should_step
            ):
                display = metrics.averages()
                progress.set_postfix(loss=f"{display.get('loss', 0):.4f}")
                if should_step:
                    self.tensorboard.log(display, self.state.global_step, prefix="train_step")
                    self.tensorboard.log(
                        current_learning_rates(self.optimizer), self.state.global_step, prefix="lr"
                    )
        if self.state.optimizer_steps == initial_optimizer_steps:
            raise RuntimeError(
                "Epoch completed without an optimizer update. Check dataset size, precision "
                "and non-finite gradient warnings; this run must not be reported as trained."
            )
        metrics.synchronize(self.device)
        result = metrics.averages()
        result["seconds"] = time.perf_counter() - started
        result["samples_per_second"] = len(self.train_loader.dataset) / max(result["seconds"], 1e-9)
        return result

    @torch.inference_mode()
    def validate(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        # Nonpadding evaluation shards can have unequal lengths (including zero).
        # Bypass DDP forward buffer broadcasts; synchronize aggregate metrics afterward.
        validation_model = unwrap_model(self.model)
        losses = MetricLogger()
        trajectory_metrics = TrajectoryMetricAccumulator()
        progress = tqdm(
            self.val_loader,
            desc=f"Val {epoch + 1}",
            disable=not self.distributed.is_main,
            leave=False,
        )
        for batch in progress:
            moved = move_to_device(batch, self.device)
            with autocast_context(self.device, self.dtype):
                output, loss_output = self._forward_loss(moved, model=validation_model)
            batch_size = moved["trajectory"].shape[0]
            losses.update(loss_output.detached(), weight=batch_size)
            trajectory_metrics.update(
                compute_batch_metrics(
                    output.trajectory.float(),
                    moved["trajectory"].float(),
                    moved["trajectory_mask"],
                    waypoint_interval=self.config.data.waypoint_interval,
                    miss_threshold=self.config.evaluation.miss_threshold_meters,
                    predicted_log_std=output.log_std.float() if output.log_std is not None else None,
                    command_types=batch["command_types"],
                )
            )
            trajectory_metrics.update_values(planning_diagnostics(output, moved, self.config))
        trajectory_metrics.synchronize(self.device)
        losses.synchronize(self.device)
        return add_selection_score({**losses.averages(), **trajectory_metrics.compute()}, self.config)

    def _save(self, filename: str, epoch: int, metrics: dict[str, float]) -> None:
        local_rng_state = capture_rng_state()
        if self.distributed.enabled:
            rng_states: list[dict[str, Any] | None] = [None] * self.distributed.world_size
            torch.distributed.all_gather_object(rng_states, local_rng_state)
        else:
            rng_states = [local_rng_state]
        if not self.distributed.is_main:
            return
        save_checkpoint(
            self.output_dir / "checkpoints" / filename,
            unwrap_model(self.model),
            config=self.config,
            epoch=epoch,
            global_step=self.state.global_step,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            metrics=metrics,
            extra={
                "trainer_state": {
                    "optimizer_steps": self.state.optimizer_steps,
                    "best_metric": self.state.best_metric,
                },
                "early_stopping": {
                    "best": self.early_stopping.best,
                    "bad_epochs": self.early_stopping.bad_epochs,
                },
                "rng_states": rng_states,
            },
        )

    def fit(self) -> dict[str, float]:
        final_metrics: dict[str, float] = {}
        try:
            for epoch in range(self.state.epoch, self.config.training.epochs):
                self.state.epoch = epoch
                train_metrics = self.train_one_epoch(epoch)
                should_validate = (epoch + 1) % self.config.training.validate_every == 0
                val_metrics = self.validate(epoch) if should_validate else {}
                record = {
                    "epoch": epoch + 1,
                    "global_step": self.state.global_step,
                    **{f"train_{key}": value for key, value in train_metrics.items()},
                    **{f"val_{key}": value for key, value in val_metrics.items()},
                    **{f"lr_{key}": value for key, value in current_learning_rates(self.optimizer).items()},
                }
                final_metrics = record
                if self.distributed.is_main:
                    self.history.append(record)
                    self.tensorboard.log(train_metrics, epoch + 1, prefix="train_epoch")
                    self.tensorboard.log(val_metrics, epoch + 1, prefix="val")
                    LOGGER.info(
                        "Epoch %d/%d | train loss %.4f | val ADE %s | val FDE %s",
                        epoch + 1,
                        self.config.training.epochs,
                        train_metrics.get("loss", float("nan")),
                        f"{val_metrics['ade']:.4f}" if "ade" in val_metrics else "n/a",
                        f"{val_metrics['fde']:.4f}" if "fde" in val_metrics else "n/a",
                    )

                prefixed = {f"val_{key}": value for key, value in val_metrics.items()}
                improved = False
                should_stop = False
                selection = self.config.training.selection_metric
                if selection in val_metrics:
                    improved, should_stop = self.early_stopping.update(val_metrics[selection])
                    if improved:
                        self.state.best_metric = val_metrics[selection]
                if (epoch + 1) % self.config.training.save_every == 0:
                    self._save(f"epoch-{epoch + 1:04d}.pt", epoch, prefixed)
                    if self.distributed.is_main:
                        self.retention.prune()
                self._save("last.pt", epoch, prefixed)
                if improved:
                    self._save("best.pt", epoch, prefixed)
                if should_stop:
                    LOGGER.info(
                        "Early stopping after %d epochs without improvement",
                        self.early_stopping.bad_epochs,
                    )
                    break
            return final_metrics
        finally:
            if self.distributed.is_main:
                self.history.export_csv()
            self.tensorboard.close()
