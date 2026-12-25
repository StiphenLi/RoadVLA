"""Evaluation loop with metrics, prediction export, and qualitative artifacts."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from evaluation.collision import add_selection_score, planning_diagnostics
from evaluation.metrics import TrajectoryMetricAccumulator, compute_batch_metrics
from evaluation.report import write_html_report, write_metrics_json
from evaluation.safety import aggregate_kinematic_statistics, kinematic_violation_rates
from evaluation.visualization import save_trajectory_visualization
from models.losses import CompositeTrajectoryLoss
from utils.config import ExperimentConfig
from utils.device import autocast_context, move_to_device, synchronize
from utils.serialization import atomic_write_jsonl


class Evaluator:
    def __init__(
        self,
        model: nn.Module,
        dataloader,
        config: ExperimentConfig,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        output_dir: str | Path | None = None,
        loss_function: CompositeTrajectoryLoss | None = None,
    ) -> None:
        self.model = model
        self.dataloader = dataloader
        self.config = config
        self.device = device
        self.dtype = dtype
        self.output_dir = Path(output_dir or config.evaluation.output_dir).resolve()
        self.loss_function = loss_function

    @torch.inference_mode()
    def run(self) -> dict[str, float]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model.eval()
        accumulator = TrajectoryMetricAccumulator()
        prediction_records: list[dict[str, Any]] = []
        visualization_paths: list[Path] = []
        loss_sum = 0.0
        loss_count = 0
        total_inference_seconds = 0.0
        kinematic_predictions: list[torch.Tensor] = []
        kinematic_masks: list[torch.Tensor] = []

        progress = tqdm(self.dataloader, desc="Evaluating", leave=False)
        for batch in progress:
            moved = move_to_device(batch, self.device)
            synchronize(self.device)
            start = time.perf_counter()
            with autocast_context(self.device, self.dtype):
                output = self.model(
                    pixel_values=moved["pixel_values"],
                    input_ids=moved["input_ids"],
                    attention_mask=moved["attention_mask"],
                    ego_pose=moved["ego_pose"],
                    ego_state=moved["ego_state"],
                    camera_geometry=moved.get("camera_geometry"),
                )
                if self.loss_function is not None:
                    loss_output = self.loss_function(
                        output,
                        target_xy=moved["trajectory"],
                        target_yaw=moved["trajectory_yaw"],
                        target_mask=moved["trajectory_mask"],
                        target_speed=moved["trajectory_speed"],
                        obstacle_boxes=moved.get("obstacle_boxes"),
                        obstacle_mask=moved.get("obstacle_mask"),
                        obstacle_observation_mask=moved.get("obstacle_observation_mask"),
                    )
                    loss_sum += float(loss_output.total.detach().cpu()) * len(batch["record_ids"])
                    loss_count += len(batch["record_ids"])
            synchronize(self.device)
            total_inference_seconds += time.perf_counter() - start

            metrics = compute_batch_metrics(
                output.trajectory.float(),
                moved["trajectory"].float(),
                moved["trajectory_mask"],
                waypoint_interval=self.config.data.waypoint_interval,
                miss_threshold=self.config.evaluation.miss_threshold_meters,
                predicted_log_std=output.log_std.float() if output.log_std is not None else None,
                command_types=batch["command_types"],
            )
            accumulator.update(metrics)
            accumulator.update_values(planning_diagnostics(output, moved, self.config))
            kinematic_predictions.append(output.trajectory.float().cpu())
            kinematic_masks.append(moved["trajectory_mask"].bool().cpu())

            prediction_cpu = output.trajectory.float().cpu().numpy()
            target_cpu = moved["trajectory"].float().cpu().numpy()
            mask_cpu = moved["trajectory_mask"].bool().cpu().numpy()
            std_cpu = (
                torch.exp(output.log_std.float()).cpu().numpy()
                if output.log_std is not None
                else None
            )
            for index, record_id in enumerate(batch["record_ids"]):
                record = {
                    "id": record_id,
                    "instruction": batch["instructions"][index],
                    "navigation_command": batch["metadata"][index]["navigation_command"],
                    "image_path": batch["image_paths"][index],
                    "view_paths": batch.get("view_paths", [None] * len(batch["record_ids"]))[index],
                    "prediction_xy": prediction_cpu[index].tolist(),
                    "target_xy": target_cpu[index].tolist(),
                    "valid_mask": mask_cpu[index].tolist(),
                    "metadata": batch["metadata"][index],
                }
                if std_cpu is not None:
                    record["prediction_std"] = std_cpu[index].tolist()
                prediction_records.append(record)
                if (
                    self.config.evaluation.save_visualizations
                    and len(visualization_paths) < self.config.evaluation.max_visualizations
                ):
                    safe_name = "".join(
                        character if character.isalnum() or character in "-_" else "_"
                        for character in record_id
                    )
                    destination = self.output_dir / "visualizations" / f"{safe_name}.png"
                    visualization_paths.append(
                        save_trajectory_visualization(
                            image_path=batch["image_paths"][index],
                            instruction=batch["instructions"][index],
                            prediction_xy=prediction_cpu[index],
                            target_xy=target_cpu[index],
                            valid_mask=mask_cpu[index],
                            predicted_std=std_cpu[index] if std_cpu is not None else None,
                            output_path=destination,
                            title=record_id,
                        )
                    )

        final_metrics = add_selection_score(accumulator.compute(), self.config)
        if loss_count:
            final_metrics["loss"] = loss_sum / loss_count
        sample_count = len(prediction_records)
        final_metrics["samples"] = float(sample_count)
        final_metrics["inference_seconds"] = total_inference_seconds
        final_metrics["samples_per_second"] = sample_count / max(total_inference_seconds, 1e-9)
        if kinematic_predictions:
            all_predictions = torch.cat(kinematic_predictions, dim=0)
            all_masks = torch.cat(kinematic_masks, dim=0)
            final_metrics.update(
                aggregate_kinematic_statistics(
                    all_predictions,
                    all_masks,
                    self.config.data.waypoint_interval,
                )
            )
            final_metrics.update(
                kinematic_violation_rates(
                    all_predictions,
                    all_masks,
                    self.config.data.waypoint_interval,
                )
            )

        if self.config.evaluation.save_predictions:
            atomic_write_jsonl(self.output_dir / "predictions.jsonl", prediction_records)
        metadata = {
            "project": self.config.project.name,
            "model_profile": self.config.model.profile,
            "dataset_version": self.config.data.version,
            "manifest": str(getattr(self.dataloader.dataset, "manifest_path", "")),
            "device": str(self.device),
            "precision": str(self.dtype),
            "cameras": list(self.config.data.cameras) or [self.config.data.camera],
            "collision_protocol": "sampled_oriented_bev_annotations" if self.config.data.collision_supervision else "disabled",
            "collision_substeps": self.config.training.loss.collision_substeps,
            "collision_training_margin_meters": self.config.training.loss.collision_margin_meters,
            "ego_center_offset_meters": self.config.training.loss.ego_center_offset_meters,
            "ego_footprint_meters": [self.config.training.loss.ego_length_meters,
                                     self.config.training.loss.ego_width_meters],
            "command_policy": "trajectory_oracle" if (
                self.config.data.use_trajectory_oracle_commands
                or self.config.data.command_fallback == "trajectory_oracle"
            ) else self.config.data.command_fallback,
        }
        write_metrics_json(self.output_dir / "metrics.json", final_metrics, metadata)
        write_html_report(
            self.output_dir / "report.html",
            final_metrics,
            metadata,
            visualizations=visualization_paths,
        )
        return final_metrics
