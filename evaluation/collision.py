"""Shared collision/progress evaluation used by training validation and offline reports."""

from __future__ import annotations

from typing import Any

import torch

from models.collision import collision_statistics
from utils.config import ExperimentConfig


@torch.no_grad()
def planning_diagnostics(output, batch: dict[str, Any], config: ExperimentConfig) -> dict[str, torch.Tensor]:
    mask = batch["trajectory_mask"].bool()
    result = {}
    for name, xy in (("predicted", output.trajectory), ("target", batch["trajectory"])):
        xy = xy.float()
        delta = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1]))
        result[f"{name}_travel_meters"] = (torch.linalg.vector_norm(delta, dim=-1) * mask).sum(-1)
    if config.data.collision_supervision:
        kwargs = dict(
            obstacles=batch["obstacle_boxes"], obstacle_mask=batch["obstacle_mask"],
            observation_mask=batch["obstacle_observation_mask"], trajectory_mask=mask,
            config=config.training.loss,
        )
        result.update(collision_statistics(output.trajectory, output.yaw, **kwargs))
        truth = collision_statistics(batch["trajectory"], batch["trajectory_yaw"], **kwargs)
        result["target_collision_rate"] = truth["collision_rate"]
    return result


def add_selection_score(metrics: dict[str, float], config: ExperimentConfig) -> dict[str, float]:
    if config.training.selection_metric == "planning_score":
        if "collision_rate" not in metrics:
            raise ValueError("Cannot select a collision-aware checkpoint without observed collision metrics")
        metrics["planning_score"] = (
            metrics["ade"] + config.training.selection_collision_weight * metrics["collision_rate"]
        )
    return metrics
