"""Open-loop imitation and command-compliance metrics for ego trajectory planning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import torch


def _validate_shapes(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("prediction and target must have equal shape [B, T, 2]")
    if mask.shape != prediction.shape[:2]:
        raise ValueError("mask must have shape [B, T]")
    valid = mask.bool()
    if torch.any(valid.sum(dim=1) == 0):
        raise ValueError("Every sample requires at least one valid waypoint")
    if torch.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("mask must be a valid prefix followed by padding")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("prediction and target must be finite")
    return valid


def last_valid(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    indices = mask.long().sum(dim=1).clamp_min(1) - 1
    rows = torch.arange(values.shape[0], device=values.device)
    return values[rows, indices]


def angular_difference(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(left - right), torch.cos(left - right))


def trajectory_headings(xy: torch.Tensor) -> torch.Tensor:
    origin = torch.zeros_like(xy[:, :1])
    delta = torch.diff(torch.cat([origin, xy], dim=1), dim=1)
    return torch.atan2(delta[..., 1], delta[..., 0])


def trajectory_speeds(xy: torch.Tensor, interval: float) -> torch.Tensor:
    origin = torch.zeros_like(xy[:, :1])
    delta = torch.diff(torch.cat([origin, xy], dim=1), dim=1)
    return torch.linalg.vector_norm(delta, dim=-1) / interval


def lateral_longitudinal_error(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    origin = torch.zeros_like(target[:, :1])
    target_delta = torch.diff(torch.cat([origin, target], dim=1), dim=1)
    norm = torch.linalg.vector_norm(target_delta, dim=-1, keepdim=True)
    moving = norm > 1e-6
    forward = target_delta / norm.clamp_min(1e-6)
    default_forward = torch.zeros_like(forward[:, 0])
    default_forward[:, 0] = 1.0
    previous_forward = default_forward
    corrected = []
    for index in range(forward.shape[1]):
        current = torch.where(moving[:, index], forward[:, index], previous_forward)
        corrected.append(current)
        previous_forward = current
    forward = torch.stack(corrected, dim=1)
    left = torch.stack([-forward[..., 1], forward[..., 0]], dim=-1)
    error = prediction - target
    longitudinal = torch.sum(error * forward, dim=-1)
    lateral = torch.sum(error * left, dim=-1)
    return lateral, longitudinal


def navigation_command_compliance(
    prediction: torch.Tensor,
    mask: torch.Tensor,
    command_types: Sequence[str],
    lateral_threshold_meters: float = 1.5,
    stop_threshold_meters: float = 2.0,
) -> torch.Tensor:
    """Return per-sample compliance; follow-lane commands are intentionally not scored."""
    if len(command_types) != prediction.shape[0]:
        raise ValueError("command_types length must equal batch size")
    endpoint = last_valid(prediction, mask.bool())
    result = torch.full(
        (prediction.shape[0],),
        float("nan"),
        dtype=prediction.dtype,
        device=prediction.device,
    )
    for index, command_type in enumerate(command_types):
        lateral = endpoint[index, 1]
        if command_type == "turn_left":
            result[index] = (lateral >= lateral_threshold_meters).to(prediction.dtype)
        elif command_type == "turn_right":
            result[index] = (lateral <= -lateral_threshold_meters).to(prediction.dtype)
        elif command_type == "go_straight":
            result[index] = (lateral.abs() < lateral_threshold_meters).to(prediction.dtype)
        elif command_type == "stop":
            # "Stop and hold" must not reward a path that departs and returns to origin.
            distances = torch.linalg.vector_norm(prediction[index], dim=-1)
            held_position = (distances[mask[index].bool()] <= stop_threshold_meters).all()
            result[index] = held_position.to(prediction.dtype)
    return result


@dataclass
class BatchTrajectoryMetrics:
    ade: torch.Tensor
    fde: torch.Tensor
    miss: torch.Tensor
    lateral_mae: torch.Tensor
    longitudinal_mae: torch.Tensor
    heading_mae_deg: torch.Tensor
    speed_mae_mps: torch.Tensor
    endpoint_lateral_abs: torch.Tensor
    endpoint_longitudinal_abs: torch.Tensor
    command_compliance: torch.Tensor | None = None
    nll: torch.Tensor | None = None
    coverage_1sigma: torch.Tensor | None = None
    coverage_2sigma: torch.Tensor | None = None

    def means(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if value is not None:
                result[item.name] = float(value.float().mean().detach().cpu())
        return result


def _per_sample_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(values.dtype)
    numerator = (values * weights).flatten(1).sum(dim=1)
    denominator = weights.expand_as(values).flatten(1).sum(dim=1).clamp_min(1)
    return numerator / denominator


def compute_batch_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    waypoint_interval: float = 0.5,
    miss_threshold: float = 2.0,
    predicted_log_std: torch.Tensor | None = None,
    command_types: Sequence[str] | None = None,
) -> BatchTrajectoryMetrics:
    valid = _validate_shapes(prediction, target, mask)
    displacement = torch.linalg.vector_norm(prediction - target, dim=-1)
    ade = _per_sample_masked_mean(displacement, valid)
    fde = last_valid(displacement, valid)
    lateral, longitudinal = lateral_longitudinal_error(prediction, target)
    headings_prediction = trajectory_headings(prediction)
    headings_target = trajectory_headings(target)
    heading_error = angular_difference(headings_prediction, headings_target).abs() * (180.0 / math.pi)
    speed_error = (
        trajectory_speeds(prediction, waypoint_interval)
        - trajectory_speeds(target, waypoint_interval)
    ).abs()

    nll = None
    coverage_1sigma = None
    coverage_2sigma = None
    if predicted_log_std is not None:
        if predicted_log_std.shape != prediction.shape:
            raise ValueError("predicted_log_std must have shape [B, T, 2]")
        if not torch.isfinite(predicted_log_std).all():
            raise ValueError("predicted_log_std must be finite")
        error = prediction - target
        variance = torch.exp(2.0 * predicted_log_std)
        gaussian = 0.5 * (error.square() / variance + 2.0 * predicted_log_std + math.log(2 * math.pi))
        nll = _per_sample_masked_mean(gaussian, valid)
        standardized = error.abs() / torch.exp(predicted_log_std)
        # Marginal x/y coverage: each valid coordinate contributes once. This matches the
        # conventional interpretation of one- and two-sigma coverage for a diagonal Gaussian.
        coverage_1sigma = _per_sample_masked_mean((standardized <= 1.0).float(), valid)
        coverage_2sigma = _per_sample_masked_mean((standardized <= 2.0).float(), valid)

    return BatchTrajectoryMetrics(
        ade=ade,
        fde=fde,
        miss=(fde > miss_threshold).float(),
        lateral_mae=_per_sample_masked_mean(lateral.abs(), valid),
        longitudinal_mae=_per_sample_masked_mean(longitudinal.abs(), valid),
        heading_mae_deg=_per_sample_masked_mean(heading_error, valid),
        speed_mae_mps=_per_sample_masked_mean(speed_error, valid),
        endpoint_lateral_abs=last_valid(lateral.abs(), valid),
        endpoint_longitudinal_abs=last_valid(longitudinal.abs(), valid),
        command_compliance=(
            navigation_command_compliance(prediction, valid, command_types)
            if command_types is not None
            else None
        ),
        nll=nll,
        coverage_1sigma=coverage_1sigma,
        coverage_2sigma=coverage_2sigma,
    )


class TrajectoryMetricAccumulator:
    """Exact sample-weighted aggregation with optional distributed synchronization."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def update(self, metrics: BatchTrajectoryMetrics) -> None:
        self.update_values({item.name: getattr(metrics, item.name) for item in fields(metrics)})

    def update_values(self, metrics: Mapping[str, torch.Tensor | None]) -> None:
        for name, value in metrics.items():
            if value is None:
                continue
            finite = value.detach().float().flatten()
            finite = finite[torch.isfinite(finite)]
            if not len(finite):
                continue
            self.sums[name] = self.sums.get(name, 0.0) + float(finite.sum().cpu())
            self.counts[name] = self.counts.get(name, 0) + int(finite.numel())

    def compute(self) -> dict[str, float]:
        return {
            name: total / max(self.counts.get(name, 0), 1)
            for name, total in self.sums.items()
        }

    def reset(self) -> None:
        self.sums.clear()
        self.counts.clear()

    def state_dict(self) -> dict[str, Any]:
        return {"sums": dict(self.sums), "counts": dict(self.counts)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.sums = {name: float(value) for name, value in state["sums"].items()}
        self.counts = {name: int(value) for name, value in state["counts"].items()}

    def synchronize(self, device: torch.device) -> None:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return
        local_names = sorted(set(self.sums) | set(self.counts))
        gathered_names: list[list[str] | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered_names, local_names)
        names = sorted(
            {name for rank_names in gathered_names if rank_names for name in rank_names}
        )
        if not names:
            return
        values = torch.tensor(
            [[self.sums.get(name, 0.0), self.counts.get(name, 0)] for name in names],
            dtype=torch.float64,
            device=device,
        )
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
        for index, name in enumerate(names):
            self.sums[name] = float(values[index, 0].cpu())
            self.counts[name] = int(values[index, 1].cpu())


def stratified_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    tags: list[list[str]],
    waypoint_interval: float = 0.5,
    miss_threshold: float = 2.0,
) -> dict[str, dict[str, float]]:
    if len(tags) != predictions.shape[0]:
        raise ValueError("tags length must equal batch size")
    groups: dict[str, list[int]] = {}
    for index, sample_tags in enumerate(tags):
        for tag in set(sample_tags) | {"all"}:
            groups.setdefault(tag, []).append(index)
    result = {}
    for tag, indices in groups.items():
        selected = torch.tensor(indices, device=predictions.device)
        values = compute_batch_metrics(
            predictions.index_select(0, selected),
            targets.index_select(0, selected),
            masks.index_select(0, selected),
            waypoint_interval=waypoint_interval,
            miss_threshold=miss_threshold,
        )
        result[tag] = values.means()
    return result
