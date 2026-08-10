from __future__ import annotations

import torch

from evaluation.metrics import (
    TrajectoryMetricAccumulator,
    compute_batch_metrics,
    navigation_command_compliance,
)
from evaluation.safety import kinematic_violation_rates


def test_perfect_prediction_has_zero_error():
    target = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    metrics = compute_batch_metrics(target, target, mask)
    assert metrics.ade.item() == 0
    assert metrics.fde.item() == 0
    assert metrics.miss.item() == 0


def test_mask_excludes_padded_waypoint():
    target = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [2.0, 0.0]]])
    prediction = target.clone()
    prediction[0, 2] = torch.tensor([100.0, 100.0])
    mask = torch.tensor([[True, True, False]])
    metrics = compute_batch_metrics(prediction, target, mask)
    assert metrics.ade.item() == 0
    assert metrics.fde.item() == 0


def test_accumulator_weights_samples():
    target = torch.zeros(2, 3, 2)
    mask = torch.ones(2, 3, dtype=torch.bool)
    accumulator = TrajectoryMetricAccumulator()
    accumulator.update(compute_batch_metrics(target, target, mask))
    result = accumulator.compute()
    assert result["ade"] == 0
    assert result["miss"] == 0


def test_kinematic_rates_are_finite():
    xy = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    result = kinematic_violation_rates(xy, torch.ones(1, 3, dtype=torch.bool), 0.5)
    assert all(0.0 <= value <= 1.0 for value in result.values())


def test_navigation_command_compliance_scores_plan_not_target():
    plans = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 2.0]],
            [[1.0, 0.0], [2.0, -2.0]],
            [[1.0, 0.1], [2.0, 0.2]],
            [[0.5, 0.0], [1.0, 0.0]],
        ]
    )
    mask = torch.ones(4, 2, dtype=torch.bool)
    result = navigation_command_compliance(
        plans, mask, ["turn_left", "turn_right", "go_straight", "stop"]
    )
    assert torch.equal(result, torch.ones(4))


def test_uncertainty_coverage_is_marginal_per_coordinate():
    target = torch.zeros(1, 1, 2)
    prediction = torch.tensor([[[0.5, 1.5]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    metrics = compute_batch_metrics(
        prediction,
        target,
        mask,
        predicted_log_std=torch.zeros_like(prediction),
    )
    assert metrics.coverage_1sigma is not None
    assert metrics.coverage_1sigma.item() == 0.5


def test_stationary_target_still_reports_longitudinal_error():
    target = torch.zeros(1, 3, 2)
    prediction = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    metrics = compute_batch_metrics(prediction, target, torch.ones(1, 3, dtype=torch.bool))
    assert metrics.endpoint_longitudinal_abs.item() == 3.0
    assert metrics.endpoint_lateral_abs.item() == 0.0
