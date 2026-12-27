"""Experimental RoadVLA trajectory adjustment, strictly for offline validation.

The function consumes a plan, the model yaw and speed, and the measured speed
of the vehicle at the current frame. The returned object contains geometry only.
It does not provide updated acceleration controls or calibrated uncertainty.
"""

from dataclasses import dataclass

import torch


@dataclass
class AdjustedPlan:
    trajectory: torch.Tensor
    speed: torch.Tensor
    yaw: torch.Tensor
    active: torch.Tensor
    map_active: torch.Tensor | None = None
    profile_index: torch.Tensor | None = None


@torch.inference_mode()
def adjust_speed(trajectory, predicted_yaw, predicted_speed, measured_speed, has_history):
    """Apply the pre-defined speed blend at the 12 half-second RoadVLA points.

    The first frame of each scene has no speed history. Set has_history=False
    there and whenever the sensor estimate is unavailable or invalid.
    """
    if trajectory.ndim != 3 or trajectory.shape[1:] != (12, 2):
        raise ValueError("Expected [batch,12,2] at 0.5 second intervals")
    if predicted_yaw.shape != trajectory.shape[:2] or predicted_speed.shape != trajectory.shape[:2]:
        raise ValueError("Predicted heading and speed must have shape [batch,12]")
    device = trajectory.device
    b = trajectory.shape[0]
    current = torch.as_tensor(measured_speed, device=device, dtype=torch.float64)
    past = torch.as_tensor(has_history, device=device)
    if current.shape != (b,) or past.shape != (b,) or past.dtype != torch.bool:
        raise ValueError("Measured speed and boolean availability should have shape [batch]")
    if not all(torch.isfinite(x).all() for x in (trajectory, predicted_yaw, predicted_speed)):
        raise ValueError("Model output contains non-finite values")
    if torch.any(predicted_speed < 0):
        raise ValueError("Expected speed magnitudes")
    xy = trajectory.double()
    d = torch.diff(xy, dim=1, prepend=torch.zeros_like(xy[:, :1]))
    n = torch.linalg.vector_norm(d, dim=-1)
    active = past & torch.isfinite(current) & (current >= 0.10) & (n[:, 0] >= 0.05)
    valid = active[:, None] & (n >= 0.05)
    decay = 0.5 * torch.exp(-torch.arange(12, device=device, dtype=torch.float64) * 0.5)
    new_distance = torch.where(valid, n + (current[:, None] * 0.5 - n) * decay, n)
    ratio = torch.where(valid, new_distance / n.clamp_min(0.05), torch.ones_like(n))
    corrected = torch.cumsum(d * ratio[..., None], dim=1)
    xy_out = torch.where(active[:, None, None], corrected, xy).float()
    # Positive scaling does not rotate the displacements. Preserve the
    # original yaw and the previous heading whenever the plan is nearly still.
    idx = torch.arange(1, 13, device=device)
    src = torch.where(predicted_speed.float() >= 0.10, idx, 0).cummax(dim=1).values
    held = torch.cat([torch.zeros_like(predicted_yaw[:, :1]), predicted_yaw], 1).gather(1, src)
    spd = torch.where(active[:, None], new_distance * 2, predicted_speed.double()).float()
    return AdjustedPlan(xy_out, spd, held.float(), active)
