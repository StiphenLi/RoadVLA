"""Observation-only planning with the released six-camera model."""

from pathlib import Path
from typing import Any

import torch

from dataset.cameras import NUSCENES_CAMERAS
from models.checkpoint import load_checkpoint
from models.motion_prior import combine_plan
from models.registry import build_model_and_tokenizer
from models.speed_adjust import adjust_speed
from utils.config import load_config
from utils.device import autocast_context, resolve_device, resolve_precision
from utils.paths import resolve_project_path

WEIGHTS = Path("checkpoints/roadvla-surround.safetensors")
PROFILE = "surround_collision"


def configure():
    c = load_config(
        resolve_project_path("configs/surround.yaml"),
        overrides=["data.batch_size=8", "data.num_workers=2", "data.persistent_workers=false"],
    )
    if (
        tuple(c.data.cameras) != tuple(NUSCENES_CAMERAS)
        or not c.data.collision_supervision
        or c.data.waypoint_interval != 0.5
        or c.data.num_waypoints != 12
        or c.model.profile != "surround_collision"
    ):
        raise RuntimeError("Requires RoadVLA six-camera collision checkpoint")
    return c


class Planner:
    def __init__(self, checkpoint: Path = WEIGHTS, device: str = "auto") -> None:
        self.c = configure()
        self.device = resolve_device(device)
        self.dtype = resolve_precision(self.c.training.precision, self.device)
        self.checkpoint = resolve_project_path(checkpoint)
        self.model: Any
        self.model, self.tokenizer = build_model_and_tokenizer(self.c)
        state = load_checkpoint(self.checkpoint, self.model, map_location="cpu")
        if state["epoch"] != 9 or state["global_step"] != 26720:
            raise RuntimeError("Invalid epoch")
        self.prior = state["motion_prior"].to(self.device).eval()
        del state
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def plan(self, inputs, history, *, map_root: Path | None = None):
        # Only observation keys are passed to the network and speed adjustment.
        with autocast_context(self.device, self.dtype):
            pred = self.model(
                **{
                    k: inputs[k]
                    for k in (
                        "pixel_values",
                        "input_ids",
                        "attention_mask",
                        "ego_pose",
                        "ego_state",
                        "camera_geometry",
                    )
                }
            )
        obs = inputs["ego_state"][:, 0].double()
        corrected = adjust_speed(pred.trajectory, pred.yaw, pred.speed, obs, history)
        plan = combine_plan(
            corrected, self.prior, inputs["ego_state"], inputs["command_types"], history
        )

        if map_root is not None:
            from models.lane_guidance import guide_plan

            plan = guide_plan(
                plan,
                inputs["ego_pose"],
                inputs["command_types"],
                [m["location"] for m in inputs["metadata"]],
                map_root,
            )
        return plan
