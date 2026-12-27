"""Observation-only planning with the released six-camera model."""

from pathlib import Path
from typing import Any

import torch

from dataset.cameras import NUSCENES_CAMERAS
from models.checkpoint import load_checkpoint
from models.cruise import refine_cruise
from models.heading import align_heading
from models.motion_prior import COMMANDS, _motion_state, refine_plan
from models.progress import choose_progress
from models.registry import build_model_and_tokenizer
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


@torch.inference_mode()
def plan_trajectory(
    output,
    prior,
    progress,
    state,
    commands,
    history,
    *,
    recent=None,
    speed_limit=None,
    map_root=None,
    pose=None,
    locations=None,
):
    """Select progress, guide the route and connect it to measured ego motion."""
    path = refine_plan(output, prior, state, commands, history, recent)
    if progress is not None:
        motion = _motion_state(state, history, recent)
        ids = torch.tensor([COMMANDS.index(c) for c in commands], device=state.device)
        goal = progress(motion, state, ids, output.auxiliary["front_context"])
        path = choose_progress(path, motion, commands, history, goal, speed_limit=speed_limit)
    elif speed_limit is not None:
        raise ValueError("Speed limits require a checkpoint with a learned progress cost")
    if map_root is not None:
        from models.lane_guidance import guide_plan

        path = guide_plan(path, pose, commands, locations, map_root)
    if progress is not None:
        path = align_heading(path, motion, commands, recent)
        path = refine_cruise(path, motion, state, commands, recent, speed_limit=speed_limit)
    return path


class Planner:
    def __init__(
        self, checkpoint: Path = WEIGHTS, device: str = "auto", *, compact: bool = False
    ) -> None:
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
        self.progress = (
            state["progress"].to(self.device).eval() if state.get("progress") is not None else None
        )
        del state
        self.model.eval()
        if compact:
            from dataset.instructions import navigation_prompts
            from models.command_table import CommandTable

            with autocast_context(self.device, self.dtype):
                self.model.language_encoder = CommandTable.build(
                    self.model.language_encoder.to(self.device),
                    self.tokenizer,
                    navigation_prompts(),
                    self.c.data.max_text_length,
                    self.device,
                )
        self.model.to(self.device)

    @torch.inference_mode()
    def plan(self, inputs, history, *, recent=None, speed_limit=None, map_root: Path | None = None):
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
        return plan_trajectory(
            pred,
            self.prior,
            self.progress,
            inputs["ego_state"],
            inputs["command_types"],
            history,
            recent=recent,
            speed_limit=speed_limit,
            map_root=map_root,
            pose=inputs["ego_pose"],
            locations=[m["location"] for m in inputs["metadata"]] if map_root is not None else None,
        )
