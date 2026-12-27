"""Lossless trainable-weight release. No optimizer, samples or frozen backbones."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from models.motion_prior import MotionPrior
from models.progress import TravelCost
from models.revisions import REVISIONS


def fingerprint(values: dict[str, torch.Tensor]) -> str:
    sha = hashlib.sha256()
    for name, t in sorted(values.items()):
        cpu = t.detach().cpu().contiguous()
        sha.update(
            json.dumps([name, list(cpu.shape), str(cpu.dtype)], separators=(",", ":")).encode()
        )
        sha.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def export_release(
    model: nn.Module,
    path: Path,
    epoch: int,
    global_step: int,
    prior: MotionPrior,
    progress: TravelCost | None = None,
) -> None:
    config: Any = model.experiment_config
    values = dict(model.state_dict())
    names = {k for k, p in model.named_parameters() if p.requires_grad}
    if not names or len(config.data.cameras) != 6:
        raise ValueError("Expected the surround network with trainable weights")
    params = {k: values[k].detach().cpu().contiguous().clone() for k in sorted(names)}
    motion = {key: v.detach().cpu().contiguous() for key, v in prior.state_dict().items()}
    params.update({"motion_prior." + key: v for key, v in motion.items()})
    meta = dict(
        motion_sha256=fingerprint(motion),
        format="roadvla-surround",
        epoch=str(epoch),
        global_step=str(global_step),
        revisions=json.dumps(REVISIONS, sort_keys=True),
        state_sha256=fingerprint(values),
        config=json.dumps(
            {
                "model": config.to_dict()["model"],
                "data": {
                    k: getattr(config.data, k)
                    for k in [
                        "camera",
                        "cameras",
                        "image_size",
                        "num_waypoints",
                        "waypoint_interval",
                        "max_text_length",
                    ]
                },
            },
            sort_keys=True,
        ),
    )
    if progress is not None:
        learned = {k: t.detach().cpu().contiguous() for k, t in progress.state_dict().items()}
        params.update({"progress." + k: t for k, t in learned.items()})
        meta["progress_sha256"] = fingerprint(learned)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(params, str(path), metadata=meta)


def read_release(path: Path, model: nn.Module) -> dict[str, Any]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        info = f.metadata() or {}
    if info.get("format") != "roadvla-surround" or json.loads(info["revisions"]) != REVISIONS:
        raise ValueError("Unsupported release or backbone revisions")
    tensors = load_file(str(path), device="cpu")
    motion = {
        k.removeprefix("motion_prior."): tensors.pop(k)
        for k in list(tensors)
        if k.startswith("motion_prior.")
    }
    if not motion or fingerprint(motion) != info.get("motion_sha256"):
        raise ValueError("Motion prior fingerprint mismatch")
    with torch.random.fork_rng(devices=[]):
        prior = MotionPrior()
    prior.load_state_dict(motion, strict=True)
    learned = {
        k.removeprefix("progress."): tensors.pop(k)
        for k in list(tensors)
        if k.startswith("progress.")
    }
    progress = None
    if learned or "progress_sha256" in info:
        if not learned or fingerprint(learned) != info.get("progress_sha256"):
            raise ValueError("Progress cost fingerprint mismatch")
        with torch.random.fork_rng(devices=[]):
            progress = TravelCost().eval()
        progress.load_state_dict(learned, strict=True)
    required = {k for k, p in model.named_parameters() if p.requires_grad}
    if set(tensors) != required:
        raise ValueError("Released weight keys do not match the surround configuration")
    state = dict(model.state_dict())
    state.update(tensors)
    if fingerprint(state) != info["state_sha256"]:
        raise ValueError(
            "Full model fingerprint mismatch. Check the pinned backbones and release asset."
        )
    return dict(
        model=state,
        motion_prior=prior.eval(),
        progress=progress,
        config=json.loads(info["config"]),
        epoch=int(info["epoch"]),
        global_step=int(info["global_step"]),
        checkpoint_version=2,
    )
