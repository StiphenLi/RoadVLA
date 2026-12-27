"""Versioned, atomic checkpoint save/load with configuration compatibility checks."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from utils.config import ExperimentConfig

CHECKPOINT_VERSION = 2

_CONFIG_COMPATIBILITY_FIELDS = (
    "data.camera",
    "data.cameras",
    "data.image_size",
    "data.num_waypoints",
    "data.waypoint_interval",
    "data.max_text_length",
    "model.vision.name",
    "model.vision.backend",
    "model.vision.output_dim",
    "model.language.name",
    "model.language.backend",
    "model.language.output_dim",
    "model.language.use_lora",
    "model.language.lora_rank",
    "model.fusion.hidden_dim",
    "model.fusion.num_latents",
    "model.fusion.num_layers",
    "model.fusion.num_heads",
    "model.fusion.position_scale_meters",
    "model.action_head.num_waypoints",
    "model.action_head.hidden_dim",
    "model.action_head.num_layers",
    "model.action_head.num_heads",
    "model.action_head.predict_uncertainty",
    "model.action_head.predict_controls",
    "model.action_head.max_step_distance",
    "model.action_head.delta_parameterization",
)


def _unwrap_model(model: nn.Module) -> nn.Module:
    current = model
    while True:
        if hasattr(current, "module"):
            current = cast(nn.Module, current.module)
            continue
        if hasattr(current, "_orig_mod"):
            current = cast(nn.Module, current._orig_mod)
            continue
        return current


def _state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    module = _unwrap_model(model)
    return {name: tensor.detach().cpu() for name, tensor in module.state_dict().items()}


def _nested_value(mapping: dict[str, Any], path: str) -> Any:
    value: Any = mapping
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _validate_config_compatibility(
    payload: dict[str, Any], model: nn.Module, *, allow_camera_upgrade: bool = False,
) -> None:
    module = _unwrap_model(model)
    current_config = getattr(module, "experiment_config", None)
    stored_config = payload.get("config")
    if current_config is None:
        return
    if not isinstance(stored_config, dict):
        raise RuntimeError("Checkpoint does not contain a compatible RoadVLA configuration")
    current = current_config.to_dict()
    mismatches = []
    for path in _CONFIG_COMPATIBILITY_FIELDS:
        saved_value = _nested_value(stored_config, path)
        if path == "data.cameras":
            saved_value = saved_value or []
            if allow_camera_upgrade and not saved_value:
                continue
        if path == "model.action_head.delta_parameterization" and saved_value is None:
            saved_value = "forward_only"
        current_value = _nested_value(current, path)
        if saved_value != current_value:
            mismatches.append(f"{path}: checkpoint={saved_value!r}, current={current_value!r}")
    if mismatches:
        raise RuntimeError(
            "Checkpoint configuration is incompatible with the current model:\n- "
            + "\n- ".join(mismatches)
        )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: ExperimentConfig,
    epoch: int,
    global_step: int,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    metrics: dict[str, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model": _state_dict_cpu(model),
        "config": config.to_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "metrics": metrics or {},
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()

    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise
    return destination


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
    validate_config: bool = True,
    allow_camera_upgrade: bool = False,
) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    if source.suffix == ".safetensors":
        from models.release import read_release
        if any(value is not None for value in (optimizer, scheduler, scaler)):
            raise ValueError("An inference release cannot resume optimizer state. Use --init-checkpoint.")
        payload = read_release(source, _unwrap_model(model))
    else:
        try:
            payload = torch.load(source, map_location=map_location, weights_only=False)
        except TypeError:
            payload = torch.load(source, map_location=map_location)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"File is not a RoadVLA checkpoint: {source}")
    version = int(payload.get("checkpoint_version", 0))
    if version > CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Checkpoint version {version} is newer than supported version {CHECKPOINT_VERSION}"
        )
    module = _unwrap_model(model)
    upgrading = bool(allow_camera_upgrade and getattr(module, "camera_names", ())
                     and not _nested_value(payload.get("config", {}), "data.cameras"))
    if upgrading and any(value is not None for value in (optimizer, scheduler, scaler)):
        raise ValueError("A camera upgrade is weight initialization only, not optimizer resume")
    if validate_config:
        _validate_config_compatibility(payload, model, allow_camera_upgrade=upgrading)
    incompatible = module.load_state_dict(payload["model"], strict=False if upgrading else strict)
    if upgrading:
        expected = {name for name in module.state_dict()
                    if name.startswith(("camera_embedding.", "camera_geometry_projection."))}
        if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected checkpoint differences during camera upgrade: {incompatible}")
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and "scheduler" in payload:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and "scaler" in payload:
        scaler.load_state_dict(payload["scaler"])
    payload["incompatible_keys"] = incompatible
    return payload


def checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    if Path(path).suffix == ".safetensors":
        import json

        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            info = handle.metadata() or {}
        if info.get("format") != "roadvla-surround-v1":
            raise ValueError("Unsupported SafeTensors file")
        return {"checkpoint_version": 2, "epoch": int(info["epoch"]),
                "global_step": int(info["global_step"]), "metrics": {},
                "config": json.loads(info["config"])}
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    return {
        "checkpoint_version": payload.get("checkpoint_version"),
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "metrics": payload.get("metrics", {}),
        "config": payload.get("config"),
    }
