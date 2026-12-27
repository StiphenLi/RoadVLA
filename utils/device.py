"""Device, precision, and recursive tensor movement helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

import torch


def enable_activation_checkpointing(model: Any) -> None:
    """Use non-reentrant recomputation for frozen inputs on Transformers 4 and 5."""
    enable = getattr(model, "activation_checkpointing_enable", None)
    if callable(enable):
        enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available")
    return device


def resolve_precision(name: str, device: torch.device) -> torch.dtype:
    name = name.lower()
    if name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device.type == "cuda":
            return torch.float16
        return torch.float32
    mapping = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported precision: {name}")
    if device.type == "cpu" and mapping[name] == torch.float16:
        raise ValueError("fp16 autocast is not supported reliably on CPU; use fp32 or bf16")
    return mapping[name]


def autocast_context(device: torch.device, dtype: torch.dtype):
    if dtype == torch.float32:
        return nullcontext()
    if device.type not in {"cuda", "cpu"}:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def move_to_device(value: Any, device: torch.device, non_blocking: bool = True) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=non_blocking)
    if isinstance(value, Mapping):
        return {
            key: move_to_device(item, device, non_blocking) for key, item in value.items()
        }
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(move_to_device(item, device, non_blocking) for item in value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        moved = [move_to_device(item, device, non_blocking) for item in value]
        return tuple(moved) if isinstance(value, tuple) else moved
    return value


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_summary(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    scale = 1024.0**3
    return {
        "allocated_gb": torch.cuda.memory_allocated(device) / scale,
        "reserved_gb": torch.cuda.memory_reserved(device) / scale,
        "peak_allocated_gb": torch.cuda.max_memory_allocated(device) / scale,
    }
