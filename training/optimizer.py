"""AdamW parameter grouping and warmup-cosine schedule."""

from __future__ import annotations

import math

import torch
from torch import nn

from utils.config import TrainingConfig


def _should_decay(name: str, parameter: nn.Parameter) -> bool:
    lowercase = name.lower()
    if parameter.ndim <= 1:
        return False
    return not any(token in lowercase for token in ("bias", "norm", "embedding"))


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    groups: dict[tuple[str, bool], list[nn.Parameter]] = {
        ("encoder", True): [],
        ("encoder", False): [],
        ("policy", True): [],
        ("policy", False): [],
    }
    encoder_prefixes = ("vision_encoder.", "language_encoder.")
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        family = "encoder" if name.startswith(encoder_prefixes) else "policy"
        groups[(family, _should_decay(name, parameter))].append(parameter)
    parameter_groups = []
    for (family, decay), parameters in groups.items():
        if not parameters:
            continue
        learning_rate = (
            config.encoder_learning_rate if family == "encoder" else config.learning_rate
        )
        parameter_groups.append(
            {
                "params": parameters,
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "weight_decay": config.weight_decay if decay else 0.0,
                "group_name": f"{family}_{'decay' if decay else 'no_decay'}",
            }
        )
    if not parameter_groups:
        raise ValueError("Model has no trainable parameters")
    return torch.optim.AdamW(parameter_groups, betas=(0.9, 0.95), eps=1e-8)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_learning_rate_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup_steps = min(max(0, warmup_steps), max(total_steps - 1, 0))

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-8)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_learning_rate_ratio + (1.0 - min_learning_rate_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def current_learning_rates(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    return {
        str(group.get("group_name", f"group_{index}")): float(group["lr"])
        for index, group in enumerate(optimizer.param_groups)
    }


def count_optimizer_parameters(optimizer: torch.optim.Optimizer) -> int:
    identifiers = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    return sum(
        parameter.numel()
        for group in optimizer.param_groups
        for parameter in group["params"]
        if id(parameter) in identifiers
    )
