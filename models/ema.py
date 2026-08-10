"""Exponential moving average for optional stable evaluation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be between 0 and 1")
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name not in self.shadow:
                continue
            self.shadow[name].lerp_(parameter.detach(), 1.0 - self.decay)

    @torch.no_grad()
    def apply(self, model: nn.Module) -> None:
        if self.backup:
            raise RuntimeError("EMA weights are already applied")
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = parameter.detach().clone()
                parameter.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.backup:
                parameter.copy_(self.backup[name])
        self.backup.clear()

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        self.apply(model)
        try:
            yield
        finally:
            self.restore(model)

    def state_dict(self) -> dict[str, object]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, object]) -> None:
        decay = state.get("decay")
        shadow = state.get("shadow")
        if not isinstance(decay, (int, float)) or not isinstance(shadow, dict):
            raise ValueError("Invalid EMA state")
        if not all(isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in shadow.items()):
            raise ValueError("EMA shadow state must map parameter names to tensors")
        self.decay = float(decay)
        self.shadow = {str(name): value for name, value in shadow.items()}

