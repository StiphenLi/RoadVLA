"""Shared image and ego-pose transforms for training, evaluation, and inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from torchvision.transforms.v2 import ColorJitter


@dataclass(frozen=True)
class ImageNormalization:
    """Channel-wise normalization expected by the configured vision encoders."""

    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    def validate(self) -> None:
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("Image normalization requires three RGB means and standard deviations")
        if any(not math.isfinite(value) for value in (*self.mean, *self.std)):
            raise ValueError("Image normalization values must be finite")
        if any(value <= 0 for value in self.std):
            raise ValueError("Image normalization standard deviations must be positive")


class RoadImageTransform:
    """Resize, optionally augment, and normalize one RGB road image."""

    def __init__(
        self,
        image_size: int,
        normalization: ImageNormalization | None = None,
        *,
        enable_color_jitter: bool = False,
        brightness: float = 0.0,
        contrast: float = 0.0,
        saturation: float = 0.0,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        self.image_size = int(image_size)
        self.normalization = normalization or ImageNormalization()
        self.normalization.validate()
        self.enable_color_jitter = bool(enable_color_jitter)
        self.color_jitter = ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=0.0,
        )

    def __call__(self, image: Image.Image, *, horizontal_flip: bool = False) -> torch.Tensor:
        rgb = image.convert("RGB")
        resized = TF.resize(
            rgb,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        if self.enable_color_jitter:
            resized = self.color_jitter(resized)
        if horizontal_flip:
            resized = TF.hflip(resized)
        tensor = TF.pil_to_tensor(resized).float().div_(255.0)
        return TF.normalize(tensor, self.normalization.mean, self.normalization.std)


def load_rgb_image(path: str | Path) -> Image.Image:
    """Load an image eagerly and close the underlying file handle."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Image not found: {source}")
    with Image.open(source) as image:
        return image.convert("RGB")


def normalize_ego_pose(
    ego_pose: torch.Tensor,
    position_scale_meters: float,
) -> torch.Tensor:
    """Map ``[x_m, y_m, heading_rad]`` to ``[x/s, y/s, sin(h), cos(h)]``."""

    if ego_pose.ndim != 2 or ego_pose.shape[-1] != 3:
        raise ValueError(f"ego_pose must have shape [B, 3], got {tuple(ego_pose.shape)}")
    if position_scale_meters <= 0:
        raise ValueError("position_scale_meters must be positive")
    xy = ego_pose[..., :2] / float(position_scale_meters)
    heading = ego_pose[..., 2:3]
    return torch.cat([xy, torch.sin(heading), torch.cos(heading)], dim=-1)
