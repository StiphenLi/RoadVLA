"""Typed configuration loading and validation.

The project deliberately uses plain YAML plus dataclasses instead of a large configuration
framework. This keeps every command understandable, makes Windows paths predictable, and
allows configurations to be serialized into checkpoints without custom resolvers.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any, TypeVar, cast, get_type_hints

import yaml

T = TypeVar("T")


@dataclass
class ProjectConfig:
    name: str = "roadvla"
    seed: int = 42
    output_dir: str = "outputs/default"
    device: str = "auto"
    deterministic: bool = False


@dataclass
class AugmentationConfig:
    enabled: bool = True
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.10
    horizontal_flip_probability: float = 0.0


@dataclass
class DataConfig:
    root: str = "data/nuscenes"
    processed_dir: str = "data/processed/nuscenes-mini"
    train_manifest: str = "data/processed/nuscenes-mini/train.jsonl"
    val_manifest: str = "data/processed/nuscenes-mini/val.jsonl"
    test_manifest: str = "data/processed/nuscenes-mini/test.jsonl"
    version: str = "v1.0-mini"
    camera: str = "CAM_FRONT"
    cameras: list[str] = field(default_factory=list)
    max_camera_time_skew_seconds: float = 0.15
    collision_supervision: bool = False
    navigation_commands: str | None = None
    command_fallback: str = "map_context"
    map_command_lookahead_meters: float = 35.0
    map_lane_search_radius_meters: float = 5.0
    image_size: int = 224
    horizon_seconds: float = 6.0
    waypoint_interval: float = 0.5
    num_waypoints: int = 12
    max_text_length: int = 96
    batch_size: int = 4
    balance_observed_maneuvers: bool = False
    use_trajectory_oracle_commands: bool = False
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


@dataclass
class VisionConfig:
    name: str = "google/siglip-base-patch16-224"
    backend: str = "siglip"
    output_dim: int = 768
    trainable: bool = False
    unfreeze_last_n_layers: int = 0
    gradient_checkpointing: bool = False


@dataclass
class LanguageConfig:
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    backend: str = "qwen"
    output_dim: int = 896
    trainable: bool = False
    unfreeze_last_n_layers: int = 2
    gradient_checkpointing: bool = True
    trust_remote_code: bool = False
    use_lora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05


@dataclass
class FusionConfig:
    hidden_dim: int = 512
    num_latents: int = 32
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.10
    feedforward_multiplier: int = 4
    position_scale_meters: float = 1000.0


@dataclass
class ActionHeadConfig:
    num_waypoints: int = 12
    hidden_dim: int = 512
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.10
    predict_uncertainty: bool = True
    predict_controls: bool = True
    max_step_distance: float = 12.0
    delta_parameterization: str = "signed"


@dataclass
class ModelConfig:
    profile: str = "base"
    vision: VisionConfig = field(default_factory=VisionConfig)
    language: LanguageConfig = field(default_factory=LanguageConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    action_head: ActionHeadConfig = field(default_factory=ActionHeadConfig)


@dataclass
class LossConfig:
    trajectory_weight: float = 1.0
    endpoint_weight: float = 0.5
    endpoint_longitudinal_multiplier: float = 1.0
    cumulative_distance_weight: float = 0.0
    smoothness_weight: float = 0.1
    heading_weight: float = 0.1
    speed_weight: float = 0.1
    control_weight: float = 0.05
    uncertainty_regularizer: float = 0.001
    huber_delta: float = 1.0
    collision_weight: float = 0.0
    collision_margin_meters: float = 0.5
    collision_substeps: int = 5
    ego_length_meters: float = 4.084
    ego_width_meters: float = 1.85
    ego_center_offset_meters: float = 0.0


@dataclass
class TrainingConfig:
    epochs: int = 20
    learning_rate: float = 2e-4
    encoder_learning_rate: float = 1e-5
    weight_decay: float = 0.05
    warmup_steps: int = 200
    min_learning_rate_ratio: float = 0.05
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    precision: str = "auto"
    compile: bool = False
    log_every: int = 10
    validate_every: int = 1
    save_every: int = 1
    keep_last_checkpoints: int = 3
    early_stopping_patience: int = 6
    resume: str | None = None
    selection_metric: str = "ade"
    selection_collision_weight: float = 20.0
    loss: LossConfig = field(default_factory=LossConfig)


@dataclass
class EvaluationConfig:
    miss_threshold_meters: float = 2.0
    save_predictions: bool = True
    save_visualizations: bool = True
    max_visualizations: int = 50
    output_dir: str = "outputs/default/evaluation"


@dataclass
class ExperimentConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def validate(self) -> None:
        """Fail early on configuration mistakes that would otherwise be hard to diagnose."""
        errors: list[str] = []
        if self.data.num_waypoints <= 0:
            errors.append("data.num_waypoints must be positive")
        if self.data.image_size <= 0:
            errors.append("data.image_size must be positive")
        if self.data.horizon_seconds <= 0:
            errors.append("data.horizon_seconds must be positive")
        if self.data.waypoint_interval <= 0:
            errors.append("data.waypoint_interval must be positive")
        if self.data.max_text_length < 2:
            errors.append("data.max_text_length must be at least 2")
        if self.data.batch_size <= 0:
            errors.append("data.batch_size must be positive")
        if self.data.num_workers < 0:
            errors.append("data.num_workers must be non-negative")
        from dataset.cameras import NUSCENES_CAMERAS

        cameras = self.data.cameras
        if (not isinstance(cameras, list) or len(set(cameras)) != len(cameras)
                or any(camera not in NUSCENES_CAMERAS for camera in cameras)):
            errors.append("data.cameras must be a list of unique nuScenes camera names")
        if cameras and self.data.camera not in cameras:
            errors.append("data.camera (reference view) must be included in data.cameras")
        if not math.isfinite(self.data.max_camera_time_skew_seconds) or self.data.max_camera_time_skew_seconds <= 0:
            errors.append("data.max_camera_time_skew_seconds must be positive")
        if (cameras or self.data.collision_supervision) and self.data.augmentation.horizontal_flip_probability:
            errors.append("Horizontal flips are unsupported for calibrated cameras or collision targets")
        augmentation = self.data.augmentation
        for name in ("brightness", "contrast", "saturation"):
            if float(getattr(augmentation, name)) < 0:
                errors.append(f"data.augmentation.{name} must be non-negative")
        if not 0.0 <= augmentation.horizontal_flip_probability <= 1.0:
            errors.append("data.augmentation.horizontal_flip_probability must be in [0, 1]")
        if self.data.command_fallback not in {"map_context", "require_external", "trajectory_oracle"}:
            errors.append("data.command_fallback must be map_context, require_external or trajectory_oracle")
        if self.data.map_command_lookahead_meters <= 0:
            errors.append("data.map_command_lookahead_meters must be positive")
        if self.data.map_lane_search_radius_meters <= 0:
            errors.append("data.map_lane_search_radius_meters must be positive")
        if self.model.action_head.num_waypoints != self.data.num_waypoints:
            errors.append(
                "model.action_head.num_waypoints must match data.num_waypoints "
                f"({self.model.action_head.num_waypoints} != {self.data.num_waypoints})"
            )
        if self.data.waypoint_interval > 0:
            expected = self.data.horizon_seconds / self.data.waypoint_interval
            if abs(expected - self.data.num_waypoints) > 1e-6:
                errors.append(
                    "horizon_seconds / waypoint_interval must equal num_waypoints "
                    f"({expected} != {self.data.num_waypoints})"
                )
        for name, value in (
            ("train_fraction", self.data.train_fraction),
            ("val_fraction", self.data.val_fraction),
        ):
            if not 0.0 <= value <= 1.0:
                errors.append(f"data.{name} must be between 0 and 1")
        if self.data.train_fraction + self.data.val_fraction >= 1.0:
            errors.append("train_fraction + val_fraction must be smaller than 1")
        if self.model.vision.backend not in {"tiny", "siglip"}:
            errors.append("vision.backend must be tiny or siglip")
        if self.model.vision.output_dim <= 0:
            errors.append("vision.output_dim must be positive")
        if self.model.vision.unfreeze_last_n_layers < 0:
            errors.append("vision.unfreeze_last_n_layers must be non-negative")
        if self.model.language.backend not in {"tiny", "qwen"}:
            errors.append("language.backend must be tiny or qwen")
        if self.model.language.output_dim <= 0:
            errors.append("language.output_dim must be positive")
        if self.model.language.unfreeze_last_n_layers < 0:
            errors.append("language.unfreeze_last_n_layers must be non-negative")
        if self.model.language.lora_rank <= 0 or self.model.language.lora_alpha <= 0:
            errors.append("language LoRA rank and alpha must be positive")
        if not 0.0 <= self.model.language.lora_dropout < 1.0:
            errors.append("language.lora_dropout must be in [0, 1)")
        if self.model.fusion.hidden_dim <= 0:
            errors.append("fusion.hidden_dim must be positive")
        if self.model.fusion.num_heads <= 0:
            errors.append("fusion.num_heads must be positive")
        elif self.model.fusion.hidden_dim % self.model.fusion.num_heads:
            errors.append("fusion.hidden_dim must be divisible by fusion.num_heads")
        if self.model.fusion.num_latents <= 0 or self.model.fusion.num_layers <= 0:
            errors.append("fusion.num_latents and fusion.num_layers must be positive")
        if not 0.0 <= self.model.fusion.dropout < 1.0:
            errors.append("fusion.dropout must be in [0, 1)")
        if self.model.fusion.position_scale_meters <= 0:
            errors.append("fusion.position_scale_meters must be positive")
        if self.model.action_head.hidden_dim != self.model.fusion.hidden_dim:
            errors.append("action_head.hidden_dim must equal fusion.hidden_dim")
        if self.model.action_head.num_heads <= 0:
            errors.append("action_head.num_heads must be positive")
        elif self.model.action_head.hidden_dim % self.model.action_head.num_heads:
            errors.append("action_head.hidden_dim must be divisible by action_head.num_heads")
        if self.model.action_head.num_layers <= 0:
            errors.append("action_head.num_layers must be positive")
        if self.model.action_head.max_step_distance <= 0:
            errors.append("action_head.max_step_distance must be positive")
        if self.model.action_head.delta_parameterization not in {"signed", "forward_only"}:
            errors.append("action_head.delta_parameterization must be signed or forward_only")
        if not 0.0 <= self.model.action_head.dropout < 1.0:
            errors.append("action_head.dropout must be in [0, 1)")
        if self.training.epochs <= 0:
            errors.append("training.epochs must be positive")
        if self.training.learning_rate <= 0 or self.training.encoder_learning_rate <= 0:
            errors.append("training learning rates must be positive")
        if self.training.weight_decay < 0:
            errors.append("training.weight_decay must be non-negative")
        if not 0.0 <= self.training.min_learning_rate_ratio <= 1.0:
            errors.append("training.min_learning_rate_ratio must be in [0, 1]")
        if self.training.warmup_steps < 0:
            errors.append("training.warmup_steps must be non-negative")
        if self.training.gradient_accumulation_steps < 1:
            errors.append("gradient_accumulation_steps must be at least 1")
        if self.training.max_grad_norm <= 0:
            errors.append("training.max_grad_norm must be positive")
        for name, value in (
            ("log_every", self.training.log_every),
            ("validate_every", self.training.validate_every),
            ("save_every", self.training.save_every),
            ("keep_last_checkpoints", self.training.keep_last_checkpoints),
            ("early_stopping_patience", self.training.early_stopping_patience),
        ):
            if value < 1:
                errors.append(f"training.{name} must be at least 1")
        if self.training.precision not in {"auto", "fp32", "fp16", "bf16"}:
            errors.append("training.precision must be auto, fp32, fp16, or bf16")
        if self.training.loss.huber_delta <= 0:
            errors.append("training.loss.huber_delta must be positive")
        loss = self.training.loss
        if not isinstance(loss.collision_substeps, int) or loss.collision_substeps < 1:
            errors.append("training.loss.collision_substeps must be at least 1")
        for name in ("collision_weight", "collision_margin_meters", "ego_length_meters",
                     "ego_width_meters", "ego_center_offset_meters"):
            if not math.isfinite(getattr(loss, name)):
                errors.append(f"training.loss.{name} must be finite")
        if loss.ego_length_meters <= 0 or loss.ego_width_meters <= 0 or loss.collision_margin_meters < 0:
            errors.append("Collision footprint dimensions must be positive; margin must be non-negative")
        if loss.collision_weight > 0 and not self.data.collision_supervision:
            errors.append("collision_weight > 0 requires data.collision_supervision=true")
        if self.training.selection_metric not in {"ade", "planning_score"}:
            errors.append("training.selection_metric must be ade or planning_score")
        if self.training.selection_metric == "planning_score" and not self.data.collision_supervision:
            errors.append("planning_score requires data.collision_supervision=true")
        if self.training.selection_collision_weight < 0:
            errors.append("selection_collision_weight must be non-negative")
        for item in dataclasses.fields(self.training.loss):
            if (
                item.name.endswith("_weight") or item.name == "uncertainty_regularizer"
            ) and float(getattr(self.training.loss, item.name)) < 0:
                errors.append(f"training.loss.{item.name} must be non-negative")
        if self.evaluation.miss_threshold_meters <= 0:
            errors.append("evaluation.miss_threshold_meters must be positive")
        if self.evaluation.max_visualizations < 0:
            errors.append("evaluation.max_visualizations must be non-negative")
        if errors:
            raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key == "_base_":
            continue
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_yaml_with_base(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    path = path.resolve()
    seen = seen or set()
    if path in seen:
        chain = " -> ".join(str(item) for item in [*seen, path])
        raise ValueError(f"Circular _base_ configuration chain: {chain}")
    seen.add(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Top-level YAML value must be a mapping: {path}")
    base_name = raw.get("_base_")
    if base_name is None:
        return raw
    base = _load_yaml_with_base(path.parent / str(base_name), seen)
    return _deep_merge(base, raw)


def _from_dict(cls: type[T], values: Mapping[str, Any], prefix: str = "") -> T:
    """Recursively instantiate a dataclass and reject unknown keys."""
    field_map = {item.name: item for item in dataclasses.fields(cast(Any, cls))}
    unknown = sorted(set(values) - set(field_map))
    if unknown:
        where = prefix or cls.__name__
        raise KeyError(f"Unknown configuration keys under {where}: {unknown}")
    type_hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, field_info in field_map.items():
        if name not in values:
            if field_info.default is MISSING and field_info.default_factory is MISSING:
                raise KeyError(f"Missing required configuration key: {prefix}{name}")
            continue
        value = values[name]
        target_type = type_hints.get(name, field_info.type)
        if dataclasses.is_dataclass(target_type) and isinstance(value, Mapping):
            kwargs[name] = _from_dict(cast(type[Any], target_type), value, prefix=f"{prefix}{name}.")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _parse_override(text: str) -> tuple[list[str], Any]:
    if "=" not in text:
        raise ValueError(f"Override must have key=value syntax, got: {text!r}")
    raw_key, raw_value = text.split("=", 1)
    keys = [part.strip() for part in raw_key.split(".") if part.strip()]
    if not keys:
        raise ValueError(f"Override has an empty key: {text!r}")
    return keys, yaml.safe_load(raw_value)


def _set_nested(config: dict[str, Any], keys: list[str], value: Any) -> None:
    cursor = config
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            raise KeyError(f"Cannot override unknown mapping: {'.'.join(keys[:-1])}")
        cursor = cursor[key]
    if keys[-1] not in cursor:
        raise KeyError(f"Cannot override unknown key: {'.'.join(keys)}")
    cursor[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load a YAML experiment, apply CLI overrides, construct and validate dataclasses."""
    values = _load_yaml_with_base(Path(path))
    for override in overrides or []:
        keys, value = _parse_override(override)
        _set_nested(values, keys, value)
    config = _from_dict(ExperimentConfig, values)
    config.validate()
    return config


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False, allow_unicode=True)
