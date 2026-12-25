"""PyTorch dataset and collation for RoadVLA manifests."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence, Sized
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, Sampler

from dataset.cameras import CAMERA_FEATURE_DIM, camera_features
from dataset.geometry import quaternion_yaw
from dataset.instructions import render_navigation_instruction
from dataset.maneuver_sampling import ORACLE_COMMANDS, ManeuverBalancedSampler, observed_maneuver
from dataset.manifest import read_manifest
from dataset.obstacles import load_obstacle_targets
from dataset.schema import FrameRecord
from utils.config import AugmentationConfig, DataConfig, ExperimentConfig
from utils.paths import resolve_manifest_asset, resolve_project_path
from utils.transforms import ImageNormalization, RoadImageTransform, load_rgb_image

ImageFile.LOAD_TRUNCATED_IMAGES = False


class TokenizerProtocol(Protocol):
    pad_token_id: int

    def batch_encode(
        self, texts: Sequence[str], max_length: int
    ) -> dict[str, torch.Tensor]: ...


@dataclass
class RoadVLASample:
    pixel_values: torch.Tensor
    trajectory: torch.Tensor
    trajectory_yaw: torch.Tensor
    trajectory_speed: torch.Tensor
    trajectory_mask: torch.Tensor
    ego_pose: torch.Tensor
    ego_state: torch.Tensor
    instruction: str
    command_type: str
    command_source: str
    record_id: str
    image_path: str
    metadata: dict[str, Any]
    camera_geometry: torch.Tensor | None = None
    view_paths: dict[str, str] | None = None
    obstacle_boxes: torch.Tensor | None = None
    obstacle_mask: torch.Tensor | None = None
    obstacle_observation_mask: torch.Tensor | None = None


class RoadVLADataset(Dataset[RoadVLASample]):
    """Map-style dataset backed by a validated JSONL manifest.

    Images are loaded lazily to keep process startup fast. Geometric augmentation is disabled
    by default because a camera flip changes traffic handedness. If explicitly enabled for a
    compatible dataset, y coordinates and yaw labels are mirrored.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        dataset_root: str | Path,
        image_size: int,
        augmentation: AugmentationConfig | None = None,
        normalization: ImageNormalization | None = None,
        validate_records: bool = True,
        expected_waypoints: int | None = None,
        image_loader: Callable[[Path], Image.Image] | None = None,
        use_trajectory_oracle_commands: bool = False,
        cameras: Sequence[str] = (),
        collision_supervision: bool = False,
        max_camera_time_skew_seconds: float = 0.15,
    ) -> None:
        self.manifest_path = resolve_project_path(manifest_path)
        self.dataset_root = resolve_project_path(dataset_root)
        self.image_size = int(image_size)
        self.cameras = tuple(cameras)
        self.collision_supervision = collision_supervision
        self.max_camera_time_skew_seconds = max_camera_time_skew_seconds
        self.augmentation = augmentation or AugmentationConfig(enabled=False)
        self.normalization = normalization or ImageNormalization()
        if self.augmentation.horizontal_flip_probability and (self.cameras or collision_supervision):
            raise ValueError("Horizontal flips are unsupported with camera geometry or obstacle targets")
        self.records = read_manifest(self.manifest_path, validate=validate_records)
        self.oracle_commands = (
            [ORACLE_COMMANDS[observed_maneuver(record)] for record in self.records]
            if use_trajectory_oracle_commands else None
        )
        self.expected_waypoints = expected_waypoints
        self.image_loader = image_loader or self._default_image_loader
        self.image_transform = RoadImageTransform(
            image_size=self.image_size,
            normalization=self.normalization,
            enable_color_jitter=self.augmentation.enabled,
            brightness=self.augmentation.brightness,
            contrast=self.augmentation.contrast,
            saturation=self.augmentation.saturation,
        )
        if not self.records:
            raise ValueError(f"Manifest contains no samples: {self.manifest_path}")
        if expected_waypoints is not None:
            invalid = [
                (record.id, len(record.trajectory.waypoints))
                for record in self.records
                if len(record.trajectory.waypoints) != expected_waypoints
            ]
            if invalid:
                preview = ", ".join(f"{key} ({count})" for key, count in invalid[:5])
                raise ValueError(
                    f"{len(invalid)} records do not have {expected_waypoints} waypoints: {preview}"
                )

    @staticmethod
    def _default_image_loader(path: Path) -> Image.Image:
        return load_rgb_image(path)

    def __len__(self) -> int:
        return len(self.records)

    def image_path_for(self, record: FrameRecord) -> Path:
        return resolve_manifest_asset(
            record.image_path,
            manifest_path=self.manifest_path,
            dataset_root=self.dataset_root,
        )

    def _transform_image(self, image: Image.Image, flip: bool) -> torch.Tensor:
        return self.image_transform(image, horizontal_flip=flip)

    def __getitem__(self, index: int) -> RoadVLASample:
        record = self.records[index]
        path = self.image_path_for(record)
        if not path.is_file():
            raise FileNotFoundError(
                f"Image for record {record.id!r} is missing: {path}. "
                "Check data.root and the manifest image_path values."
            )
        image = self.image_loader(path)
        flip = self.augmentation.enabled and (
            random.random() < self.augmentation.horizontal_flip_probability
        )
        pixel_values = self._transform_image(image, flip=flip)
        geometry = None
        view_paths = None
        if self.cameras:
            images, features, view_paths = [], [], {}
            for name in self.cameras:
                if name not in record.camera_views:
                    raise ValueError(f"Record {record.id}: missing required camera {name}; reprocess data")
                view = record.camera_views[name]
                view_path = resolve_manifest_asset(view["image_path"], self.manifest_path, self.dataset_root)
                view_paths[name] = str(view_path)
                images.append(self._transform_image(self.image_loader(view_path), flip=False))
                values = camera_features(view, record.timestamp_us)
                if abs(values[-1]) > self.max_camera_time_skew_seconds:
                    raise ValueError(f"Record {record.id}: excessive camera time offset for {name}")
                features.append(values)
            pixel_values = torch.stack(images)
            geometry = torch.tensor(features, dtype=torch.float32).reshape(len(self.cameras), CAMERA_FEATURE_DIM)
        obstacle_boxes = obstacle_mask = obstacle_observation_mask = None
        if self.collision_supervision:
            target = record.obstacles
            if target is None:
                raise ValueError(f"Record {record.id}: missing collision targets; reprocess data")
            target = load_obstacle_targets(dict(target), self.manifest_path)
            steps = len(record.trajectory.waypoints) + 1
            agents = target["agents"]
            obstacle_boxes = torch.zeros(max(1, len(agents)), steps, 5, dtype=torch.float32)
            obstacle_mask = torch.zeros(max(1, len(agents)), steps, dtype=torch.bool)
            for actor, agent in enumerate(agents):
                obstacle_boxes[actor] = torch.tensor(agent["boxes"], dtype=torch.float32)
                obstacle_mask[actor] = torch.tensor(agent["valid_mask"], dtype=torch.bool)
            obstacle_observation_mask = torch.tensor(target["observation_mask"], dtype=torch.bool)

        trajectory = torch.tensor(record.trajectory.as_xy(), dtype=torch.float32)
        yaw = torch.tensor(record.trajectory.as_yaw(), dtype=torch.float32)
        speed = torch.tensor(record.trajectory.as_speed(), dtype=torch.float32)
        mask = torch.tensor(record.trajectory.valid_mask, dtype=torch.bool)
        if flip:
            trajectory[:, 1].neg_()
            yaw.neg_()
        command_type = record.navigation_command.command_type
        instruction = record.instruction
        navigation_metadata = asdict(record.navigation_command)
        if self.oracle_commands is not None:
            command_type = self.oracle_commands[index]
            instruction = render_navigation_instruction(record.id, command_type)
            navigation_metadata.update(
                source="trajectory_oracle", source_ref="observed_future_geometry",
                target_independent=False, issued_at_timestamp_us=None, route_context={},
            )
        if flip and command_type in {"turn_left", "turn_right"}:
            command_type = "turn_right" if command_type == "turn_left" else "turn_left"
            instruction = render_navigation_instruction(f"{record.id}:horizontal_flip", command_type)
        ego = record.ego_state
        ego_pose = torch.tensor(
            [
                ego.translation_global[0],
                ego.translation_global[1],
                quaternion_yaw(ego.rotation_global),
            ],
            dtype=torch.float32,
        )
        ego_state = torch.tensor(
            [ego.speed_mps, ego.acceleration_mps2, ego.yaw_rate_rps], dtype=torch.float32
        )
        if flip:
            ego_state[2].neg_()
        return RoadVLASample(
            pixel_values=pixel_values,
            trajectory=trajectory,
            trajectory_yaw=yaw,
            trajectory_speed=speed,
            trajectory_mask=mask,
            ego_pose=ego_pose,
            ego_state=ego_state,
            instruction=instruction,
            command_type=command_type,
            command_source=navigation_metadata["source"],
            record_id=record.id,
            image_path=str(path),
            camera_geometry=geometry, view_paths=view_paths,
            obstacle_boxes=obstacle_boxes, obstacle_mask=obstacle_mask,
            obstacle_observation_mask=obstacle_observation_mask,
            metadata={
                "scene_token": record.scene_token,
                "sample_token": record.sample_token,
                "timestamp_us": record.timestamp_us,
                "location": record.location,
                "tags": list(record.tags),
                "navigation_command": {
                    **navigation_metadata,
                    "command_type": command_type,
                    "text": instruction,
                },
                **dict(record.metadata),
                **({"command_policy": {
                    "source": "trajectory_oracle",
                    "source_ref": "observed_future_geometry",
                    "target_independent": False,
                }} if self.oracle_commands is not None else {}),
            },
        )

    def sample_weights(self, tag_weights: dict[str, float]) -> torch.Tensor:
        weights = []
        for record in self.records:
            value = max((tag_weights.get(tag, 1.0) for tag in record.tags), default=1.0)
            weights.append(value)
        return torch.tensor(weights, dtype=torch.double)

    def describe(self) -> dict[str, Any]:
        lengths = [len(record.instruction.split()) for record in self.records]
        command_types = sorted({record.navigation_command.command_type for record in self.records})
        command_sources = sorted({record.navigation_command.source for record in self.records})
        return {
            "manifest": str(self.manifest_path),
            "dataset_root": str(self.dataset_root),
            "samples": len(self),
            "scenes": len({record.scene_token for record in self.records}),
            "mean_instruction_words": float(np.mean(lengths)),
            "max_instruction_words": max(lengths),
            "command_types": command_types,
            "command_sources": command_sources,
            "waypoints": len(self.records[0].trajectory.waypoints),
        }


class RoadVLACollator:
    def __init__(self, tokenizer: TokenizerProtocol, max_text_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_text_length = int(max_text_length)

    def __call__(self, samples: Sequence[RoadVLASample]) -> dict[str, Any]:
        if not samples:
            raise ValueError("Cannot collate an empty batch")
        tokenized = self.tokenizer.batch_encode(
            [sample.instruction for sample in samples], max_length=self.max_text_length
        )
        result: dict[str, Any] = {
            "pixel_values": torch.stack([sample.pixel_values for sample in samples]),
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "trajectory": torch.stack([sample.trajectory for sample in samples]),
            "trajectory_yaw": torch.stack([sample.trajectory_yaw for sample in samples]),
            "trajectory_speed": torch.stack([sample.trajectory_speed for sample in samples]),
            "trajectory_mask": torch.stack([sample.trajectory_mask for sample in samples]),
            "ego_pose": torch.stack([sample.ego_pose for sample in samples]),
            "ego_state": torch.stack([sample.ego_state for sample in samples]),
            "instructions": [sample.instruction for sample in samples],
            "command_types": [sample.command_type for sample in samples],
            "command_sources": [sample.command_source for sample in samples],
            "record_ids": [sample.record_id for sample in samples],
            "image_paths": [sample.image_path for sample in samples],
            "metadata": [sample.metadata for sample in samples],
        }
        if any(sample.camera_geometry is not None for sample in samples):
            if not all(sample.camera_geometry is not None for sample in samples):
                raise ValueError("Cannot mix single-camera and multi-camera samples")
            result["camera_geometry"] = torch.stack([cast(torch.Tensor, sample.camera_geometry) for sample in samples])
            result["view_paths"] = [sample.view_paths for sample in samples]
        if any(sample.obstacle_boxes is not None for sample in samples):
            if not all(sample.obstacle_boxes is not None for sample in samples):
                raise ValueError("Cannot mix annotated and unannotated collision samples")
            boxes = [cast(torch.Tensor, sample.obstacle_boxes) for sample in samples]
            masks = [cast(torch.Tensor, sample.obstacle_mask) for sample in samples]
            maximum = max(value.shape[0] for value in boxes)
            padded_boxes, padded_masks = [], []
            for value, valid in zip(boxes, masks, strict=True):
                padding = maximum - value.shape[0]
                padded_boxes.append(torch.nn.functional.pad(value, (0, 0, 0, 0, 0, padding)))
                padded_masks.append(torch.nn.functional.pad(valid, (0, 0, 0, padding)))
            result["obstacle_boxes"] = torch.stack(padded_boxes)
            result["obstacle_mask"] = torch.stack(padded_masks)
            result["obstacle_observation_mask"] = torch.stack([
                cast(torch.Tensor, sample.obstacle_observation_mask) for sample in samples])
        if "token_type_ids" in tokenized:
            result["token_type_ids"] = tokenized["token_type_ids"]
        return result


class DistributedEvalSampler(torch.utils.data.Sampler[int]):
    """Shard evaluation data across ranks without padding or duplicating samples."""

    def __init__(
        self,
        dataset: Sized,
        num_replicas: int | None = None,
        rank: int | None = None,
    ) -> None:
        if num_replicas is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError("DistributedEvalSampler requires an initialized process group")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError("DistributedEvalSampler requires an initialized process group")
            rank = torch.distributed.get_rank()
        if num_replicas <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("Invalid distributed sampler rank or replica count")
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        remaining = len(self.dataset) - self.rank
        return max(0, (remaining + self.num_replicas - 1) // self.num_replicas)


def build_dataset(
    data_config: DataConfig,
    split: str,
    training: bool,
) -> RoadVLADataset:
    manifests = {
        "train": data_config.train_manifest,
        "val": data_config.val_manifest,
        "test": data_config.test_manifest,
    }
    if split not in manifests:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(manifests)}")
    augmentation = data_config.augmentation if training else AugmentationConfig(enabled=False)
    return RoadVLADataset(
        manifest_path=manifests[split],
        dataset_root=data_config.root,
        image_size=data_config.image_size,
        augmentation=augmentation,
        expected_waypoints=data_config.num_waypoints,
        use_trajectory_oracle_commands=data_config.use_trajectory_oracle_commands,
        cameras=data_config.cameras,
        collision_supervision=data_config.collision_supervision,
        max_camera_time_skew_seconds=data_config.max_camera_time_skew_seconds,
    )


def build_dataloader(
    dataset: RoadVLADataset,
    tokenizer: TokenizerProtocol,
    data_config: DataConfig,
    training: bool,
    distributed: bool = False,
    seed: int = 42,
) -> DataLoader[dict[str, Any]]:
    sampler: Sampler[int] | None = None
    if training and data_config.balance_observed_maneuvers:
        sampler = ManeuverBalancedSampler(
            dataset.records, data_config.batch_size,
            rank=torch.distributed.get_rank() if distributed else 0,
            world_size=torch.distributed.get_world_size() if distributed else 1,
            seed=seed,
        )
    elif distributed:
        if training:
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset, shuffle=True, drop_last=True
            )
        else:
            sampler = DistributedEvalSampler(dataset)
    workers = max(0, data_config.num_workers)
    available_samples = len(cast(Sized, sampler)) if sampler is not None else len(dataset)
    return DataLoader(
        dataset,  # type: ignore[arg-type]
        batch_size=data_config.batch_size,
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=data_config.pin_memory,
        persistent_workers=data_config.persistent_workers and workers > 0,
        drop_last=training and available_samples >= data_config.batch_size,
        collate_fn=RoadVLACollator(tokenizer, data_config.max_text_length),
    )


def build_dataloaders(
    config: ExperimentConfig,
    tokenizer: TokenizerProtocol,
    include_test: bool = False,
    distributed: bool = False,
) -> dict[str, DataLoader[dict[str, Any]]]:
    splits = ["train", "val"] + (["test"] if include_test else [])
    result: dict[str, DataLoader[dict[str, Any]]] = {}
    for split in splits:
        dataset = build_dataset(config.data, split, training=split == "train")
        result[split] = build_dataloader(
            dataset=dataset,
            tokenizer=tokenizer,
            data_config=config.data,
            training=split == "train",
            distributed=distributed,
            seed=config.project.seed,
        )
    return result
