from __future__ import annotations

import pytest
import torch

from dataset.create_demo_data import create_demo_dataset
from dataset.nuscenes_dataset import build_dataloaders
from models.registry import build_model_and_tokenizer
from utils.config import load_config


@pytest.mark.integration
def test_demo_dataset_to_model(project_root, tmp_path):
    root = tmp_path / "demo"
    splits = create_demo_dataset(root, samples=18, num_waypoints=8, interval=0.5)
    assert all(splits[name] for name in ("train", "val", "test"))
    assert all(
        record.navigation_command.target_independent
        and record.instruction == record.navigation_command.text
        for records in splits.values()
        for record in records
    )
    overrides = [
        f"data.root={root.as_posix()}",
        f"data.processed_dir={root.as_posix()}",
        f"data.train_manifest={(root / 'train.jsonl').as_posix()}",
        f"data.val_manifest={(root / 'val.jsonl').as_posix()}",
        f"data.test_manifest={(root / 'test.jsonl').as_posix()}",
    ]
    config = load_config(project_root / "configs" / "tiny.yaml", overrides=overrides)
    model, tokenizer = build_model_and_tokenizer(config)
    loaders = build_dataloaders(config, tokenizer, include_test=True)
    batch = next(iter(loaders["train"]))
    assert len(batch["command_types"]) == batch["trajectory"].shape[0]
    assert batch["ego_pose"].shape == (batch["trajectory"].shape[0], 3)
    with torch.inference_mode():
        output = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            ego_pose=batch["ego_pose"],
            ego_state=batch["ego_state"],
        )
    assert output.trajectory.shape == batch["trajectory"].shape
