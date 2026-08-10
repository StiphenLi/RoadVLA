from __future__ import annotations

import pytest

from models.checkpoint import load_checkpoint, save_checkpoint
from models.registry import build_model_and_tokenizer
from utils.config import load_config


def test_checkpoint_rejects_structurally_incompatible_config(project_root, tmp_path):
    config = load_config(project_root / "configs" / "tiny.yaml")
    model, _ = build_model_and_tokenizer(config)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model, config, epoch=0, global_step=1)

    incompatible = load_config(
        project_root / "configs" / "tiny.yaml",
        overrides=["model.fusion.position_scale_meters=500"],
    )
    other_model, _ = build_model_and_tokenizer(incompatible)
    with pytest.raises(RuntimeError, match="position_scale_meters"):
        load_checkpoint(checkpoint, other_model)


def test_checkpoint_loads_matching_model(project_root, tmp_path):
    config = load_config(project_root / "configs" / "tiny.yaml")
    model, _ = build_model_and_tokenizer(config)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model, config, epoch=2, global_step=17)
    restored, _ = build_model_and_tokenizer(config)
    payload = load_checkpoint(checkpoint, restored)
    assert payload["epoch"] == 2
    assert payload["global_step"] == 17
