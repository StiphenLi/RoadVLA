from __future__ import annotations

import torch

from models.losses import CompositeTrajectoryLoss
from models.registry import build_model_and_tokenizer
from utils.config import load_config


def synthetic_batch(tokenizer, batch_size=2, image_size=96):
    text = tokenizer.batch_encode(["continue straight", "turn left"], max_length=32)
    return {
        "pixel_values": torch.randn(batch_size, 3, image_size, image_size),
        "input_ids": text["input_ids"],
        "attention_mask": text["attention_mask"],
        "ego_pose": torch.tensor([[12.0, -4.0, 0.2]]).repeat(batch_size, 1),
        "ego_state": torch.zeros(batch_size, 3),
    }


def test_tiny_model_forward(project_root):
    config = load_config(project_root / "configs" / "tiny.yaml")
    model, tokenizer = build_model_and_tokenizer(config)
    output = model(**synthetic_batch(tokenizer))
    assert output.trajectory.shape == (2, 8, 2)
    assert output.log_std.shape == (2, 8, 2)
    assert output.controls.shape == (2, 8, 2)
    assert torch.all(output.deltas[..., 0] >= 0)
    assert torch.isfinite(output.trajectory).all()


def test_composite_loss_backpropagates(project_root):
    config = load_config(project_root / "configs" / "tiny.yaml")
    model, tokenizer = build_model_and_tokenizer(config)
    output = model(**synthetic_batch(tokenizer))
    target = torch.stack(
        [torch.linspace(1, 8, 8), torch.zeros(8)], dim=-1
    ).unsqueeze(0).repeat(2, 1, 1)
    yaw = torch.zeros(2, 8)
    mask = torch.ones(2, 8, dtype=torch.bool)
    loss = CompositeTrajectoryLoss(config.training.loss)(output, target, yaw, mask)
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert any(parameter.grad is not None for parameter in model.action_head.parameters())


def test_mixed_precision_encoder_tokens_are_projected_safely(project_root):
    config = load_config(project_root / "configs" / "tiny.yaml")
    model, _ = build_model_and_tokenizer(config)
    fusion = model.fusion
    output = fusion(
        vision_tokens=torch.randn(2, 5, config.model.vision.output_dim, dtype=torch.bfloat16),
        vision_mask=torch.ones(2, 5, dtype=torch.bool),
        language_tokens=torch.randn(2, 4, config.model.language.output_dim, dtype=torch.bfloat16),
        language_mask=torch.ones(2, 4, dtype=torch.bool),
        ego_pose=torch.tensor([[100.0, 20.0, 0.4], [0.0, 0.0, -0.2]]),
        ego_state=torch.zeros(2, 3),
    )
    assert output.latents.dtype == torch.float32
    assert torch.isfinite(output.pooled).all()

