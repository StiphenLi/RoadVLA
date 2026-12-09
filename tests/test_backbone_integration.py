"""Exercise actual Transformers/PEFT classes with small random weights, fully offline."""

from __future__ import annotations

import unittest
from typing import Any, cast
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel

from models.language_encoder import QwenLanguageEncoder
from models.vision_encoder import SiglipVisionEncoder
from utils.config import LanguageConfig, VisionConfig


class BackboneIntegrationTests(unittest.TestCase):
    def qwen(self, lora=False):
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64,
        ))
        config = LanguageConfig(output_dim=32, unfreeze_last_n_layers=0 if lora else 1,
                                use_lora=lora, lora_rank=2, lora_alpha=4)
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model):
            encoder = QwenLanguageEncoder(config)
        return model, encoder

    def test_qwen_selective_unfreezing_backward_with_checkpointing(self):
        torch.set_num_threads(1)
        model, encoder = self.qwen()
        encoder.train()
        output = encoder(torch.tensor([[1, 2, 3, 4]]), torch.ones(1, 4, dtype=torch.long))
        output.tokens[..., 0].sum().backward()
        gradient = model.model.layers[-1].self_attn.q_proj.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertIsNone(model.model.layers[0].self_attn.q_proj.weight.grad)

    def test_lora_uses_decoder_once_without_vocabulary_logits(self):
        model, encoder = self.qwen(lora=True)
        calls = []
        handle = model.lm_head.register_forward_hook(lambda *args: calls.append(1))
        self.addCleanup(handle.remove)
        encoder.train()
        output = encoder(torch.tensor([[1, 2, 3, 4]]), torch.ones(1, 4, dtype=torch.long))
        output.tokens[..., 0].sum().backward()
        gradients = [parameter.grad for name, parameter in encoder.named_parameters()
                     if "lora_B" in name]
        self.assertTrue(gradients)
        self.assertTrue(any(gradient is not None and gradient.abs().sum() > 0
                            for gradient in gradients))
        self.assertEqual(calls, [], "Planning must not compute language vocabulary logits")

    def test_siglip_patch_tokens_and_unfrozen_encoder_gradients(self):
        model = SiglipVisionModel(SiglipVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, image_size=32, patch_size=16,
        ))
        config = VisionConfig(output_dim=32, unfreeze_last_n_layers=1,
                              gradient_checkpointing=True)
        with patch("transformers.SiglipVisionModel.from_pretrained", return_value=model):
            encoder = SiglipVisionEncoder(config)
        encoder.train()
        output = encoder(torch.randn(1, 3, 32, 32))
        self.assertEqual(output.tokens.shape, (1, 4, 32))
        output.tokens[..., 0].sum().backward()
        tower = cast(Any, getattr(model, "vision_model", model))
        gradient = tower.encoder.layers[-1].self_attn.q_proj.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())


if __name__ == "__main__":
    unittest.main()
