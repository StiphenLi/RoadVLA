"""Qwen hidden-state encoder and a compact Transformer test backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from models.revisions import REVISIONS
from utils.config import LanguageConfig


@dataclass
class LanguageEncoderOutput:
    tokens: torch.Tensor
    mask: torch.Tensor
    pooled: torch.Tensor


class TinyLanguageEncoder(nn.Module):
    def __init__(
        self,
        output_dim: int = 128,
        vocab_size: int = 8192,
        max_length: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, output_dim, padding_idx=0)
        self.position_embedding = nn.Parameter(torch.empty(1, max_length, output_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=num_heads,
            dim_feedforward=output_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(output_dim)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> LanguageEncoderOutput:
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must have equal shape [B, L]")
        if input_ids.shape[1] > self.max_length:
            raise ValueError(
                f"Sequence length {input_ids.shape[1]} exceeds tiny encoder max {self.max_length}"
            )
        tokens = self.token_embedding(input_ids)
        tokens = tokens + self.position_embedding[:, : input_ids.shape[1]].to(tokens.dtype)
        mask = attention_mask.bool()
        tokens = self.encoder(tokens, src_key_padding_mask=~mask)
        tokens = self.final_norm(tokens)
        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1).to(tokens.dtype)
        pooled = (tokens * mask.unsqueeze(-1)).sum(dim=1) / denominator
        return LanguageEncoderOutput(tokens=tokens, mask=mask, pooled=pooled)


class QwenLanguageEncoder(nn.Module):
    def __init__(self, config: LanguageConfig) -> None:
        super().__init__()
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as error:
            raise RuntimeError("transformers is required for the Qwen language encoder") from error
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            config.name,
            revision=REVISIONS.get(config.name),
            trust_remote_code=config.trust_remote_code,
            torch_dtype="auto",
        )
        self.output_dim = int(self.model.config.hidden_size)
        if self.output_dim != config.output_dim:
            raise ValueError(
                f"Configured language.output_dim={config.output_dim}, but {config.name} exposes "
                f"hidden_size={self.output_dim}"
            )
        self._configure_trainability(config)
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = False
        if config.use_lora:
            self._apply_lora(config)
        elif any(parameter.requires_grad for parameter in self.model.parameters()):
            # AMP is most stable when trainable base weights and AdamW states remain FP32.
            # Frozen Qwen weights may stay in the checkpoint's native BF16 representation.
            cast(Any, self.model).to(dtype=torch.float32)

    def _decoder_layers(self):
        candidates = [
            getattr(getattr(self.model, "model", None), "layers", None),
            getattr(getattr(getattr(self.model, "base_model", None), "model", None), "layers", None),
        ]
        return next((value for value in candidates if value is not None), None)

    def _configure_trainability(self, config: LanguageConfig) -> None:
        for parameter in self.model.parameters():
            parameter.requires_grad = config.trainable
        if config.unfreeze_last_n_layers > 0:
            layers = self._decoder_layers()
            if layers is None:
                raise RuntimeError("Could not locate Qwen decoder layers for selective unfreezing")
            for layer in layers[-config.unfreeze_last_n_layers :]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
            norm = getattr(getattr(self.model, "model", None), "norm", None)
            if norm is not None:
                for parameter in norm.parameters():
                    parameter.requires_grad = True

    def _apply_lora(self, config: LanguageConfig) -> None:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as error:
            raise RuntimeError("PEFT is required when language.use_lora=true") from error
        lora = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.model = get_peft_model(self.model, lora)

    def _forward_backbone(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # PEFT's .model refers to the causal LM wrapper, not its decoder. Unwrap it
        # explicitly to avoid computing the vocabulary logits (and a second forward).
        causal_lm = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        backbone = getattr(causal_lm, "model", None)
        if backbone is not None and callable(backbone):
            outputs = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                use_cache=False,
            )
            if hasattr(outputs, "last_hidden_state"):
                return outputs.last_hidden_state
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        if not outputs.hidden_states:
            raise RuntimeError("Qwen did not return hidden states")
        return outputs.hidden_states[-1]

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> LanguageEncoderOutput:
        mask = attention_mask.bool()
        tokens = self._forward_backbone(input_ids, attention_mask)
        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1).to(tokens.dtype)
        pooled = (tokens * mask.unsqueeze(-1)).sum(dim=1) / denominator
        return LanguageEncoderOutput(tokens=tokens, mask=mask, pooled=pooled)


def build_language_encoder(config: LanguageConfig) -> nn.Module:
    if config.backend == "tiny":
        return TinyLanguageEncoder(output_dim=config.output_dim)
    if config.backend == "qwen":
        return QwenLanguageEncoder(config)
    raise ValueError(f"Unsupported language backend: {config.backend}")
