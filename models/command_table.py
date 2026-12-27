"""Single-frame inference with the release's finite navigation vocabulary."""

from __future__ import annotations

import torch
from torch import nn

from models.language_encoder import LanguageEncoderOutput


class CommandTable(nn.Module):
    """Store single-prompt Qwen states for a single loaded checkpoint and precision."""

    def __init__(self):
        super().__init__()
        self.indices: dict[tuple[int, ...], int] = {}

    @classmethod
    @torch.inference_mode()
    def build(cls, encoder, tokenizer, prompts, max_length, device):
        if encoder.training:
            raise ValueError("Command compilation requires an encoder in evaluation mode")
        table = cls()
        for prompt in prompts:
            # Preserve the shape used in single-frame inference. Batched encodings can
            # select a different attention kernel and change the resulting waypoints.
            encoded = tokenizer.batch_encode([prompt], max_length=max_length)
            ids, mask = encoded["input_ids"], encoded["attention_mask"]
            key = table._key(ids, mask)
            if key in table.indices:
                raise ValueError("Navigation prompts must be distinct after tokenization")
            result = encoder(input_ids=ids.to(device), attention_mask=mask.to(device))
            i = len(table.indices)
            table.indices[key] = i
            table.register_buffer(f"tokens_{i}", result.tokens.clone(), persistent=False)
            table.register_buffer(f"pooled_{i}", result.pooled.clone(), persistent=False)
        if not table.indices:
            raise ValueError("At least one navigation prompt is required")
        return table.eval()

    @staticmethod
    def _key(ids, mask):
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape != mask.shape:
            raise ValueError("Compact mode expects one observation at a time")
        return tuple(torch.cat((ids, mask), dim=1)[0].tolist())

    def forward(self, input_ids, attention_mask):
        if self.training:
            raise RuntimeError("The command table supports inference only")
        key = self._key(input_ids, attention_mask)
        if key not in self.indices:
            raise ValueError("Unrecognized prompt or padding in compact mode")
        i = self.indices[key]
        return LanguageEncoderOutput(
            self.get_buffer(f"tokens_{i}"), attention_mask.bool(), self.get_buffer(f"pooled_{i}")
        )
