"""Qwen and offline hash tokenizers behind one small interface."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import torch

from utils.config import LanguageConfig


class HashTokenizer:
    """Deterministic tokenizer for tiny smoke tests.

    This is intentionally not a language model tokenizer. It provides a stable finite
    vocabulary so CI can exercise the architecture without Hugging Face downloads.
    """

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3

    def __init__(self, vocab_size: int = 8192, lowercase: bool = True) -> None:
        if vocab_size < 256:
            raise ValueError("HashTokenizer vocab_size must be at least 256")
        self.vocab_size = vocab_size
        self.lowercase = lowercase

    def _split(self, text: str) -> list[str]:
        if self.lowercase:
            text = text.lower()
        return re.findall(r"[\w]+|[^\w\s]", text, flags=re.UNICODE)

    def _token_id(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return 4 + int.from_bytes(digest, byteorder="little") % (self.vocab_size - 4)

    def encode(self, text: str, max_length: int) -> list[int]:
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        body = [self._token_id(token) for token in self._split(text)]
        return [self.bos_token_id, *body[: max_length - 2], self.eos_token_id]

    def batch_encode(
        self, texts: Sequence[str], max_length: int
    ) -> dict[str, torch.Tensor]:
        encoded = [self.encode(text, max_length) for text in texts]
        width = min(max(len(tokens) for tokens in encoded), max_length)
        input_ids = torch.full((len(encoded), width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), width), dtype=torch.long)
        for row, tokens in enumerate(encoded):
            length = min(len(tokens), width)
            input_ids[row, :length] = torch.tensor(tokens[:length], dtype=torch.long)
            attention_mask[row, :length] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def save_pretrained(self, path: str | Path) -> None:
        import json

        destination = Path(path)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "hash_tokenizer.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {"type": "hash", "vocab_size": self.vocab_size, "lowercase": self.lowercase},
                handle,
                indent=2,
            )


class QwenTokenizerAdapter:
    def __init__(self, model_name: str, trust_remote_code: bool = False) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise RuntimeError("transformers is required for the Qwen tokenizer") from error
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            use_fast=True,
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise RuntimeError(f"Tokenizer {model_name} has neither pad nor EOS token")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

    @property
    def pad_token_id(self) -> int:
        return int(self.tokenizer.pad_token_id)

    def batch_encode(
        self, texts: Sequence[str], max_length: int
    ) -> dict[str, torch.Tensor]:
        prompts = [
            f"You are an autonomous driving policy. Follow this command safely: {text}"
            for text in texts
        ]
        values = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            add_special_tokens=True,
        )
        return {key: value for key, value in values.items() if isinstance(value, torch.Tensor)}

    def save_pretrained(self, path: str | Path) -> None:
        self.tokenizer.save_pretrained(path)


def build_tokenizer(config: LanguageConfig):
    if config.backend == "tiny":
        return HashTokenizer()
    if config.backend == "qwen":
        return QwenTokenizerAdapter(config.name, trust_remote_code=config.trust_remote_code)
    raise ValueError(f"Unsupported language tokenizer backend: {config.backend}")

