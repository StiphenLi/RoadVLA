from __future__ import annotations

import torch

from models.tokenizer import HashTokenizer


def test_hash_tokenizer_is_deterministic():
    tokenizer = HashTokenizer(vocab_size=1024)
    assert tokenizer.encode("Turn left!", 16) == tokenizer.encode("Turn left!", 16)


def test_hash_tokenizer_padding_and_mask():
    tokenizer = HashTokenizer(vocab_size=1024)
    values = tokenizer.batch_encode(["Go.", "Turn safely to the right."], max_length=12)
    assert values["input_ids"].shape == values["attention_mask"].shape
    assert values["input_ids"].dtype == torch.long
    assert torch.all(values["input_ids"][values["attention_mask"] == 0] == 0)


def test_hash_tokenizer_truncates_with_eos():
    tokenizer = HashTokenizer(vocab_size=1024)
    encoded = tokenizer.encode("one two three four five six", max_length=5)
    assert len(encoded) == 5
    assert encoded[0] == tokenizer.bos_token_id
    assert encoded[-1] == tokenizer.eos_token_id

