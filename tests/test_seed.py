from __future__ import annotations

import random

import numpy as np
import torch

from training.seed import capture_rng_state, restore_rng_state


def test_rng_state_round_trip() -> None:
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    state = capture_rng_state()

    expected = (
        random.random(),
        float(np.random.random()),
        float(torch.rand(())),
    )
    restore_rng_state(state)
    actual = (
        random.random(),
        float(np.random.random()),
        float(torch.rand(())),
    )

    assert actual == expected
