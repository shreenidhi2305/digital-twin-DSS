"""Seed Python, NumPy, and PyTorch the way the published SAE run did."""

from __future__ import annotations

import os
import random

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch


def set_seed(seed: int) -> None:
    """Seed the libraries used by stochastic models. Deterministic sims ignore this."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def seed_list(n_seeds: int, start: int = 42) -> list[int]:
    """Published seed first, then the next integers. `n_seeds=5` -> 42..46."""
    if n_seeds < 1:
        raise ValueError("n_seeds must be at least 1")
    return [start + i for i in range(n_seeds)]
