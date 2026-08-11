"""Global, reproducible seeding for all stochastic components."""
from __future__ import annotations

import os
import random

import numpy as np

try:
    import torch
except ImportError:                      # torch is optional until Phase 7
    torch = None


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed python, numpy and (if available) torch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def make_rng(seed: int) -> np.random.Generator:
    """Local, isolated RNG (preferred over global state inside modules)."""
    return np.random.default_rng(seed)