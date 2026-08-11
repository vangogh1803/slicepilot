"""
Action space — paper Eq. (8).

    a_t = [a_1(t), ..., a_m(t)] in {0,1}^M   (one-hot)

`a_m(t) = 1` means "place the current VNF on cloud m". The agent emits a single
integer index in [0, M); the one-hot form is provided for completeness.

IMPORTANT: NO ACTION MASKING.
Eq. (9) exists precisely to penalize infeasible actions with delta1. Masking
infeasible clouds would make r1 unreachable and Eq. (9) dead code. The paper
therefore implies the agent must learn feasibility. `feasible_mask()` is
provided for diagnostics and for the heuristic baselines only.
"""
from __future__ import annotations

from typing import List

import numpy as np

from src.models.infrastructure import Infrastructure


class ActionSpace:
    """Discrete action space over the M cloud infrastructures."""

    def __init__(self, infra: Infrastructure):
        self.infra = infra
        self.n = infra.M
        self.cloud_ids: List[str] = infra.cloud_ids

    # ------------------------------------------------------------- validity --
    def contains(self, action: int) -> bool:
        return isinstance(action, (int, np.integer)) and 0 <= int(action) < self.n

    def validate(self, action: int) -> int:
        if not self.contains(action):
            raise ValueError(f"action {action!r} outside [0,{self.n}); "
                             f"clouds = {self.cloud_ids}")
        return int(action)

    # --------------------------------------------------------------- encode --
    def to_one_hot(self, action: int) -> np.ndarray:
        """I(a_t) — the one-hot column vector of Eq. (8)/(10)."""
        v = np.zeros(self.n, dtype=np.float64)
        v[self.validate(action)] = 1.0
        return v

    def from_one_hot(self, vec: np.ndarray) -> int:
        arr = np.asarray(vec)
        if arr.shape != (self.n,) or arr.sum() != 1:
            raise ValueError(f"not a valid one-hot of length {self.n}: {vec}")
        return int(np.argmax(arr))

    # ------------------------------------------------------------ diagnostic --
    def feasible_mask(self, cpu: float, memory: float) -> np.ndarray:
        """Boolean mask of clouds satisfying constraints (2) and (3).

        DIAGNOSTIC / BASELINE USE ONLY -- never applied to the RL policy.
        """
        return np.array([self.infra.can_host(m, cpu, memory) for m in range(self.n)],
                        dtype=bool)

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(0, self.n))

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return f"ActionSpace(n={self.n}, clouds={self.cloud_ids})"