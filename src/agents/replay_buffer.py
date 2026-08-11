"""
Experience replay buffer — paper Section III-C, item (3).

Stores transitions (s, a, r, s', terminated) up to capacity I = 20,000 and
samples uniform mini-batches of B = 32. The stored terminal flag is
`terminated` ONLY (A37): truncated transitions keep done=False so the target
bootstraps through them.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int,
                 rng: Optional[np.random.Generator] = None):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.rng = rng if rng is not None else np.random.default_rng(0)

        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)  # 1.0 iff terminated

        self._idx = 0
        self._size = 0

    def add(self, state, action: int, reward: float, next_state, done: bool) -> None:
        i = self._idx
        self.states[i] = np.asarray(state, dtype=np.float32)
        self.next_states[i] = np.asarray(next_state, dtype=np.float32)
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.dones[i] = 1.0 if done else 0.0
        self._idx = (self._idx + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if self._size < batch_size:
            raise ValueError(f"cannot sample {batch_size} from buffer of size {self._size}")
        idx = self.rng.integers(0, self._size, size=batch_size)
        return {
            "states": self.states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "dones": self.dones[idx],
        }

    def __len__(self) -> int:
        return self._size

    @property
    def is_full(self) -> bool:
        return self._size == self.capacity
    