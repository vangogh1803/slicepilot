"""
Monolithic RL Baseline Agent & State Builder — paper Section V-B (Baseline 6).

Implements a single-agent Double-DQN architecture that handles all slice placement
decisions across all slice types using a 33-dimensional union state vector.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from src.agents.dqn import DQNAgent
from src.models.infrastructure import Infrastructure
from src.models.request import SliceRequest
from src.data.preprocessing import StateNormalizer


class MonolithicStateBuilder:
    """Builds the 33-dimensional union state vector for Monolithic RL (A17)."""

    def __init__(self, cfg: dict, infra: Infrastructure):
        self.cfg = cfg
        self.infra = infra
        self.M = infra.M

        st = cfg["simulation"]["state"]
        self.Q_max = int(st["max_queue_length"])
        self.slice_types = list(cfg["rl"]["agents"].keys())  # ["eMBB", "URLLC", "mMTC"]
        self.normalizer = StateNormalizer(cfg)

    @property
    def state_dim(self) -> int:
        # C_hat(6) + Q_all(3) + T_all(6) + L_all(15) + SliceType_OneHot(3) = 33
        return 2 * self.M + len(self.slice_types) + 2 * len(self.slice_types) + self.Q_max + len(self.slice_types)

    def build_raw(self, global_queue: List[SliceRequest], current_request: Optional[SliceRequest]) -> dict:
        """Build raw components of the monolithic 33-dim state."""
        # 1. Available infrastructure resources (6)
        c_hat = self.infra.available_vector()

        # 2. Queue counts per slice type (3)
        q_counts = [sum(1 for r in global_queue if r.slice_type.id == st_id) for st_id in self.slice_types]

        # 3. Aggregate demand (CPU, RAM) per slice type (6)
        t_demands = []
        for st_id in self.slice_types:
            st_queue = [r for r in global_queue if r.slice_type.id == st_id]
            cpu = sum(r.total_cpu() for r in st_queue)
            mem = sum(r.total_memory() for r in st_queue)
            t_demands.extend([cpu, mem])

        # 4. Latency budgets padded to Q_max (15)
        l_z = np.zeros(self.Q_max, dtype=np.float64)
        for i, req in enumerate(global_queue[:self.Q_max]):
            l_z[i] = req.slice_type.latency_budget_ms

        # 5. One-hot encoding of current request's slice type (3)
        one_hot = [0.0] * len(self.slice_types)
        if current_request is not None and current_request.slice_type.id in self.slice_types:
            idx = self.slice_types.index(current_request.slice_type.id)
            one_hot[idx] = 1.0

        return {
            "c_hat": c_hat,
            "q_counts": np.array(q_counts, dtype=np.float64),
            "t_demands": np.array(t_demands, dtype=np.float64),
            "l_z": l_z,
            "one_hot": np.array(one_hot, dtype=np.float64),
        }

    def build(self, global_queue: List[SliceRequest], current_request: Optional[SliceRequest]) -> np.ndarray:
        """Construct normalized flat 33-dimensional state vector."""
        raw = self.build_raw(global_queue, current_request)

        # Normalize components
        c_hat_norm = raw["c_hat"] / self.normalizer.cap
        q_norm = raw["q_counts"] / max(self.Q_max, 1)

        # Max demand normalization
        max_demand_per_type = self.Q_max * 5.3  # Max CPU/RAM scaling
        t_norm = raw["t_demands"] / max(max_demand_per_type, 1e-9)

        l_norm = raw["l_z"] / max(self.normalizer.max_latency, 1e-9)

        return np.concatenate([c_hat_norm, q_norm, t_norm, l_norm, raw["one_hot"]])


class MonolithicAgent(DQNAgent):
    """Monolithic Single-Agent RL baseline managing all slice placement decisions."""

    def __init__(self, cfg: dict, state_dim: int = 33, num_actions: int = 3, seed: int = 42):
        mono_cfg = cfg["rl"]["monolithic"]
        super().__init__(
            agent_id="Monolithic",
            cfg=cfg,
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_size=mono_cfg["hidden_size"],
            learning_rate=mono_cfg["learning_rate"],
            seed=seed,
        )