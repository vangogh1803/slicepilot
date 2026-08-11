
"""
State normalization for the Eq.(7) state vector.

Min-max scales each block of the state to [0, 1] using known constants
derived from the configs. No data-dependent normalization.

State layout (Eq. 7):
  s_t = [C_hat(t), Q_z(t), T_z(t), L_z(t)]

  C_hat(t) in R^{2M}   -> available CPU/RAM per cloud (interleaved)
  Q_z(t)   in R^1       -> number of queued slices of type z
  T_z(t)   in R^2       -> total (cpu, mem) demand of queued slices
  L_z(t)   in R^{Q_max} -> SLA parameters (latency budget) per queued slice
"""
from __future__ import annotations

from typing import Dict

import numpy as np


class StateNormalizer:
    """Min-max normalizer using known upper bounds from configs."""

    def __init__(self, cfg: dict):
        infra = cfg["infrastructure"]
        vnfs_c = cfg["vnfs"]
        sim = cfg["simulation"]
        slices_c = cfg["slices"]

        self.M = infra["num_clouds"]
        self.Q_max = sim["state"]["max_queue_length"]
        self.enabled = sim["state"].get("normalize", True)

        # max available resources per cloud (= full capacity)
        self.max_cpu = np.array([n["cpu_cores"] for n in infra["nodes"]], dtype=np.float64)
        self.max_mem = np.array([n["memory_gib"] for n in infra["nodes"]], dtype=np.float64)

        # capacity vector for C_hat normalization (interleaved cpu, mem)
        self.cap = np.empty(2 * self.M, dtype=np.float64)
        for i in range(self.M):
            self.cap[2 * i] = self.max_cpu[i]
            self.cap[2 * i + 1] = self.max_mem[i]
        # avoid division by zero
        self.cap = np.maximum(self.cap, 1e-9)

        # max total demand = Q_max slices * per-slice demand
        slice_cpu = sum(v["cpu_cores"] for v in vnfs_c["vnfs"])
        slice_mem = sum(v["memory_gib"] for v in vnfs_c["vnfs"])
        self.max_total_cpu = self.Q_max * slice_cpu
        self.max_total_mem = self.Q_max * slice_mem

        # max latency budget (for L_z normalization)
        self.max_latency = max(s["latency_budget_ms"]
                               for s in slices_c["slice_types"])

    def normalize(self, state_dict: dict) -> np.ndarray:
        """Normalize a state dictionary into a flat numpy array in [0, 1].

        state_dict keys:
          c_hat: np.ndarray of shape (2M,)
          q_z: float (number of queued slices)
          t_z: np.ndarray of shape (2,) -> (total_cpu, total_mem)
          l_z: np.ndarray of shape (Q_max,) -> latency budgets, zero-padded
        """
        c_hat = np.array(state_dict["c_hat"], dtype=np.float64)
        q_z = float(state_dict["q_z"])
        t_z = np.array(state_dict["t_z"], dtype=np.float64)
        l_z = np.array(state_dict["l_z"], dtype=np.float64)

        if self.enabled:
            c_hat = c_hat / self.cap
            q_z_norm = q_z / max(self.Q_max, 1)
            t_z_norm = np.array([
                t_z[0] / max(self.max_total_cpu, 1e-9),
                t_z[1] / max(self.max_total_mem, 1e-9),
            ])
            l_z_norm = l_z / max(self.max_latency, 1e-9)
        else:
            q_z_norm = q_z
            t_z_norm = t_z
            l_z_norm = l_z

        return np.concatenate([c_hat, [q_z_norm], t_z_norm, l_z_norm])

    @property
    def state_dim(self) -> int:
        """Total dimension of the normalized state vector."""
        return 2 * self.M + 1 + 2 + self.Q_max  # C_hat + Q_z + T_z + L_z

    def describe(self) -> Dict[str, any]:
        return {
            "state_dim": self.state_dim,
            "blocks": {
                "c_hat": f"[0:{2*self.M}] available CPU/RAM per cloud",
                "q_z": f"[{2*self.M}] queued slice count",
                "t_z": f"[{2*self.M+1}:{2*self.M+3}] aggregate demand (cpu, mem)",
                "l_z": f"[{2*self.M+3}:{self.state_dim}] latency budgets, zero-padded to {self.Q_max}",
            },
            "normalization": "min-max by known constants" if self.enabled else "disabled",
            "max_queue": self.Q_max,
            "max_latency_ms": self.max_latency,
        }