"""
State construction — paper Eq. (7).

    s_t = [ C_hat(t), Q_z(t), T_z(t), L_z(t) ]

  C_hat(t) in R^{1x2M}   available CPU and RAM in each cloud m
  Q_z(t)   in R          number of queued slices of type z
  T_z(t)   in R^{1x2}    aggregate (cpu, mem) demand of queued type-z slices
  L_z(t)   in R^{1xQ_z}  SLA parameters of queued type-z slices (padded to Q_max)

NOTE FOR FUTURE WORK: `StateBuilder.build_raw()` returns a structured dict, so a
graph observation can later be produced from the same source without touching
the environment. The graph/GNN path is NOT implemented in this baseline.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.models.infrastructure import Infrastructure
from src.models.request import SliceRequest
from src.data.preprocessing import StateNormalizer


class StateBuilder:
    """Builds the Eq.(7) state for one agent (slice type z)."""

    def __init__(self, cfg: dict, infra: Infrastructure):
        self.cfg = cfg
        self.infra = infra
        self.M = infra.M

        st = cfg["simulation"]["state"]
        self.Q_max = int(st["max_queue_length"])
        self.queue_includes_in_progress = bool(st.get("queue_includes_in_progress", True))
        self.t_z_mode = st.get("t_z_mode", "full")           # A32
        self.normalizer = StateNormalizer(cfg)

    # ------------------------------------------------------------------ dim --
    @property
    def state_dim(self) -> int:
        return 2 * self.M + 1 + 2 + self.Q_max

    # ------------------------------------------------------------- L_z term --
    def _remaining_budget_ms(self, req: SliceRequest, mode: str = "expected") -> float:
        """A35: D_z minus the user-plane latency already committed."""
        D_z = req.slice_type.latency_budget_ms
        chain = req.slice_type.user_plane_sequence()
        placed = [v for v in chain if v in req.placement]
        if len(placed) < 2:
            consumed = 0.0
        else:
            consumed = 0.0
            for a, b in zip(placed[:-1], placed[1:]):
                consumed += self.infra.link_latency(
                    req.placement[a], req.placement[b], mode)
        # DN hop is only committed once the last user-plane VNF (UPF) is placed
        if chain and chain[-1] in req.placement and req.slice_type._cat().terminates_at_dn:
            consumed += self.infra.dn_latency(req.placement[chain[-1]])
        return max(0.0, D_z - consumed)

    # ------------------------------------------------------------ raw state --
    def build_raw(self, queue: List[SliceRequest],
                  slice_type_id: str) -> Dict[str, np.ndarray]:
        """Return the four Eq.(7) blocks, unnormalized, in physical units.

        `queue` must already be filtered to the agent's own slice type z.
        """
        # ---- C_hat(t) : available resources, interleaved [cpu0,mem0,cpu1,...]
        c_hat = self.infra.available_vector()

        # ---- Q_z(t)
        q_z = float(len(queue))

        # ---- T_z(t) : aggregate demand of the queued slices
        if self.t_z_mode == "remaining":
            cpu = sum(sum(r.demand(v)[0] for v in r.vnf_sequence if v not in r.placement)
                      for r in queue)
            mem = sum(sum(r.demand(v)[1] for v in r.vnf_sequence if v not in r.placement)
                      for r in queue)
        else:                                            # 'full' (literal Eq. 7)
            cpu = sum(r.total_cpu() for r in queue)
            mem = sum(r.total_memory() for r in queue)
        t_z = np.array([cpu, mem], dtype=np.float64)

        # ---- L_z(t) : remaining latency budgets, zero-padded to Q_max
        l_z = np.zeros(self.Q_max, dtype=np.float64)
        for i, r in enumerate(queue[: self.Q_max]):
            l_z[i] = self._remaining_budget_ms(r)

        return {"c_hat": c_hat, "q_z": q_z, "t_z": t_z, "l_z": l_z,
                "slice_type": slice_type_id}

    # ------------------------------------------------------ flat observation --
    def build(self, queue: List[SliceRequest], slice_type_id: str) -> np.ndarray:
        """Flat (optionally normalized) observation vector of length state_dim."""
        raw = self.build_raw(queue, slice_type_id)
        return self.normalizer.normalize(raw)

    def zero_state(self) -> np.ndarray:
        return np.zeros(self.state_dim, dtype=np.float64)

    def describe(self) -> dict:
        M = self.M
        return {
            "state_dim": self.state_dim,
            "layout": {
                "C_hat": f"[0:{2*M}]",
                "Q_z":   f"[{2*M}]",
                "T_z":   f"[{2*M+1}:{2*M+3}]",
                "L_z":   f"[{2*M+3}:{self.state_dim}]",
            },
            "Q_max": self.Q_max,
            "t_z_mode": self.t_z_mode,
            "normalized": self.normalizer.enabled,
        }