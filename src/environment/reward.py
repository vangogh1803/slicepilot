"""
Reward function — paper Eqs. (9)-(12).

  (9)  r1(s,a) = delta1  if a violates the resource constraints, else 0
                 delta1 < 0                                   [delta1 = -100]

 (10)  r2(s,a) = delta2 . I(a)                        [delta2 = [1, 2, 4]]
                 rewards the cheaper cloud tiers

 (11)  r3(s,a) = delta3  at the END of a slice if its SLAs are met, else 0
                 delta3 > 0                    [15 eMBB / 20 URLLC / 10 mMTC]

 (12)  R_t = r1 + r2 + r3

Component semantics
-------------------
r1  negative only. Fires when the chosen cloud m cannot host the VNF
    (Eq. (2) CPU or Eq. (3) RAM would be exceeded). Zero otherwise.

r2  positive always. Awarded on EVERY VNF placement decision. Larger for the
    cheaper tiers, so the agent is pushed towards the central cloud unless a
    constraint forces it elsewhere.

r3  non-negative. Awarded once per slice, on the step that places its final
    VNF, iff every constraint ACTIVE for that slice type holds:
      Eq. (4) user-plane latency <= D_z   (eMBB, URLLC)
      Eq. (5) consolidation               (mMTC)
    A violated SLA yields 0 -- the paper does NOT define a negative SLA penalty.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np

from src.models.infrastructure import Infrastructure
from src.models.request import SliceRequest, SLAResult


@dataclass
class RewardBreakdown:
    """Per-step reward decomposition (logged for diagnostics and plots)."""
    r1: float = 0.0
    r2: float = 0.0
    r3: float = 0.0

    @property
    def total(self) -> float:
        """Eq. (12)."""
        return self.r1 + self.r2 + self.r3

    def as_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d["total"] = self.total
        return d

    def __repr__(self) -> str:
        return (f"R(r1={self.r1:+.1f}, r2={self.r2:+.1f}, "
                f"r3={self.r3:+.1f}) = {self.total:+.1f}")


class RewardCalculator:
    """Implements Eqs. (9)-(12) with each component in its own method."""

    def __init__(self, cfg: dict, infra: Infrastructure):
        rw = cfg["reward"]
        self.infra = infra

        # ---- Eq. (9)
        self.delta1: float = float(rw["r1_constraint_violation"]["delta1"])
        if self.delta1 >= 0:
            raise ValueError("delta1 must be negative (paper: delta1 < 0)")

        # ---- Eq. (10): index by cloud position, following infra ordering
        d2 = rw["r2_cost_efficiency"]["delta2"]
        self.delta2: np.ndarray = np.array(
            [float(d2[c.id]) for c in infra.clouds], dtype=np.float64)
        self.award_r2_on_violation: bool = bool(
            rw["r2_cost_efficiency"].get("award_on_violation", True))   # A30

        # ---- Eq. (11)
        self.delta3: Dict[str, float] = {
            k: float(v) for k, v in rw["r3_sla"]["delta3"].items()}
        if any(v <= 0 for v in self.delta3.values()):
            raise ValueError("all delta3 must be positive (paper: delta3 > 0)")

        self.sla_mode: str = cfg["simulation"].get(
            "environment", {}).get("sla_latency_mode", "sampled")

    # ------------------------------------------------------------- Eq. (9) --
    def calculate_constraint_reward(self, action_valid: bool) -> float:
        """r1: delta1 when the action would break Eq. (2) or Eq. (3), else 0.

        NEGATIVE when the chosen cloud lacks free CPU or RAM for the VNF.
        ZERO otherwise. Never positive.
        """
        return 0.0 if action_valid else self.delta1

    # ------------------------------------------------------------ Eq. (10) --
    def calculate_cost_reward(self, action: int, action_valid: bool = True) -> float:
        """r2 = delta2 . I(a_t).

        POSITIVE always (delta2 > 0 for every tier), largest for the cheapest
        cloud. Awarded even on an invalid action unless the ablation flag
        `award_on_violation` is turned off (A30).
        """
        if not action_valid and not self.award_r2_on_violation:
            return 0.0
        return float(self.delta2[int(action)])

    # ------------------------------------------------------------ Eq. (11) --
    def calculate_sla_reward(self, request: SliceRequest,
                             slice_completed: bool
                             ) -> tuple[float, Optional[SLAResult]]:
        """r3: delta3_z at the terminal VNF of a slice iff its ACTIVE SLAs hold.

        POSITIVE (delta3) when constraint (4) and/or (5) -- whichever are active
        for this slice type -- are satisfied.
        ZERO when the slice is incomplete, or when an active SLA is violated.
        The paper defines NO negative SLA penalty.
        """
        if not slice_completed:
            return 0.0, None
        sla = request.evaluate_sla(self.infra, mode=self.sla_mode)
        if sla.satisfied:
            return self.delta3[request.slice_type.id], sla
        return 0.0, sla

    # ------------------------------------------------------------ Eq. (12) --
    def total_reward(self, action: int, action_valid: bool,
                     request: SliceRequest, slice_completed: bool
                     ) -> tuple[RewardBreakdown, Optional[SLAResult]]:
        r1 = self.calculate_constraint_reward(action_valid)
        r2 = self.calculate_cost_reward(action, action_valid)
        r3, sla = self.calculate_sla_reward(request, slice_completed)
        return RewardBreakdown(r1=r1, r2=r2, r3=r3), sla

    def describe(self) -> dict:
        return {
            "delta1": self.delta1,
            "delta2": {c.id: float(self.delta2[c.index]) for c in self.infra.clouds},
            "delta3": self.delta3,
            "r2_awarded_on_violation": self.award_r2_on_violation,
            "sla_latency_mode": self.sla_mode,
        }