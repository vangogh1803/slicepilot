"""
Slice placement environment — paper Section III-C.

One step  = one VNF placement decision.
One episode = one scenario (all slice requests processed in arrival order).

Constraint handling
-------------------
 (1) sum_m x_{v,m} = 1        structurally guaranteed (placement is a dict)
 (2) CPU capacity             checked before allocating -> r1 = delta1 on failure
 (3) RAM capacity             checked before allocating -> r1 = delta1 on failure
 (4) user-plane latency <= Dz evaluated at slice completion -> gates r3
 (5) consolidation            evaluated at slice completion -> gates r3

Constraints (4)/(5) are EVALUATED, not enforced: the paper's agent is allowed to
produce an SLA-violating placement and simply forfeits delta3. The ILP baseline
will enforce them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.models.infrastructure import Infrastructure
from src.models.request import SliceRequest, RequestStatus
from src.models.slice import SliceCatalog
from src.models.vnf import VNFCatalog
from src.environment.action import ActionSpace
from src.environment.reward import RewardCalculator, RewardBreakdown
from src.environment.state import StateBuilder


@dataclass
class EpisodeStats:
    """Accumulated over one episode; returned in info['episode'] when done."""
    steps: int = 0
    slices_total: int = 0
    slices_placed: int = 0
    slices_rejected: int = 0
    sla_violations: int = 0
    invalid_actions: int = 0
    total_cost: float = 0.0
    total_reward: float = 0.0
    r1_sum: float = 0.0
    r2_sum: float = 0.0
    r3_sum: float = 0.0
    per_slice: List[dict] = field(default_factory=list)
    utilization: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def sla_violation_pct(self) -> float:
        """A12: violations / slices placed, in percent."""
        return 100.0 * self.sla_violations / self.slices_placed if self.slices_placed else 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.slices_placed / self.slices_total if self.slices_total else 0.0

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "slices_total": self.slices_total,
            "slices_placed": self.slices_placed,
            "slices_rejected": self.slices_rejected,
            "sla_violations": self.sla_violations,
            "sla_violation_pct": self.sla_violation_pct,
            "acceptance_rate": self.acceptance_rate,
            "invalid_actions": self.invalid_actions,
            "total_cost": self.total_cost,
            "total_reward": self.total_reward,
            "r1_sum": self.r1_sum,
            "r2_sum": self.r2_sum,
            "r3_sum": self.r3_sum,
            "utilization": self.utilization,
        }


class SlicePlacementEnv:
    """The MDP of Section III-C.

    Modes
    -----
    agent_scope = None      shared mode (default, per Fig. 6): the queue holds
                            every slice type; info['agent_id'] names the agent
                            that owns the current decision.
    agent_scope = 'eMBB'    isolated mode: only that type's slices are kept.
    """

    def __init__(self, cfg: dict,
                 vnf_catalog: VNFCatalog,
                 slice_catalog: SliceCatalog,
                 infra: Infrastructure,
                 agent_scope: Optional[str] = "__from_config__"):
        self.cfg = cfg
        self.vnf_catalog = vnf_catalog
        self.slice_catalog = slice_catalog
        self.infra = infra

        env_cfg = cfg["simulation"].get("environment", {})
        if agent_scope == "__from_config__":
            agent_scope = env_cfg.get("agent_scope", None)
        if agent_scope is not None and agent_scope not in slice_catalog.ids:
            raise ValueError(f"agent_scope '{agent_scope}' is not a slice type "
                             f"({slice_catalog.ids})")
        self.agent_scope = agent_scope

        self.max_steps = int(env_cfg.get("max_steps_per_episode", 2000))

        inv = cfg["reward"]["invalid_action_handling"]
        self.invalid_mode: str = inv["mode"]
        self.max_retries: int = int(inv["max_retries"])
        self.release_on_reject: bool = bool(inv.get("release_on_reject", True))

        self.state_builder = StateBuilder(cfg, infra)
        self.action_space = ActionSpace(infra)
        self.reward_calc = RewardCalculator(cfg, infra)

        # runtime
        self._requests: List[SliceRequest] = []
        self._cursor: int = 0
        self._retries: int = 0
        self._steps: int = 0
        self._done: bool = True
        self.stats = EpisodeStats()

    # ------------------------------------------------------------ spaces ---
    @property
    def state_dim(self) -> int:
        return self.state_builder.state_dim

    @property
    def num_actions(self) -> int:
        return self.action_space.n

    # ------------------------------------------------------------- reset ---
    def reset(self, scenario: List[SliceRequest],
              reset_infra: bool = True) -> Tuple[np.ndarray, dict]:
        """Start a new episode from a list of SliceRequest objects."""
        if reset_infra:
            self.infra.reset()

        kept = [r for r in scenario
                if self.agent_scope is None or r.slice_type.id == self.agent_scope]
        for r in kept:
            r.reset_placement()

        self._requests = kept
        self._cursor = 0
        self._retries = 0
        self._steps = 0
        self._done = len(kept) == 0

        self.stats = EpisodeStats(slices_total=len(kept))
        if self._done:
            self.stats.utilization = self.infra.utilization()
            return self.state_builder.zero_state(), self._info(terminal=True)

        return self._observe(), self._info()

    # -------------------------------------------------------------- step ---
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Place the current VNF on cloud `action`.

        Returns (next_state, reward, terminated, truncated, info).
        """
        if self._done:
            raise RuntimeError("step() called on a finished episode; call reset()")

        action = self.action_space.validate(action)
        req = self.current_request
        vnf_id = req.current_vnf()
        cpu, mem = req.demand(vnf_id)

        # ---- constraints (2) and (3) -------------------------------------
        valid = self.infra.can_host(action, cpu, mem)
        slice_completed = False
        cost_delta = 0.0
        rejected = False

        if valid:
            self.infra.allocate(action, cpu, mem)
            req.place(action)
            cost_delta = self.infra.vnf_cost(action, cpu, mem)
            self._retries = 0
            slice_completed = req.is_complete
        else:
            self._retries += 1
            self.stats.invalid_actions += 1

        # ---- rewards, Eqs. (9)-(12) --------------------------------------
        breakdown, sla = self.reward_calc.total_reward(
            action=action, action_valid=valid,
            request=req, slice_completed=slice_completed)
        reward = breakdown.total

        # ---- bookkeeping --------------------------------------------------
        self._steps += 1
        self.stats.steps = self._steps
        self.stats.total_cost += cost_delta
        self.stats.total_reward += reward
        self.stats.r1_sum += breakdown.r1
        self.stats.r2_sum += breakdown.r2
        self.stats.r3_sum += breakdown.r3

        if slice_completed:
            self.stats.slices_placed += 1
            violated = (sla is not None) and (not sla.satisfied)
            if violated:
                self.stats.sla_violations += 1
            self.stats.per_slice.append({
                "request_id": req.request_id,
                "slice_type": req.slice_type.id,
                "placement": dict(req.placement),
                "cost": req.cost(self.infra),
                "sla_satisfied": bool(sla.satisfied) if sla else None,
                "latency_ms": sla.latency_ms if sla else None,
                "consolidated": sla.consolidated if sla else None,
            })
            self._advance()
        elif not valid and self._retries >= self.max_retries:
            rejected = self._reject_current()
            self._advance()

        # ---- termination ---------------------------------------------------
        terminated = self._cursor >= len(self._requests)
        truncated = (not terminated) and (self._steps >= self.max_steps)
        self._done = terminated or truncated
        if self._done:
            self.stats.utilization = self.infra.utilization()

        next_state = (self.state_builder.zero_state() if self._done
                      else self._observe())

        info = self._info(terminal=self._done)
        info.update({
            "vnf_id": vnf_id,
            "action_valid": valid,
            "cost_delta": cost_delta,
            "slice_completed": slice_completed,
            "slice_rejected": rejected,
            "sla": sla.__dict__ if sla is not None else None,
            "reward_breakdown": breakdown.as_dict(),
            "retries": self._retries,
        })
        return next_state, reward, terminated, truncated, info

    # -------------------------------------------------------- transitions ---
    def _advance(self) -> None:
        self._cursor += 1
        self._retries = 0

    def _reject_current(self) -> bool:
        """A33: drop the slice and release whatever it already holds."""
        req = self.current_request
        if self.release_on_reject:
            for vid, m in req.placement.items():
                cpu, mem = req.demand(vid)
                self.infra.release(m, cpu, mem)
                self.stats.total_cost -= self.infra.vnf_cost(m, cpu, mem)
        req.reject()
        self.stats.slices_rejected += 1
        self.stats.per_slice.append({
            "request_id": req.request_id,
            "slice_type": req.slice_type.id,
            "placement": None,
            "cost": 0.0,
            "sla_satisfied": None,
            "latency_ms": None,
            "consolidated": None,
            "rejected": True,
        })
        return True

    # ------------------------------------------------------------ observe ---
    def _agent_queue(self, slice_type_id: str) -> List[SliceRequest]:
        """Pending slices of one type (A31: includes the in-progress slice)."""
        inc = self.state_builder.queue_includes_in_progress
        out = []
        for r in self._requests[self._cursor:]:
            if r.slice_type.id != slice_type_id:
                continue
            if r.status == RequestStatus.REJECTED:
                continue
            if (not inc) and r is self.current_request and r.num_placed > 0:
                continue
            out.append(r)
        return out

    def _observe(self) -> np.ndarray:
        z = self.current_request.slice_type.id
        return self.state_builder.build(self._agent_queue(z), z)

    def observe_for(self, slice_type_id: str) -> np.ndarray:
        """State as seen by an arbitrary agent (used in shared MARL mode)."""
        return self.state_builder.build(self._agent_queue(slice_type_id),
                                        slice_type_id)
    def pending_requests(self) -> List[SliceRequest]:
        """Pending requests from the cursor onward (includes the in-progress
        slice, excludes rejected ones). Used by the monolithic union state."""
        return [r for r in self._requests[self._cursor:]
                if r.status != RequestStatus.REJECTED]
    # --------------------------------------------------------------- info ---
    def _info(self, terminal: bool = False) -> dict:
        req = self.current_request
        info: Dict[str, Any] = {
            "step": self._steps,
            "agent_id": req.slice_type.id if req else None,
            "request_id": req.request_id if req else None,
            "current_vnf": req.current_vnf() if req else None,
            "requests_remaining": max(0, len(self._requests) - self._cursor),
            "feasible_mask": (
                self.action_space.feasible_mask(*req.demand(req.current_vnf()))
                if req and req.current_vnf() else None),
        }
        if terminal:
            info["episode"] = self.stats.as_dict()
            info["per_slice"] = self.stats.per_slice
        return info

    # --------------------------------------------------------- properties ---
    @property
    def current_request(self) -> Optional[SliceRequest]:
        if self._cursor < len(self._requests):
            return self._requests[self._cursor]
        return None

    @property
    def current_agent(self) -> Optional[str]:
        req = self.current_request
        return req.slice_type.id if req else None

    @property
    def done(self) -> bool:
        return self._done

    def describe(self) -> dict:
        return {
            "state_dim": self.state_dim,
            "num_actions": self.num_actions,
            "agent_scope": self.agent_scope or "shared (all types)",
            "state_layout": self.state_builder.describe(),
            "reward": self.reward_calc.describe(),
            "invalid_action_mode": self.invalid_mode,
            "max_retries": self.max_retries,
        }

    def __repr__(self) -> str:
        return (f"SlicePlacementEnv(scope={self.agent_scope or 'shared'}, "
                f"S={self.state_dim}, A={self.num_actions}, "
                f"step={self._steps}, done={self._done})")