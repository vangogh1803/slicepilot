"""
Slice request model — one arriving slice instance.

Holds the running placement x_{v,m} and the primitives that evaluate:
  * constraint (1) -- structurally guaranteed by the dict representation
  * constraint (4) -- user-plane end-to-end latency <= D_z
  * constraint (5) -- consolidation of all VNFs in one cloud
  * Eq. (6) cost of the realized placement
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .infrastructure import Infrastructure
from .slice import SliceType
from .vnf import VNF


class RequestStatus(str, Enum):
    PENDING = "pending"        # queued, nothing placed yet
    IN_PROGRESS = "in_progress"
    PLACED = "placed"          # all VNFs placed (SLA may still be violated)
    REJECTED = "rejected"      # could not be placed


@dataclass
class SLAResult:
    """Outcome of evaluating the active constraints (4) and (5)."""
    satisfied: bool
    latency_ms: Optional[float]      # None if Eq.(4) is not active
    latency_ok: Optional[bool]
    consolidated: Optional[bool]     # None if Eq.(5) is not active
    detail: str = ""

    def __repr__(self) -> str:
        return (f"SLAResult(ok={self.satisfied}, lat={self.latency_ms}, "
                f"lat_ok={self.latency_ok}, consol={self.consolidated})")


@dataclass
class SliceRequest:
    """A single slice request q of type z."""
    request_id: int
    slice_type: SliceType
    scenario_id: int = 0
    arrival_index: int = 0
    arrival_time_s: float = 0.0
    service_type: str = ""
    num_active_users: int = 0

    # per-request demand override (future: Module-2 lookup table). If None,
    # the uniform OAI defaults from the VNFCatalog are used, as the paper does.
    demand_override: Optional[Dict[str, Dict[str, float]]] = None

    placement: Dict[str, int] = field(default_factory=dict, init=False)
    status: RequestStatus = field(default=RequestStatus.PENDING, init=False)
    _seq: List[str] = field(default_factory=list, init=False, repr=False)
    _cursor: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._seq = self.slice_type.placement_sequence()

    # ---------------------------------------------------------- demands --
    def demand(self, vnf_id: str) -> tuple[float, float]:
        """(cpu_cores, memory_gib) for one VNF of THIS request."""
        if self.demand_override and vnf_id in self.demand_override:
            d = self.demand_override[vnf_id]
            return float(d["cpu_cores"]), float(d["memory_gib"])
        v: VNF = self.slice_type._cat().get(vnf_id)
        return v.cpu_cores, v.memory_gib

    def total_cpu(self) -> float:
        return sum(self.demand(v)[0] for v in self._seq)

    def total_memory(self) -> float:
        return sum(self.demand(v)[1] for v in self._seq)

    # ------------------------------------------------- placement protocol --
    @property
    def vnf_sequence(self) -> List[str]:
        return list(self._seq)

    @property
    def num_vnfs(self) -> int:
        return len(self._seq)

    @property
    def num_placed(self) -> int:
        return len(self.placement)

    @property
    def is_complete(self) -> bool:
        """Constraint (1): every VNF placed exactly once."""
        return len(self.placement) == len(self._seq)

    def current_vnf(self) -> Optional[str]:
        """The VNF the agent must place next (None when finished)."""
        return self._seq[self._cursor] if self._cursor < len(self._seq) else None

    def place(self, cloud_index: int, vnf_id: Optional[str] = None) -> str:
        """Record x_{v,m} = 1 for the current (or a named) VNF. No resource
        accounting here -- the caller owns the Infrastructure."""
        vid = vnf_id if vnf_id is not None else self.current_vnf()
        if vid is None:
            raise RuntimeError(f"request {self.request_id}: all VNFs already placed")
        if vid in self.placement:
            raise RuntimeError(f"request {self.request_id}: VNF '{vid}' already placed")
        self.placement[vid] = int(cloud_index)
        if vnf_id is None or vid == self._seq[self._cursor]:
            self._cursor += 1
        self.status = RequestStatus.PLACED if self.is_complete else RequestStatus.IN_PROGRESS
        return vid

    def reset_placement(self) -> None:
        self.placement.clear()
        self._cursor = 0
        self.status = RequestStatus.PENDING

    def reject(self) -> None:
        self.status = RequestStatus.REJECTED

    # ------------------------------------------------------- constraint 4 --
    def user_plane_latency(self, infra: Infrastructure, mode: str = "sampled") -> float:
        """End-to-end user-plane latency (A3).

            sum over consecutive pairs of V_u of D^link_{m(v), m(v+1)}
          + DN latency of the cloud hosting the LAST user-plane VNF (UPF)

        The DN term is included because the paper defines D_z as the delay
        experienced "before reaching the application servers".
        """
        chain = self.slice_type.user_plane_sequence()
        missing = [v for v in chain if v not in self.placement]
        if missing:
            raise RuntimeError(f"request {self.request_id}: user-plane VNFs "
                               f"{missing} not placed yet")
        total = 0.0
        for a, b in zip(chain[:-1], chain[1:]):
            total += infra.link_latency(self.placement[a], self.placement[b], mode)
        if self.slice_type._cat().terminates_at_dn and chain:
            total += infra.dn_latency(self.placement[chain[-1]])
        return total

    # ------------------------------------------------------- constraint 5 --
    def is_consolidated(self) -> bool:
        """Eq. (5): x_{v,m} == x_{v',m} for all v, v' in the slice."""
        if not self.placement:
            return True
        return len(set(self.placement.values())) == 1

    # ------------------------------------------------------- SLA verdict ---
    def evaluate_sla(self, infra: Infrastructure, mode: str = "sampled") -> SLAResult:
        """Evaluate only the constraints active for this slice type (A5)."""
        if not self.is_complete:
            return SLAResult(False, None, None, None, "incomplete placement")

        st = self.slice_type
        lat_ms = lat_ok = consol = None
        reasons: List[str] = []

        if st.latency_constraint_active:
            lat_ms = self.user_plane_latency(infra, mode)
            lat_ok = lat_ms <= st.latency_budget_ms
            if not lat_ok:
                reasons.append(f"latency {lat_ms:.3f}ms > D_z {st.latency_budget_ms}ms")

        if st.consolidation_constraint_active:
            consol = self.is_consolidated()
            if not consol:
                reasons.append(f"not consolidated: {sorted(set(self.placement.values()))}")

        satisfied = (lat_ok is not False) and (consol is not False)
        return SLAResult(satisfied, lat_ms, lat_ok, consol,
                         "; ".join(reasons) if reasons else "ok")

    # -------------------------------------------------------------- cost ---
    def cost(self, infra: Infrastructure) -> float:
        """Eq. (6) restricted to this slice's placed VNFs."""
        return sum(infra.vnf_cost(m, *self.demand(v)) for v, m in self.placement.items())

    def placement_vector(self, num_clouds: int) -> List[List[int]]:
        """x_{v,m} as a dense binary matrix (rows follow vnf_sequence)."""
        mat = [[0] * num_clouds for _ in self._seq]
        for i, v in enumerate(self._seq):
            if v in self.placement:
                mat[i][self.placement[v]] = 1
        return mat

    def __repr__(self) -> str:
        return (f"SliceRequest(#{self.request_id}, {self.slice_type.id}, "
                f"{self.num_placed}/{self.num_vnfs} placed, {self.status.value})")