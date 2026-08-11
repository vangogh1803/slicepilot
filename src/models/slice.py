"""
Network slice type model — paper Section V-A and Section III-C.

A slice is a graph G = (V, L). This module holds the *type-level* spec
(which VNFs, D_z, delta3, which of Eqs. (4)/(5) is active).
The per-arrival instance lives in request.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .vnf import VNFCatalog


@dataclass(frozen=True)
class TrafficProfile:
    """MODULE 1 (UPTCB) output. NOTE: values are synthetic (A21)."""
    avg_packet_size_bytes: float
    packet_rate_pps: float
    avg_inter_arrival_s: float


@dataclass
class SliceType:
    """Specification shared by every slice of type z."""
    id: str
    latency_budget_ms: float            # D_z
    arrival_probability: float
    vnf_ids: List[str]
    latency_constraint_active: bool     # Eq. (4)  -- A5
    consolidation_constraint_active: bool  # Eq. (5) -- A5
    delta3: float                       # SLA reward, Eq. (11)
    service_types: List[str] = field(default_factory=list)
    traffic_profile: TrafficProfile | None = None

    # populated by SliceCatalog
    _catalog: VNFCatalog | None = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------ demands --
    def total_cpu(self) -> float:
        return self._cat().total_cpu(self.vnf_ids)

    def total_memory(self) -> float:
        return self._cat().total_memory(self.vnf_ids)

    def total_cost_weight(self) -> float:
        """sum_v r^cpu_v * r^mem_v — the slice's Eq.(6) weight."""
        return self._cat().total_cost_weight(self.vnf_ids)

    def num_vnfs(self) -> int:
        return len(self.vnf_ids)

    # ------------------------------------------------------------ ordering --
    def placement_sequence(self) -> List[str]:
        """VNF ids in the order the agent will place them (A4)."""
        return self._cat().order_for_placement(self.vnf_ids)

    def user_plane_sequence(self) -> List[str]:
        """V_u of this slice in chain order DU -> CU -> UPF (A3)."""
        wanted = set(self.vnf_ids)
        return [v for v in self._cat().user_plane_chain if v in wanted]

    def _cat(self) -> VNFCatalog:
        if self._catalog is None:
            raise RuntimeError(f"SliceType {self.id} not bound to a VNFCatalog")
        return self._catalog

    def __repr__(self) -> str:
        c4 = "Eq4" if self.latency_constraint_active else "-"
        c5 = "Eq5" if self.consolidation_constraint_active else "-"
        return (f"SliceType({self.id}, D_z={self.latency_budget_ms}ms, "
                f"p={self.arrival_probability}, d3={self.delta3}, [{c4},{c5}])")


class SliceCatalog:
    """All slice types, bound to a VNFCatalog."""

    def __init__(self, slice_types: Sequence[SliceType], vnf_catalog: VNFCatalog):
        self.vnf_catalog = vnf_catalog
        self._by_id: Dict[str, SliceType] = {}
        for st in slice_types:
            object.__setattr__(st, "_catalog", vnf_catalog)
            for vid in st.vnf_ids:
                if vid not in vnf_catalog:
                    raise ValueError(f"slice {st.id} references unknown VNF '{vid}'")
            self._by_id[st.id] = st

        total_p = sum(st.arrival_probability for st in self._by_id.values())
        if abs(total_p - 1.0) > 1e-9:
            raise ValueError(f"arrival probabilities must sum to 1, got {total_p}")

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self):
        return iter(self._by_id.values())

    def __contains__(self, sid: str) -> bool:
        return sid in self._by_id

    def get(self, slice_type_id: str) -> SliceType:
        try:
            return self._by_id[slice_type_id]
        except KeyError:
            raise KeyError(f"unknown slice type '{slice_type_id}'; "
                           f"known: {sorted(self._by_id)}")

    @property
    def ids(self) -> List[str]:
        return list(self._by_id)

    def probabilities(self) -> Dict[str, float]:
        return {k: v.arrival_probability for k, v in self._by_id.items()}

    @classmethod
    def from_config(cls, cfg: dict, vnf_catalog: VNFCatalog) -> "SliceCatalog":
        delta3 = cfg["reward"]["r3_sla"]["delta3"]
        types = []
        for s in cfg["slices"]["slice_types"]:
            ac = s["active_constraints"]
            tp = s.get("traffic_profile")
            types.append(SliceType(
                id=s["id"],
                latency_budget_ms=float(s["latency_budget_ms"]),
                arrival_probability=float(s["arrival_probability"]),
                vnf_ids=list(s["vnfs"]),
                latency_constraint_active=bool(ac["user_plane_latency_eq4"]),
                consolidation_constraint_active=bool(ac["consolidation_eq5"]),
                delta3=float(delta3[s["id"]]),
                service_types=list(s.get("example_service_types", [])),
                traffic_profile=TrafficProfile(
                    avg_packet_size_bytes=float(tp["avg_packet_size_bytes"]),
                    packet_rate_pps=float(tp["packet_rate_pps"]),
                    avg_inter_arrival_s=float(tp["avg_inter_arrival_s"]),
                ) if tp else None,
            ))
        return cls(types, vnf_catalog)