"""
VNF model — paper Section V-A 'Slice Configurations' (OAI default demands).

Each VNF v has demands r_v = (r^cpu_v, r^mem_v) and belongs to either the
user-plane set V_u or the control-plane set V_c, with V = V_u u V_c.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

USER_PLANE = "user"
CONTROL_PLANE = "control"


@dataclass(frozen=True)
class VNF:
    """A single Virtual Network Function type (immutable specification)."""
    id: str
    plane: str                 # 'user' (V_u) or 'control' (V_c)
    cpu_cores: float           # r^cpu_v
    memory_gib: float          # r^mem_v

    def __post_init__(self) -> None:
        if self.plane not in (USER_PLANE, CONTROL_PLANE):
            raise ValueError(f"VNF {self.id}: plane must be 'user' or 'control'")
        if self.cpu_cores <= 0 or self.memory_gib <= 0:
            raise ValueError(f"VNF {self.id}: demands must be > 0")

    @property
    def is_user_plane(self) -> bool:
        return self.plane == USER_PLANE

    @property
    def cost_weight(self) -> float:
        """r^cpu_v * r^mem_v — the per-VNF factor of the Eq.(6) objective."""
        return self.cpu_cores * self.memory_gib

    def __repr__(self) -> str:
        return f"VNF({self.id}, {self.cpu_cores}c/{self.memory_gib}G, {self.plane})"


class VNFCatalog:
    """All VNF types plus the two orderings the paper/our assumptions need."""

    def __init__(self, vnfs: Sequence[VNF], user_plane_chain: Sequence[str],
                 placement_order: Sequence[str], terminates_at_dn: bool = True):
        self._by_id: Dict[str, VNF] = {v.id: v for v in vnfs}
        if len(self._by_id) != len(vnfs):
            raise ValueError("duplicate VNF ids in catalog")

        for vid in list(user_plane_chain) + list(placement_order):
            if vid not in self._by_id:
                raise ValueError(f"unknown VNF id '{vid}' in an ordering")

        chain_set = set(user_plane_chain)
        declared_up = {v.id for v in vnfs if v.is_user_plane}
        if chain_set != declared_up:
            raise ValueError(f"user_plane_chain {chain_set} != VNFs with "
                             f"plane='user' {declared_up}")
        if set(placement_order) != set(self._by_id):
            raise ValueError("placement_order must be a permutation of all VNFs")

        self.user_plane_chain: List[str] = list(user_plane_chain)   # A3: DU->CU->UPF
        self.placement_order: List[str] = list(placement_order)     # A4
        self.terminates_at_dn = terminates_at_dn

    # -------------------------------------------------------------- access --
    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, vnf_id: str) -> bool:
        return vnf_id in self._by_id

    def __iter__(self):
        return iter(self._by_id.values())

    def get(self, vnf_id: str) -> VNF:
        try:
            return self._by_id[vnf_id]
        except KeyError:
            raise KeyError(f"unknown VNF '{vnf_id}'; known: {sorted(self._by_id)}")

    @property
    def ids(self) -> List[str]:
        return list(self._by_id)

    @property
    def user_plane(self) -> List[VNF]:
        """V_u"""
        return [self._by_id[i] for i in self.user_plane_chain]

    @property
    def control_plane(self) -> List[VNF]:
        """V_c"""
        return [v for v in self._by_id.values() if not v.is_user_plane]

    # ------------------------------------------------------------ aggregate --
    def total_cpu(self, vnf_ids: Sequence[str] | None = None) -> float:
        ids = vnf_ids if vnf_ids is not None else self.ids
        return sum(self._by_id[i].cpu_cores for i in ids)

    def total_memory(self, vnf_ids: Sequence[str] | None = None) -> float:
        ids = vnf_ids if vnf_ids is not None else self.ids
        return sum(self._by_id[i].memory_gib for i in ids)

    def total_cost_weight(self, vnf_ids: Sequence[str] | None = None) -> float:
        ids = vnf_ids if vnf_ids is not None else self.ids
        return sum(self._by_id[i].cost_weight for i in ids)

    def order_for_placement(self, vnf_ids: Sequence[str]) -> List[str]:
        """Sort a slice's VNFs into the configured placement order."""
        wanted = set(vnf_ids)
        unknown = wanted - set(self._by_id)
        if unknown:
            raise KeyError(f"unknown VNFs {unknown}")
        return [v for v in self.placement_order if v in wanted]

    # ----------------------------------------------------------- factories --
    @classmethod
    def from_config(cls, cfg: dict) -> "VNFCatalog":
        vc = cfg["vnfs"]
        vnfs = [VNF(id=v["id"], plane=v["plane"],
                    cpu_cores=float(v["cpu_cores"]),
                    memory_gib=float(v["memory_gib"]))
                for v in vc["vnfs"]]
        return cls(vnfs=vnfs,
                   user_plane_chain=vc["user_plane_chain"]["order"],
                   placement_order=vc["placement_order"]["order"],
                   terminates_at_dn=vc["user_plane_chain"].get("terminates_at_dn", True))