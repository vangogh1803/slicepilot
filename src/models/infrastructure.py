"""
Multi-cloud NFVI model — paper Section V-A 'Infrastructure Configurations'.

Implements:
  * capacity constraints (2) and (3)
  * inter-cloud latency D^link_{m,m'} ~ N(mu, sigma^2)
  * the Eq.(6) cost term lambda_m * r^cpu_v * r^mem_v
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

EPS = 1e-9   # float tolerance for capacity comparisons


class ResourceError(RuntimeError):
    """Raised on an allocation that would violate constraint (2) or (3)."""


@dataclass
class LatencyLink:
    """D^link_{m,m'} modelled as a normal distribution (paper Section V-A)."""
    a: int
    b: int
    mean_ms: float
    std_ms: float

    def expected(self) -> float:
        return self.mean_ms

    def sample(self, rng: np.random.Generator, clip_at_zero: bool = True) -> float:
        v = float(rng.normal(self.mean_ms, self.std_ms))
        return max(0.0, v) if clip_at_zero else v


@dataclass
class Cloud:
    """One cloud infrastructure m: capacity C_m, cost lambda_m, DN latency."""
    id: str
    index: int
    type: str
    cpu_cores: float                 # C^cpu_m
    memory_gib: float                # C^mem_m
    cost_per_unit_hour: float        # lambda_m
    external_dn_latency_ms: float

    used_cpu: float = field(default=0.0, init=False)
    used_memory: float = field(default=0.0, init=False)

    # ------------------------------------------------------------- queries --
    @property
    def available_cpu(self) -> float:
        return self.cpu_cores - self.used_cpu

    @property
    def available_memory(self) -> float:
        return self.memory_gib - self.used_memory

    @property
    def cpu_utilization(self) -> float:
        return 100.0 * self.used_cpu / self.cpu_cores if self.cpu_cores else 0.0

    @property
    def memory_utilization(self) -> float:
        return 100.0 * self.used_memory / self.memory_gib if self.memory_gib else 0.0

    def can_host(self, cpu: float, memory: float) -> bool:
        """Constraints (2) and (3) for a single prospective placement."""
        return (cpu <= self.available_cpu + EPS
                and memory <= self.available_memory + EPS)

    # -------------------------------------------------------------- mutate --
    def allocate(self, cpu: float, memory: float) -> None:
        if not self.can_host(cpu, memory):
            raise ResourceError(
                f"cloud '{self.id}': cannot allocate ({cpu:.4f}c, {memory:.4f}G); "
                f"available ({self.available_cpu:.4f}c, {self.available_memory:.4f}G)")
        self.used_cpu += cpu
        self.used_memory += memory

    def release(self, cpu: float, memory: float) -> None:
        if cpu > self.used_cpu + EPS or memory > self.used_memory + EPS:
            raise ResourceError(
                f"cloud '{self.id}': releasing more than allocated "
                f"({cpu:.4f}c,{memory:.4f}G) > ({self.used_cpu:.4f}c,{self.used_memory:.4f}G)")
        self.used_cpu = max(0.0, self.used_cpu - cpu)
        self.used_memory = max(0.0, self.used_memory - memory)

    def reset(self) -> None:
        self.used_cpu = 0.0
        self.used_memory = 0.0

    def __repr__(self) -> str:
        return (f"Cloud({self.id}, {self.used_cpu:.2f}/{self.cpu_cores}c, "
                f"{self.used_memory:.2f}/{self.memory_gib}G, ${self.cost_per_unit_hour}/h)")


class Infrastructure:
    """The NFVI: M clouds + the inter-cloud latency model + the cost model."""

    def __init__(self, clouds: List[Cloud], links: List[LatencyLink],
                 intra_cloud_latency_ms: float = 0.0,
                 clip_at_zero: bool = True,
                 cost_formula: str = "product",
                 rng: Optional[np.random.Generator] = None):
        self.clouds = sorted(clouds, key=lambda c: c.index)
        if [c.index for c in self.clouds] != list(range(len(self.clouds))):
            raise ValueError("cloud indices must be 0..M-1")

        self.intra_cloud_latency_ms = intra_cloud_latency_ms
        self.clip_at_zero = clip_at_zero
        if cost_formula not in ("product", "sum"):
            raise ValueError(f"unknown cost_formula '{cost_formula}'")
        self.cost_formula = cost_formula
        self.rng = rng if rng is not None else np.random.default_rng(0)

        self._links: Dict[Tuple[int, int], LatencyLink] = {}
        for lk in links:
            self._links[(lk.a, lk.b)] = lk
            self._links[(lk.b, lk.a)] = lk
        for i in range(self.M):
            for j in range(i + 1, self.M):
                if (i, j) not in self._links:
                    raise ValueError(f"missing latency link for clouds ({i},{j})")

        self._by_id = {c.id: c for c in self.clouds}

    # -------------------------------------------------------------- basics --
    @property
    def M(self) -> int:
        return len(self.clouds)

    @property
    def cloud_ids(self) -> List[str]:
        return [c.id for c in self.clouds]

    def __getitem__(self, key) -> Cloud:
        if isinstance(key, int):
            return self.clouds[key]
        return self._by_id[key]

    def index_of(self, cloud_id: str) -> int:
        return self._by_id[cloud_id].index

    # ------------------------------------------------- constraints (2),(3) --
    def can_host(self, m: int, cpu: float, memory: float) -> bool:
        return self.clouds[m].can_host(cpu, memory)

    def feasible_clouds(self, cpu: float, memory: float) -> List[int]:
        return [c.index for c in self.clouds if c.can_host(cpu, memory)]

    def allocate(self, m: int, cpu: float, memory: float) -> None:
        self.clouds[m].allocate(cpu, memory)

    def release(self, m: int, cpu: float, memory: float) -> None:
        self.clouds[m].release(cpu, memory)

    def reset(self) -> None:
        for c in self.clouds:
            c.reset()

    # ----------------------------------------------------- state / vectors --
    def available_vector(self) -> np.ndarray:
        """C_hat(t) in R^{1 x 2M} — the first block of the Eq.(7) state.

        Layout: [cpu_0, mem_0, cpu_1, mem_1, ...] (interleaved per cloud).
        """
        out = np.empty(2 * self.M, dtype=np.float64)
        for c in self.clouds:
            out[2 * c.index] = c.available_cpu
            out[2 * c.index + 1] = c.available_memory
        return out

    def capacity_vector(self) -> np.ndarray:
        out = np.empty(2 * self.M, dtype=np.float64)
        for c in self.clouds:
            out[2 * c.index] = c.cpu_cores
            out[2 * c.index + 1] = c.memory_gib
        return out

    def utilization(self) -> Dict[str, Dict[str, float]]:
        return {c.id: {"cpu_pct": c.cpu_utilization, "memory_pct": c.memory_utilization}
                for c in self.clouds}

    def snapshot(self) -> List[Tuple[float, float]]:
        return [(c.used_cpu, c.used_memory) for c in self.clouds]

    def restore(self, snap: List[Tuple[float, float]]) -> None:
        if len(snap) != self.M:
            raise ValueError("snapshot size mismatch")
        for c, (u_cpu, u_mem) in zip(self.clouds, snap):
            c.used_cpu, c.used_memory = u_cpu, u_mem

    # ------------------------------------------------------------ latency --
    def link_latency(self, m: int, m_prime: int, mode: str = "expected") -> float:
        """D^link_{m,m'}.

        mode='expected' -> distribution mean  (used by the ILP constraint)
        mode='sampled'  -> draw from N(mu, sigma^2)  (used for SLA evaluation)
        """
        if m == m_prime:
            return self.intra_cloud_latency_ms       # A2: 'negligible' -> 0.0
        lk = self._links[(m, m_prime)]
        if mode == "expected":
            return lk.expected()
        if mode == "sampled":
            return lk.sample(self.rng, self.clip_at_zero)
        raise ValueError(f"unknown latency mode '{mode}'")

    def dn_latency(self, m: int) -> float:
        """Latency from cloud m to the external Data Network (5 / 7.5 / 10 ms)."""
        return self.clouds[m].external_dn_latency_ms

    # --------------------------------------------------------------- cost --
    def vnf_cost(self, m: int, cpu: float, memory: float) -> float:
        """One term of Eq.(6): lambda_m * r^cpu_v * r^mem_v.

        'sum' (lambda_m * (r^cpu + r^mem)) is an ABLATION variant only.
        """
        lam = self.clouds[m].cost_per_unit_hour
        if self.cost_formula == "product":
            return lam * cpu * memory
        return lam * (cpu + memory)

    def total_cost(self, placements) -> float:
        """placements: iterable of (cloud_index, cpu_cores, memory_gib)."""
        return sum(self.vnf_cost(m, c, g) for m, c, g in placements)

    # ---------------------------------------------------------- factories --
    @classmethod
    def from_config(cls, cfg: dict, rng: Optional[np.random.Generator] = None
                    ) -> "Infrastructure":
        ic = cfg["infrastructure"]
        clouds = [Cloud(id=n["id"], index=int(n["index"]), type=n["type"],
                        cpu_cores=float(n["cpu_cores"]),
                        memory_gib=float(n["memory_gib"]),
                        cost_per_unit_hour=float(n["cost_per_unit_hour"]),
                        external_dn_latency_ms=float(n["external_dn_latency_ms"]))
                  for n in ic["nodes"]]
        idx = {c.id: c.index for c in clouds}

        lat = ic["inter_cloud_latency_ms"]
        links = [LatencyLink(a=idx[p["from"]], b=idx[p["to"]],
                             mean_ms=float(p["mean"]), std_ms=float(p["std"]))
                 for p in lat["pairs"]]

        return cls(clouds=clouds, links=links,
                   intra_cloud_latency_ms=float(lat.get("intra_cloud_latency_ms", 0.0)),
                   clip_at_zero=bool(lat.get("clip_at_zero", True)),
                   cost_formula=cfg["simulation"]["cost_model"]["formula"],
                   rng=rng)

    def __repr__(self) -> str:
        return "Infrastructure(" + ", ".join(repr(c) for c in self.clouds) + ")"