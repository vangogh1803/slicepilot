"""
Common baseline interface and result structures.

All placement algorithms use this module so that their metrics are calculated
identically. This prevents algorithm-specific evaluation logic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Dict, List, Optional

import numpy as np

from src.models.infrastructure import Infrastructure
from src.models.request import RequestStatus, SliceRequest


@dataclass
class SlicePlacementRecord:
    request_id: int
    slice_type: str
    accepted: bool
    rejected: bool
    placement: Optional[Dict[str, int]]
    cost: float
    sla_satisfied: Optional[bool]
    latency_ms: Optional[float]
    consolidated: Optional[bool]
    decision_time_s: float
    rejection_reason: Optional[str] = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class BaselineResult:
    algorithm: str
    scenario_name: str
    scenario_id: int
    num_slices: int

    accepted_slices: int = 0
    rejected_slices: int = 0
    sla_violations: int = 0
    total_cost: float = 0.0
    execution_time_s: float = 0.0

    cpu_utilization: Dict[str, float] = field(default_factory=dict)
    memory_utilization: Dict[str, float] = field(default_factory=dict)
    placements: List[SlicePlacementRecord] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        if self.num_slices == 0:
            return 0.0
        return self.accepted_slices / self.num_slices

    @property
    def success_rate_pct(self) -> float:
        return 100.0 * self.acceptance_rate

    @property
    def rejection_rate_pct(self) -> float:
        if self.num_slices == 0:
            return 0.0
        return 100.0 * self.rejected_slices / self.num_slices

    @property
    def sla_violation_pct(self) -> float:
        if self.accepted_slices == 0:
            return 0.0
        return 100.0 * self.sla_violations / self.accepted_slices

    @property
    def mean_decision_time_s(self) -> float:
        if self.num_slices == 0:
            return 0.0
        return self.execution_time_s / self.num_slices

    def summary_dict(self) -> dict:
        row = {
            "algorithm": self.algorithm,
            "scenario_name": self.scenario_name,
            "scenario_id": self.scenario_id,
            "num_slices": self.num_slices,
            "accepted_slices": self.accepted_slices,
            "rejected_slices": self.rejected_slices,
            "acceptance_rate": self.acceptance_rate,
            "success_rate_pct": self.success_rate_pct,
            "rejection_rate_pct": self.rejection_rate_pct,
            "sla_violations": self.sla_violations,
            "sla_violation_pct": self.sla_violation_pct,
            "total_cost": self.total_cost,
            "execution_time_s": self.execution_time_s,
            "mean_decision_time_s": self.mean_decision_time_s,
        }

        for cloud_id, value in self.cpu_utilization.items():
            row[f"{cloud_id}_cpu_util_pct"] = value

        for cloud_id, value in self.memory_utilization.items():
            row[f"{cloud_id}_memory_util_pct"] = value

        return row


class PlacementAlgorithm(ABC):
    """Common interface implemented by every non-RL baseline."""

    name: str = "base"

    def __init__(
        self,
        infra: Infrastructure,
        sla_mode: str = "sampled",
        rng: Optional[np.random.Generator] = None,
    ):
        self.infra = infra
        self.sla_mode = sla_mode
        self.rng = rng if rng is not None else np.random.default_rng(0)

    @abstractmethod
    def place_request(self, request: SliceRequest) -> SlicePlacementRecord:
        """Place one full slice request and commit it to the infrastructure."""

    def place_scenario(
        self,
        requests: List[SliceRequest],
        scenario_name: str = "",
        scenario_id: int = 0,
        reset_infra: bool = True,
    ) -> BaselineResult:
        """Process all requests sequentially in arrival order."""
        if reset_infra:
            self.infra.reset()

        ordered = sorted(requests, key=lambda r: r.arrival_index)
        for request in ordered:
            request.reset_placement()

        result = BaselineResult(
            algorithm=self.name,
            scenario_name=scenario_name,
            scenario_id=scenario_id,
            num_slices=len(ordered),
        )

        start = perf_counter()

        for request in ordered:
            record = self.place_request(request)
            result.placements.append(record)
            result.execution_time_s += record.decision_time_s

            if record.accepted:
                result.accepted_slices += 1
                result.total_cost += record.cost
                if record.sla_satisfied is False:
                    result.sla_violations += 1
            else:
                result.rejected_slices += 1

        elapsed = perf_counter() - start

        # The accumulated per-request time is used as algorithm decision time.
        # Keep the scenario wall-clock measurement for diagnostics.
        if result.execution_time_s <= 0:
            result.execution_time_s = elapsed

        utilization = self.infra.utilization()
        result.cpu_utilization = {
            cloud_id: values["cpu_pct"]
            for cloud_id, values in utilization.items()
        }
        result.memory_utilization = {
            cloud_id: values["memory_pct"]
            for cloud_id, values in utilization.items()
        }

        return result

    def _rollback_request(self, request: SliceRequest) -> None:
        """Release all resources allocated to a partially placed request."""
        for vnf_id, cloud_idx in list(request.placement.items()):
            cpu, memory = request.demand(vnf_id)
            self.infra.release(cloud_idx, cpu, memory)

        request.reset_placement()
        request.reject()

    def _accepted_record(
        self,
        request: SliceRequest,
        decision_time_s: float,
    ) -> SlicePlacementRecord:
        sla = request.evaluate_sla(self.infra, mode=self.sla_mode)

        return SlicePlacementRecord(
            request_id=request.request_id,
            slice_type=request.slice_type.id,
            accepted=True,
            rejected=False,
            placement=dict(request.placement),
            cost=request.cost(self.infra),
            sla_satisfied=sla.satisfied,
            latency_ms=sla.latency_ms,
            consolidated=sla.consolidated,
            decision_time_s=decision_time_s,
        )

    def _rejected_record(
        self,
        request: SliceRequest,
        decision_time_s: float,
        reason: str,
    ) -> SlicePlacementRecord:
        return SlicePlacementRecord(
            request_id=request.request_id,
            slice_type=request.slice_type.id,
            accepted=False,
            rejected=True,
            placement=None,
            cost=0.0,
            sla_satisfied=None,
            latency_ms=None,
            consolidated=None,
            decision_time_s=decision_time_s,
            rejection_reason=reason,
        )


class SequentialVNFHeuristic(PlacementAlgorithm):
    """
    Base class for heuristics that choose one cloud per VNF.

    Subclasses only implement `rank_clouds()`.
    """

    @abstractmethod
    def rank_clouds(
        self,
        request: SliceRequest,
        vnf_id: str,
        feasible_clouds: List[int],
    ) -> List[int]:
        """Return feasible cloud indices in preferred order."""

    def place_request(self, request: SliceRequest) -> SlicePlacementRecord:
        request.reset_placement()
        start = perf_counter()

        for vnf_id in request.vnf_sequence:
            cpu, memory = request.demand(vnf_id)
            feasible = self.infra.feasible_clouds(cpu, memory)

            if not feasible:
                elapsed = perf_counter() - start
                self._rollback_request(request)
                return self._rejected_record(
                    request,
                    elapsed,
                    reason=f"No feasible cloud for VNF {vnf_id}",
                )

            ranked = self.rank_clouds(request, vnf_id, feasible)
            if not ranked:
                elapsed = perf_counter() - start
                self._rollback_request(request)
                return self._rejected_record(
                    request,
                    elapsed,
                    reason=f"Algorithm returned no ranked cloud for VNF {vnf_id}",
                )

            cloud_idx = ranked[0]
            self.infra.allocate(cloud_idx, cpu, memory)
            request.place(cloud_idx, vnf_id)

        elapsed = perf_counter() - start
        return self._accepted_record(request, elapsed)