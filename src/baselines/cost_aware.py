"""
Cost-Aware placement baseline.

Paper description:
    Places slices in the lowest-cost cloud tiers until resources are exhausted.

Cloud costs:
    edge        = 0.010 $/h
    distributed = 0.005 $/h
    central     = 0.001 $/h

Therefore the priority is:
    central -> distributed -> edge
"""
from __future__ import annotations

from typing import List

from src.models.request import SliceRequest
from .base import SequentialVNFHeuristic


class CostAwarePlacement(SequentialVNFHeuristic):
    name = "Cost-Aware"

    def rank_clouds(
        self,
        request: SliceRequest,
        vnf_id: str,
        feasible_clouds: List[int],
    ) -> List[int]:
        return sorted(
            feasible_clouds,
            key=lambda m: (
                self.infra[m].cost_per_unit_hour,
                -self.infra[m].available_cpu,
                -self.infra[m].available_memory,
                m,
            ),
        )