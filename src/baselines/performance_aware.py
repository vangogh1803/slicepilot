"""
Performance-Aware placement baseline.

Paper description:
    Places slices on infrastructures closer to users, shifting to higher-tier
    clouds as local resources deplete.

Implementation:
    edge -> distributed -> central

The cloud index order in the paper/config is exactly:
    0=edge, 1=distributed, 2=central
"""
from __future__ import annotations

from typing import List

from src.models.request import SliceRequest
from .base import SequentialVNFHeuristic


class PerformanceAwarePlacement(SequentialVNFHeuristic):
    name = "Performance-Aware"

    def rank_clouds(
        self,
        request: SliceRequest,
        vnf_id: str,
        feasible_clouds: List[int],
    ) -> List[int]:
        return sorted(feasible_clouds)