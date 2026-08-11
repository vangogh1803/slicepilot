"""
Random placement baseline.

Paper description:
    Assigns slice placements arbitrarily, without optimization criteria.

Implementation assumption:
    Randomly chooses among currently feasible clouds. Resource constraints
    remain hard feasibility constraints.
"""
from __future__ import annotations

from typing import List

from src.models.request import SliceRequest
from .base import SequentialVNFHeuristic


class RandomPlacement(SequentialVNFHeuristic):
    name = "Random"

    def rank_clouds(
        self,
        request: SliceRequest,
        vnf_id: str,
        feasible_clouds: List[int],
    ) -> List[int]:
        ranked = list(feasible_clouds)
        self.rng.shuffle(ranked)
        return ranked