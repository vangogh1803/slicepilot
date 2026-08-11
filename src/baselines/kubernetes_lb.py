"""
Kubernetes load-balancing baseline.

Paper description:
    The default Kubernetes scheduler places VNFs based on resource availability
    to balance utilization across the multi-cloud infrastructure.

The exact score is not stated in the paper.

Implementation assumption:
    Use the kube-scheduler LeastAllocated-style score. For each feasible cloud,
    calculate its normalized free CPU and free memory *after* the prospective
    placement:

        score_m = 0.5 * remaining_cpu_fraction
                + 0.5 * remaining_memory_fraction

    Select the cloud with the largest score.
"""
from __future__ import annotations

from typing import List

from src.models.request import SliceRequest
from .base import SequentialVNFHeuristic


class KubernetesLoadBalancingPlacement(SequentialVNFHeuristic):
    name = "Kubernetes"

    def _score(self, cloud_idx: int, cpu: float, memory: float) -> float:
        cloud = self.infra[cloud_idx]

        remaining_cpu = cloud.available_cpu - cpu
        remaining_memory = cloud.available_memory - memory

        cpu_fraction = remaining_cpu / cloud.cpu_cores
        memory_fraction = remaining_memory / cloud.memory_gib

        return 0.5 * cpu_fraction + 0.5 * memory_fraction

    def rank_clouds(
        self,
        request: SliceRequest,
        vnf_id: str,
        feasible_clouds: List[int],
    ) -> List[int]:
        cpu, memory = request.demand(vnf_id)

        return sorted(
            feasible_clouds,
            key=lambda m: (
                -self._score(m, cpu, memory),
                self.infra[m].cost_per_unit_hour,
                m,
            ),
        )