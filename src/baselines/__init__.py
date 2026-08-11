"""Placement baselines from the SlicePilot paper."""
from .base import (
    BaselineResult,
    PlacementAlgorithm,
    SequentialVNFHeuristic,
    SlicePlacementRecord,
)
from .random import RandomPlacement
from .cost_aware import CostAwarePlacement
from .performance_aware import PerformanceAwarePlacement
from .kubernetes_lb import KubernetesLoadBalancingPlacement
from .ilp import ILPPlacement

__all__ = [
    "BaselineResult",
    "PlacementAlgorithm",
    "SequentialVNFHeuristic",
    "SlicePlacementRecord",
    "RandomPlacement",
    "CostAwarePlacement",
    "PerformanceAwarePlacement",
    "KubernetesLoadBalancingPlacement",
    "ILPPlacement",
]