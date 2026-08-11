import math

import pytest

from src.baselines import (
    CostAwarePlacement,
    ILPPlacement,
    KubernetesLoadBalancingPlacement,
    PerformanceAwarePlacement,
    RandomPlacement,
)
from src.data.generator import ScenarioGenerator
from src.models import SliceRequest, build_models
from src.utils.seeding import make_rng


def _one_request(slices, slice_type="eMBB", request_id=1):
    return SliceRequest(
        request_id=request_id,
        slice_type=slices.get(slice_type),
    )


def test_cost_aware_places_single_slice_on_central(cfg, models):
    vnfs, slices, infra = models
    algorithm = CostAwarePlacement(infra, sla_mode="expected")

    request = _one_request(slices, "eMBB")
    result = algorithm.place_scenario([request])

    assert result.accepted_slices == 1
    assert result.rejected_slices == 0
    assert set(result.placements[0].placement.values()) == {2}
    assert math.isclose(result.total_cost, 0.0072416)


def test_performance_aware_places_single_slice_on_edge(cfg, models):
    vnfs, slices, infra = models
    algorithm = PerformanceAwarePlacement(infra, sla_mode="expected")

    request = _one_request(slices, "eMBB")
    result = algorithm.place_scenario([request])

    assert result.accepted_slices == 1
    assert set(result.placements[0].placement.values()) == {0}
    assert math.isclose(result.total_cost, 0.072416)


def test_random_placement_is_reproducible(cfg):
    def run(seed):
        vnfs, slices, infra = build_models(cfg, rng=make_rng(seed))
        algorithm = RandomPlacement(
            infra,
            sla_mode="expected",
            rng=make_rng(seed),
        )
        request = _one_request(slices, "eMBB")
        return algorithm.place_scenario([request]).placements[0].placement

    assert run(10) == run(10)


def test_kubernetes_prefers_largest_empty_cloud(models):
    vnfs, slices, infra = models
    algorithm = KubernetesLoadBalancingPlacement(
        infra,
        sla_mode="expected",
    )

    request = _one_request(slices, "eMBB")
    result = algorithm.place_scenario([request])

    assert result.accepted_slices == 1

    # Since the capacities scale proportionally and all clouds start empty,
    # post-placement free fraction is highest in central.
    assert result.placements[0].placement["DU"] == 2


def test_cost_aware_15_slice_central_saturation(cfg):
    vnfs, slices, infra = build_models(cfg, rng=make_rng(1))
    generator = ScenarioGenerator(
        cfg,
        slices,
        module2=None,
        rng=make_rng(2),
    )

    requests = generator.generate(num_slices=15)
    algorithm = CostAwarePlacement(infra, sla_mode="expected")
    result = algorithm.place_scenario(requests)

    assert result.accepted_slices == 15
    assert result.cpu_utilization["central"] > 90.0


def test_performance_aware_15_slice_edge_saturation(cfg):
    vnfs, slices, infra = build_models(cfg, rng=make_rng(1))
    generator = ScenarioGenerator(
        cfg,
        slices,
        module2=None,
        rng=make_rng(2),
    )

    requests = generator.generate(num_slices=15)
    algorithm = PerformanceAwarePlacement(infra, sla_mode="expected")
    result = algorithm.place_scenario(requests)

    assert result.accepted_slices == 15
    assert result.cpu_utilization["edge"] > 90.0


def test_ilp_single_urllc_is_feasible_and_sla_compliant(cfg, models):
    vnfs, slices, infra = models
    algorithm = ILPPlacement(infra, sla_mode="expected")

    request = _one_request(slices, "URLLC")
    result = algorithm.place_scenario([request])

    assert result.accepted_slices == 1
    assert result.rejected_slices == 0
    assert result.sla_violations == 0
    assert result.placements[0].sla_satisfied is True


def test_ilp_single_mmtc_is_consolidated(cfg, models):
    vnfs, slices, infra = models
    algorithm = ILPPlacement(infra, sla_mode="expected")

    request = _one_request(slices, "mMTC")
    result = algorithm.place_scenario([request])

    assert result.accepted_slices == 1
    placement = result.placements[0].placement
    assert len(set(placement.values())) == 1
    assert result.placements[0].consolidated is True


def test_ilp_cost_no_worse_than_performance_aware_single_embb(cfg):
    vnfs1, slices1, infra1 = build_models(cfg, rng=make_rng(1))
    vnfs2, slices2, infra2 = build_models(cfg, rng=make_rng(1))

    ilp = ILPPlacement(infra1, sla_mode="expected")
    perf = PerformanceAwarePlacement(infra2, sla_mode="expected")

    ilp_result = ilp.place_scenario([_one_request(slices1, "eMBB")])
    perf_result = perf.place_scenario([_one_request(slices2, "eMBB")])

    assert ilp_result.total_cost <= perf_result.total_cost


def test_all_baselines_return_common_summary_schema(cfg):
    classes = [
        RandomPlacement,
        CostAwarePlacement,
        PerformanceAwarePlacement,
        KubernetesLoadBalancingPlacement,
        ILPPlacement,
    ]

    required = {
        "algorithm",
        "scenario_name",
        "scenario_id",
        "num_slices",
        "accepted_slices",
        "rejected_slices",
        "sla_violation_pct",
        "total_cost",
        "execution_time_s",
        "edge_cpu_util_pct",
        "distributed_cpu_util_pct",
        "central_cpu_util_pct",
    }

    for idx, cls in enumerate(classes):
        vnfs, slices, infra = build_models(cfg, rng=make_rng(idx))
        algorithm = cls(
            infra,
            sla_mode="expected",
            rng=make_rng(idx),
        )

        result = algorithm.place_scenario(
            [_one_request(slices, "eMBB")],
            scenario_name="test",
            scenario_id=0,
        )

        assert required.issubset(result.summary_dict().keys())