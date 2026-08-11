#!/usr/bin/env python
"""Phase-6 smoke test for all non-RL placement baselines."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import (
    CostAwarePlacement,
    ILPPlacement,
    KubernetesLoadBalancingPlacement,
    PerformanceAwarePlacement,
    RandomPlacement,
)
from src.data.generator import ScenarioGenerator
from src.models import build_models
from src.utils.config import load_all_configs
from src.utils.seeding import make_rng


OK = "  [ok]  "
FAIL = "  [FAIL] "
state = {"checks": 0, "failures": 0}


def check(name, condition, extra=""):
    state["checks"] += 1

    if condition:
        print(f"{OK}{name}" + (f"  ({extra})" if extra else ""))
    else:
        state["failures"] += 1
        print(f"{FAIL}{name}" + (f"  ({extra})" if extra else ""))


def make_scenario(cfg, seed=100, num_slices=5):
    vnfs, slices, infra = build_models(cfg, rng=make_rng(seed))
    generator = ScenarioGenerator(
        cfg,
        slices,
        module2=None,
        rng=make_rng(seed),
    )
    scenario = generator.generate(
        num_slices=num_slices,
        scenario_id=0,
    )
    return vnfs, slices, infra, scenario


def main() -> int:
    cfg = load_all_configs()
    sla_mode = "expected"

    print("=" * 76)
    print("PHASE 6 SMOKE TEST — PLACEMENT BASELINES")
    print("=" * 76)

    algorithms = [
        ("Random", RandomPlacement),
        ("Cost-Aware", CostAwarePlacement),
        ("Performance-Aware", PerformanceAwarePlacement),
        ("Kubernetes", KubernetesLoadBalancingPlacement),
        ("ILP", ILPPlacement),
    ]

    print("\n[1] Five-slice scenario")

    five_results = {}

    for idx, (name, cls) in enumerate(algorithms):
        vnfs, slices, infra, scenario = make_scenario(
            cfg,
            seed=100,
            num_slices=5,
        )

        algorithm = cls(
            infra=infra,
            sla_mode=sla_mode,
            rng=make_rng(100 + idx),
        )

        result = algorithm.place_scenario(
            scenario,
            scenario_name="load_25pct",
            scenario_id=0,
        )
        five_results[name] = result

        check(
            f"{name}: all 5 slices accepted",
            result.accepted_slices == 5,
            f"accepted={result.accepted_slices}, rejected={result.rejected_slices}",
        )
        check(
            f"{name}: non-negative total cost",
            result.total_cost >= 0,
            f"${result.total_cost:.6f}/h",
        )
        check(
            f"{name}: utilization keys present",
            set(result.cpu_utilization)
            == {"edge", "distributed", "central"},
        )
        check(
            f"{name}: 5 placement records",
            len(result.placements) == 5,
        )

        print(
            f"        {name:20s} "
            f"cost=${result.total_cost:.6f}/h  "
            f"SLA={result.sla_violation_pct:.2f}%  "
            f"time={result.execution_time_s:.6f}s"
        )

    print("\n[2] Expected placement tendencies")

    cost_result = five_results["Cost-Aware"]
    performance_result = five_results["Performance-Aware"]

    check(
        "Cost-Aware uses central cloud heavily",
        cost_result.cpu_utilization["central"]
        > cost_result.cpu_utilization["edge"],
        str(cost_result.cpu_utilization),
    )

    check(
        "Performance-Aware uses edge cloud heavily",
        performance_result.cpu_utilization["edge"]
        > performance_result.cpu_utilization["central"],
        str(performance_result.cpu_utilization),
    )

    check(
        "Cost-Aware cost <= Performance-Aware cost",
        cost_result.total_cost <= performance_result.total_cost,
        f"{cost_result.total_cost:.6f} <= {performance_result.total_cost:.6f}",
    )

    print("\n[3] Fifteen-slice scenario")

    fifteen_results = {}

    for idx, (name, cls) in enumerate(algorithms):
        vnfs, slices, infra, scenario = make_scenario(
            cfg,
            seed=200,
            num_slices=15,
        )

        algorithm = cls(
            infra=infra,
            sla_mode=sla_mode,
            rng=make_rng(200 + idx),
        )

        result = algorithm.place_scenario(
            scenario,
            scenario_name="load_75pct",
            scenario_id=0,
        )
        fifteen_results[name] = result

        check(
            f"{name}: result contains 15 slices",
            result.num_slices == 15,
        )
        check(
            f"{name}: accepted + rejected = 15",
            result.accepted_slices + result.rejected_slices == 15,
        )
        check(
            f"{name}: finite cost",
            result.total_cost >= 0,
            f"${result.total_cost:.6f}/h",
        )

        print(
            f"        {name:20s} "
            f"accepted={result.accepted_slices:2d}/15  "
            f"cost=${result.total_cost:.6f}/h  "
            f"SLA={result.sla_violation_pct:.2f}%  "
            f"time={result.execution_time_s:.6f}s"
        )

    ca15 = fifteen_results["Cost-Aware"]
    pa15 = fifteen_results["Performance-Aware"]

    check(
        "Cost-Aware saturates central cloud",
        ca15.cpu_utilization["central"] > 90.0,
        f"{ca15.cpu_utilization['central']:.2f}%",
    )

    check(
        "Performance-Aware saturates edge cloud",
        pa15.cpu_utilization["edge"] > 90.0,
        f"{pa15.cpu_utilization['edge']:.2f}%",
    )

    print("\n[4] ILP constraint behavior")

    ilp = fifteen_results["ILP"]

    check(
        "ILP accepted at least one slice",
        ilp.accepted_slices > 0,
    )
    check(
        "ILP has no expected-latency SLA violations",
        ilp.sla_violations == 0,
        f"{ilp.sla_violations}",
    )

    for record in ilp.placements:
        if record.accepted:
            check(
                f"ILP request {record.request_id} has 7 VNF assignments",
                len(record.placement) == 7,
            )

    print("\n" + "=" * 76)
    passed = state["checks"] - state["failures"]
    print(
        f"RESULT: {passed}/{state['checks']} checks passed — "
        + ("PASS" if state["failures"] == 0 else "FAIL")
    )
    print("=" * 76)

    return 0 if state["failures"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())