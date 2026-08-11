#!/usr/bin/env python
"""
Run all non-RL baselines on fixed evaluation scenarios.

Example:
    python scripts/run_baselines.py --trials 5 --output results/baselines_smoke
    python scripts/run_baselines.py --trials 200 --output results/baselines_full
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import (
    CostAwarePlacement,
    ILPPlacement,
    KubernetesLoadBalancingPlacement,
    PerformanceAwarePlacement,
    RandomPlacement,
)
from src.data.loader import load_eval_scenarios_grouped
from src.models import build_models
from src.utils.config import load_all_configs
from src.utils.seeding import make_rng


ALGORITHMS = {
    "Random": RandomPlacement,
    "Cost-Aware": CostAwarePlacement,
    "Performance-Aware": PerformanceAwarePlacement,
    "Kubernetes": KubernetesLoadBalancingPlacement,
    "ILP": ILPPlacement,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Trials per scenario size. Use 200 for full evaluation.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/baselines_smoke",
    )
    parser.add_argument(
        "--sla-mode",
        choices=["expected", "sampled"],
        default="sampled",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=list(ALGORITHMS.keys()),
        choices=list(ALGORITHMS.keys()),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_all_configs()

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "placements").mkdir(exist_ok=True)

    # Build a catalog for reading scenarios. Each algorithm/trial gets a fresh
    # infrastructure and fresh request objects.
    _, slice_catalog, _ = build_models(
        cfg,
        rng=make_rng(cfg["simulation"]["seeds"]["eval_seed"]),
    )

    grouped = load_eval_scenarios_grouped(
        cfg,
        slice_catalog,
        module2=None,
    )

    summary_rows = []
    placement_rows = []

    for scenario_idx, (scenario_name, trials) in enumerate(grouped.items()):
        selected_trials = trials[: args.trials]

        for trial_idx, requests_template in enumerate(selected_trials):
            for algorithm_idx, algorithm_name in enumerate(args.algorithms):
                # Rebuild all models so each algorithm starts with clean state
                vnfs, slices, infra = build_models(
                    cfg,
                    rng=make_rng(
                        cfg["simulation"]["seeds"]["eval_seed"]
                        + scenario_idx * 100000
                        + trial_idx * 100
                        + algorithm_idx
                    ),
                )

                # Reconstruct request objects using this fresh SliceCatalog
                requests = []
                for old in requests_template:
                    from src.models import SliceRequest

                    requests.append(
                        SliceRequest(
                            request_id=old.request_id,
                            slice_type=slices.get(old.slice_type.id),
                            scenario_id=old.scenario_id,
                            arrival_index=old.arrival_index,
                            arrival_time_s=old.arrival_time_s,
                            service_type=old.service_type,
                            num_active_users=old.num_active_users,
                            demand_override=old.demand_override,
                        )
                    )

                cls = ALGORITHMS[algorithm_name]
                algorithm = cls(
                    infra=infra,
                    sla_mode=args.sla_mode,
                    rng=make_rng(
                        cfg["simulation"]["seeds"]["eval_seed"]
                        + trial_idx
                        + algorithm_idx
                    ),
                )

                result = algorithm.place_scenario(
                    requests,
                    scenario_name=scenario_name,
                    scenario_id=trial_idx,
                )

                summary_rows.append(result.summary_dict())

                for record in result.placements:
                    row = record.as_dict()
                    row.update(
                        {
                            "algorithm": algorithm_name,
                            "scenario_name": scenario_name,
                            "scenario_id": trial_idx,
                        }
                    )
                    placement_rows.append(row)

                print(
                    f"{scenario_name:12s} trial={trial_idx:3d} "
                    f"{algorithm_name:20s} "
                    f"cost=${result.total_cost:.5f}/h "
                    f"SLA={result.sla_violation_pct:6.2f}% "
                    f"accepted={result.accepted_slices}/{result.num_slices} "
                    f"time={result.execution_time_s:.5f}s"
                )

    metrics = pd.DataFrame(summary_rows)
    placements = pd.DataFrame(placement_rows)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    placements.to_csv(out_dir / "placements.csv", index=False)

    with open(out_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment": {
                    "trials_per_scenario": args.trials,
                    "algorithms": args.algorithms,
                    "sla_mode": args.sla_mode,
                },
                "configs": cfg,
            },
            handle,
            indent=2,
        )

    aggregate_columns = [
        "total_cost",
        "execution_time_s",
        "sla_violation_pct",
        "success_rate_pct",
        "edge_cpu_util_pct",
        "distributed_cpu_util_pct",
        "central_cpu_util_pct",
        "edge_memory_util_pct",
        "distributed_memory_util_pct",
        "central_memory_util_pct",
    ]

    available = [column for column in aggregate_columns if column in metrics.columns]

    aggregate = (
        metrics.groupby(["algorithm", "scenario_name", "num_slices"])[available]
        .agg(["mean", "std"])
        .reset_index()
    )
    aggregate.to_csv(out_dir / "aggregate.csv", index=False)

    print("\nSaved:")
    print(f"  {out_dir / 'config.json'}")
    print(f"  {out_dir / 'metrics.csv'}")
    print(f"  {out_dir / 'placements.csv'}")
    print(f"  {out_dir / 'aggregate.csv'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())