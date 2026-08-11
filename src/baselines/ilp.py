"""
ILP placement baseline for Eq. (6), subject to constraints (1)-(5).

Solver:
    PuLP with CBC.

Sequential operation:
    Slice requests are processed in arrival order. Each request is optimized
    against the currently available NFVI resources.

Variables:
    x[v,m] = 1 if VNF v is placed on cloud m.

Constraint (4) contains products x[v,m] * x[v+1,m']. We introduce binary
variables y[v,w,m,m'] and use exact binary-product linearization:

    y <= x[v,m]
    y <= x[w,m']
    y >= x[v,m] + x[w,m'] - 1

Implementation assumptions:
    * Expected link latency is used in the ILP constraint.
    * The UPF-to-DN term is included, consistently with the environment.
    * Final SLA evaluation may use sampled latency.
"""
from __future__ import annotations

from time import perf_counter
from typing import Dict, Tuple

import pulp

from src.models.request import SliceRequest
from .base import PlacementAlgorithm, SlicePlacementRecord


class ILPPlacement(PlacementAlgorithm):
    name = "ILP"

    def __init__(
        self,
        infra,
        sla_mode: str = "sampled",
        rng=None,
        solver_msg: bool = False,
        time_limit_s: float | None = None,
    ):
        super().__init__(infra=infra, sla_mode=sla_mode, rng=rng)
        self.solver_msg = solver_msg
        self.time_limit_s = time_limit_s

    def _solver(self):
        kwargs = {"msg": self.solver_msg}

        if self.time_limit_s is not None:
            kwargs["timeLimit"] = self.time_limit_s

        return pulp.PULP_CBC_CMD(**kwargs)

    def place_request(self, request: SliceRequest) -> SlicePlacementRecord:
        request.reset_placement()

        vnf_ids = request.vnf_sequence
        clouds = list(range(self.infra.M))

        problem = pulp.LpProblem(
            f"slice_{request.request_id}_placement",
            pulp.LpMinimize,
        )

        # x[v,m] = 1 if VNF v is assigned to cloud m
        x: Dict[Tuple[str, int], pulp.LpVariable] = {
            (v, m): pulp.LpVariable(
                f"x_{v}_{m}",
                lowBound=0,
                upBound=1,
                cat=pulp.LpBinary,
            )
            for v in vnf_ids
            for m in clouds
        }

        # ------------------------------------------------------------------ #
        # Objective, Eq. (6)
        # ------------------------------------------------------------------ #
        problem += pulp.lpSum(
            self.infra[m].cost_per_unit_hour
            * request.demand(v)[0]
            * request.demand(v)[1]
            * x[(v, m)]
            for v in vnf_ids
            for m in clouds
        )

        # ------------------------------------------------------------------ #
        # Constraint (1): each VNF placed exactly once
        # ------------------------------------------------------------------ #
        for v in vnf_ids:
            problem += (
                pulp.lpSum(x[(v, m)] for m in clouds) == 1,
                f"one_cloud_{v}",
            )

        # ------------------------------------------------------------------ #
        # Constraints (2) and (3): residual CPU/RAM capacity
        # ------------------------------------------------------------------ #
        for m in clouds:
            problem += (
                pulp.lpSum(
                    request.demand(v)[0] * x[(v, m)]
                    for v in vnf_ids
                )
                <= self.infra[m].available_cpu,
                f"cpu_capacity_{m}",
            )

            problem += (
                pulp.lpSum(
                    request.demand(v)[1] * x[(v, m)]
                    for v in vnf_ids
                )
                <= self.infra[m].available_memory,
                f"memory_capacity_{m}",
            )

        # ------------------------------------------------------------------ #
        # Constraint (4): user-plane end-to-end latency
        # ------------------------------------------------------------------ #
        if request.slice_type.latency_constraint_active:
            chain = request.slice_type.user_plane_sequence()
            latency_terms = []

            for pair_idx, (v, w) in enumerate(zip(chain[:-1], chain[1:])):
                for m in clouds:
                    for mp in clouds:
                        y = pulp.LpVariable(
                            f"y_{pair_idx}_{v}_{w}_{m}_{mp}",
                            lowBound=0,
                            upBound=1,
                            cat=pulp.LpBinary,
                        )

                        # Exact product y = x[v,m] * x[w,mp]
                        problem += y <= x[(v, m)]
                        problem += y <= x[(w, mp)]
                        problem += y >= x[(v, m)] + x[(w, mp)] - 1

                        latency = self.infra.link_latency(
                            m,
                            mp,
                            mode="expected",
                        )
                        latency_terms.append(latency * y)

            # A3: add latency from UPF placement to external DN
            if chain and request.slice_type._cat().terminates_at_dn:
                upf = chain[-1]
                for m in clouds:
                    latency_terms.append(
                        self.infra.dn_latency(m) * x[(upf, m)]
                    )

            problem += (
                pulp.lpSum(latency_terms)
                <= request.slice_type.latency_budget_ms,
                "user_plane_latency",
            )

        # ------------------------------------------------------------------ #
        # Constraint (5): consolidation
        # ------------------------------------------------------------------ #
        if request.slice_type.consolidation_constraint_active:
            anchor = vnf_ids[0]

            for v in vnf_ids[1:]:
                for m in clouds:
                    problem += (
                        x[(v, m)] == x[(anchor, m)],
                        f"consolidate_{v}_{m}",
                    )

        # ------------------------------------------------------------------ #
        # Solve
        # ------------------------------------------------------------------ #
        start = perf_counter()
        problem.solve(self._solver())
        elapsed = perf_counter() - start

        status = pulp.LpStatus[problem.status]

        if status not in {"Optimal", "Feasible"}:
            request.reject()
            return self._rejected_record(
                request,
                elapsed,
                reason=f"ILP status: {status}",
            )

        assignment: Dict[str, int] = {}

        for v in vnf_ids:
            selected = [
                m for m in clouds
                if pulp.value(x[(v, m)]) is not None
                and pulp.value(x[(v, m)]) > 0.5
            ]

            if len(selected) != 1:
                request.reject()
                return self._rejected_record(
                    request,
                    elapsed,
                    reason=f"ILP returned invalid assignment for {v}: {selected}",
                )

            assignment[v] = selected[0]

        # Validate and commit atomically
        demand_per_cloud = {
            m: {"cpu": 0.0, "memory": 0.0}
            for m in clouds
        }

        for v, m in assignment.items():
            cpu, memory = request.demand(v)
            demand_per_cloud[m]["cpu"] += cpu
            demand_per_cloud[m]["memory"] += memory

        for m in clouds:
            if not self.infra.can_host(
                m,
                demand_per_cloud[m]["cpu"],
                demand_per_cloud[m]["memory"],
            ):
                request.reject()
                return self._rejected_record(
                    request,
                    elapsed,
                    reason=f"Solver assignment violates residual capacity on cloud {m}",
                )

        for v in vnf_ids:
            m = assignment[v]
            cpu, memory = request.demand(v)
            self.infra.allocate(m, cpu, memory)
            request.place(m, v)

        return self._accepted_record(request, elapsed)