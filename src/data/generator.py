
"""
On-the-fly scenario generation for RL training.

Training scenarios are generated dynamically (not from the CSV) to provide
diversity across 50,000 episodes. Evaluation scenarios come from sample_dataset.csv
via loader.py, ensuring all algorithms see identical workloads.

Key design:
  - Uses train_seed (separate from data_seed) -> no leakage
  - Same schema as the CSV scenarios -> training and eval are apples-to-apples
  - demand_source logic identical to loader.py
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.models.vnf import VNFCatalog
from src.models.slice import SliceCatalog
from src.models.request import SliceRequest
from src.data.loader import Module2Lookup


class ScenarioGenerator:
    """Generate slice request scenarios for RL training."""

    def __init__(self, cfg: dict,
                 slice_catalog: SliceCatalog,
                 module2: Optional[Module2Lookup] = None,
                 rng: Optional[np.random.Generator] = None):
        self.cfg = cfg
        self.slice_catalog = slice_catalog
        self.module2 = module2
        self.rng = rng if rng is not None else np.random.default_rng(0)

        sim = cfg["simulation"]
        self.demand_mode = sim.get("demand_source", {}).get("mode", "oai_default")
        self.demand_sampling = sim.get("demand_sampling", {}).get("method", "random")

        # slice type probabilities
        probs = sim["slice_type_sampling"]["probabilities"]
        self.slice_type_ids = list(probs.keys())
        self.slice_type_probs = np.array([probs[k] for k in self.slice_type_ids])
        self.slice_type_probs /= self.slice_type_probs.sum()

        # user levels from the Module-2 lookup or default
        if module2 is not None:
            all_users = set()
            for levels in module2._user_levels.values():
                all_users.update(levels.tolist())
            self.user_levels = sorted(all_users)
        else:
            rp = cfg["vnfs"].get("resource_profile", {})
            self.user_levels = rp.get("user_levels", [10, 50, 100, 200])

        # scenario sizes
        self.scenario_sizes = [s["num_slices"] for s in sim["scenarios"]]

        self._request_counter = 0

    def generate(self, num_slices: Optional[int] = None,
                 scenario_id: int = 0) -> List[SliceRequest]:
        """Generate one scenario with num_slices requests.

        If num_slices is None, randomly picks from {5, 10, 15}.
        """
        if num_slices is None:
            num_slices = int(self.rng.choice(self.scenario_sizes))

        # sample slice types
        types = self.rng.choice(
            self.slice_type_ids, size=num_slices, p=self.slice_type_probs
        )

        requests: List[SliceRequest] = []
        for idx, st_id in enumerate(types):
            st = self.slice_catalog.get(st_id)
            users = int(self.rng.choice(self.user_levels))

            # demand override
            demand_override = None
            if self.demand_mode == "lookup_table" and self.module2 is not None:
                if self.demand_sampling == "random":
                    demand_override = self.module2.sample_demands(st_id, users)
                elif self.demand_sampling == "mean":
                    demand_override = self.module2.mean_demands(st_id, users)
                else:
                    demand_override = self.module2.sample_demands(st_id, users)

            req = SliceRequest(
                request_id=self._request_counter,
                slice_type=st,
                scenario_id=scenario_id,
                arrival_index=idx,
                arrival_time_s=float(idx),
                service_type="",
                num_active_users=users,
                demand_override=demand_override,
            )
            requests.append(req)
            self._request_counter += 1

        return requests

    def generate_batch(self, n_scenarios: int,
                       num_slices: Optional[int] = None
                       ) -> List[List[SliceRequest]]:
        """Generate multiple scenarios."""
        return [self.generate(num_slices, scenario_id=i) for i in range(n_scenarios)]