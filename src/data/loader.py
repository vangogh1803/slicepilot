
"""
Data loading for SlicePilot reproduction.

Two files:
  sample_dataset.csv          -> slice request stream (eval scenarios)
  module2_vnf_resources.csv   -> per-(slice,users) VNF resource demands (100k rows)

Two demand modes:
  oai_default   -> ignore Module-2 CSV, use fixed OAI values from vnfs.json (paper baseline)
  lookup_table  -> sample real demands from Module-2 CSV (improved paper)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models.vnf import VNFCatalog
from src.models.slice import SliceCatalog
from src.models.request import SliceRequest


def _default_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "generated"


# =========================================================================== #
#                           MODULE 2 LOOKUP TABLE                              #
# =========================================================================== #

class Module2Lookup:
    """Indexed access to the 100k-row module2_vnf_resources.csv.

    Columns: Slice, Users, DU_CPU, CU_CPU, UPF_CPU, DU_RAM, CU_RAM, UPF_RAM
    CPU = percent, RAM = MB (as confirmed by the user).
    """

    REQUIRED_COLS = ["Slice", "Users",
                     "DU_CPU", "CU_CPU", "UPF_CPU",
                     "DU_RAM", "CU_RAM", "UPF_RAM"]
    CPU_COLS = ["DU_CPU", "CU_CPU", "UPF_CPU"]
    RAM_COLS = ["DU_RAM", "CU_RAM", "UPF_RAM"]
    VNFS = ["DU", "CU", "UPF"]

    def __init__(self, df: pd.DataFrame, cfg: dict,
                 rng: Optional[np.random.Generator] = None):
        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"module2_vnf_resources.csv missing columns: {missing}")

        self.df = df.copy()
        self.rng = rng if rng is not None else np.random.default_rng(0)

        # conversion constants from config
        rp = cfg["vnfs"].get("resource_profile", {})
        self.cpu_ref = rp.get("cpu_pct_reference", "vnf_quota")
        self.mb_to_gib = float(rp.get("mb_to_gib_divisor", 1024))
        self.host_cores = float(rp.get("host_cores", 24))

        # OAI quotas for cpu_pct_reference = "vnf_quota"
        self.oai_quota = {}
        for v in cfg["vnfs"]["vnfs"]:
            self.oai_quota[v["id"]] = {
                "cpu_cores": float(v["cpu_cores"]),
                "memory_gib": float(v["memory_gib"]),
            }

        # build index: (slice_type, users) -> list of row indices
        self._index: Dict[Tuple[str, int], np.ndarray] = {}
        for (sl, u), group in self.df.groupby(["Slice", "Users"]):
            self._index[(str(sl), int(u))] = group.index.values

        # also build a per-slice index (all users) for nearest-user lookup
        self._slice_index: Dict[str, np.ndarray] = {}
        for sl, group in self.df.groupby("Slice"):
            self._slice_index[str(sl)] = group.index.values

        # unique user levels per slice type
        self._user_levels: Dict[str, np.ndarray] = {}
        for sl in self.df["Slice"].unique():
            self._user_levels[str(sl)] = np.sort(
                self.df[self.df["Slice"] == sl]["Users"].unique()
            )

    def _nearest_users(self, slice_type: str, users: int) -> int:
        """Snap to the nearest available user level for this slice type."""
        levels = self._user_levels.get(slice_type)
        if levels is None:
            raise KeyError(f"No data for slice type '{slice_type}'")
        idx = np.argmin(np.abs(levels - users))
        return int(levels[idx])

    def _pct_to_cores(self, pct: float, vnf_id: str) -> float:
        """Convert CPU percent to cores."""
        if self.cpu_ref == "vnf_quota":
            return pct / 100.0 * self.oai_quota[vnf_id]["cpu_cores"]
        elif self.cpu_ref == "one_core":
            return pct / 100.0
        elif self.cpu_ref == "host":
            return pct / 100.0 * self.host_cores
        raise ValueError(f"Unknown cpu_pct_reference: {self.cpu_ref}")

    def _mb_to_gib(self, mb: float) -> float:
        return mb / self.mb_to_gib

    def sample_demands(self, slice_type: str, users: int
                       ) -> Dict[str, Dict[str, float]]:
        """Sample one row randomly and return {vnf_id: {cpu_cores, memory_gib}}.

        Only covers DU, CU, UPF (user-plane VNFs profiled in Fig. 5).
        Control-plane VNFs (NRF, UUA, AMF, SMF) always use OAI defaults.
        """
        nearest_u = self._nearest_users(slice_type, users)
        key = (slice_type, nearest_u)
        indices = self._index.get(key)
        if indices is None or len(indices) == 0:
            raise KeyError(f"No Module-2 rows for ({slice_type}, {nearest_u})")

        row_idx = self.rng.choice(indices)
        row = self.df.loc[row_idx]

        out: Dict[str, Dict[str, float]] = {}
        for vnf in self.VNFS:
            cpu_pct = float(row[f"{vnf}_CPU"])
            ram_mb = float(row[f"{vnf}_RAM"])
            out[vnf] = {
                "cpu_cores": round(self._pct_to_cores(cpu_pct, vnf), 6),
                "memory_gib": round(self._mb_to_gib(ram_mb), 6),
            }
        return out

    def mean_demands(self, slice_type: str, users: int
                     ) -> Dict[str, Dict[str, float]]:
        """Average over all rows matching (slice_type, nearest_users)."""
        nearest_u = self._nearest_users(slice_type, users)
        key = (slice_type, nearest_u)
        indices = self._index.get(key)
        if indices is None or len(indices) == 0:
            raise KeyError(f"No Module-2 rows for ({slice_type}, {nearest_u})")

        sub = self.df.loc[indices]
        out: Dict[str, Dict[str, float]] = {}
        for vnf in self.VNFS:
            cpu_pct = float(sub[f"{vnf}_CPU"].mean())
            ram_mb = float(sub[f"{vnf}_RAM"].mean())
            out[vnf] = {
                "cpu_cores": round(self._pct_to_cores(cpu_pct, vnf), 6),
                "memory_gib": round(self._mb_to_gib(ram_mb), 6),
            }
        return out

    def stats(self) -> dict:
        """Summary statistics for validation."""
        return {
            "total_rows": len(self.df),
            "slice_types": sorted(self.df["Slice"].unique().tolist()),
            "user_levels_per_slice": {
                k: v.tolist() for k, v in self._user_levels.items()
            },
            "rows_per_slice": self.df["Slice"].value_counts().to_dict(),
        }

    @classmethod
    def from_csv(cls, cfg: dict, path: str | Path | None = None,
                 rng: Optional[np.random.Generator] = None) -> "Module2Lookup":
        p = Path(path) if path else _default_dir() / "module2_vnf_resources.csv"
        df = pd.read_csv(p)
        return cls(df, cfg, rng)


# =========================================================================== #
#                        SLICE REQUEST LOADING (EVAL)                          #
# =========================================================================== #

def load_eval_scenarios(cfg: dict,
                        slice_catalog: "SliceCatalog",
                        module2: Optional[Module2Lookup] = None,
                        path: str | Path | None = None,
                        ) -> Dict[Tuple[str, int], List[SliceRequest]]:
    """Load sample_dataset.csv and group into scenarios.

    Returns: {(scenario_name, scenario_id): [SliceRequest, ...]}

    demand_source mode:
      oai_default   -> demand_override is None (uses VNFCatalog defaults)
      lookup_table  -> demand_override is populated from Module-2 CSV
    """
    p = Path(path) if path else _default_dir() / "sample_dataset.csv"
    df = pd.read_csv(p)

    required = ["scenario_name", "scenario_num_slices", "scenario_id",
                "request_id", "arrival_index", "slice_type",
                "num_active_users", "latency_budget_ms"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"sample_dataset.csv missing columns: {missing}")

    demand_mode = cfg["simulation"].get("demand_source", {}).get("mode", "oai_default")
    sampling = cfg["simulation"].get("demand_sampling", {}).get("method", "random")

    scenarios: Dict[Tuple[str, int], List[SliceRequest]] = {}

    for (sname, sid), group in df.groupby(["scenario_name", "scenario_id"]):
        group = group.sort_values("arrival_index")
        requests: List[SliceRequest] = []

        for _, row in group.iterrows():
            st = slice_catalog.get(row["slice_type"])

            # decide demands
            demand_override = None
            if demand_mode == "lookup_table" and module2 is not None:
                if sampling == "random":
                    up_demands = module2.sample_demands(
                        row["slice_type"], int(row["num_active_users"]))
                elif sampling == "mean":
                    up_demands = module2.mean_demands(
                        row["slice_type"], int(row["num_active_users"]))
                else:
                    up_demands = module2.sample_demands(
                        row["slice_type"], int(row["num_active_users"]))
                demand_override = up_demands  # only DU/CU/UPF; rest use OAI defaults

            req = SliceRequest(
                request_id=int(row["request_id"]),
                slice_type=st,
                scenario_id=int(row["scenario_id"]),
                arrival_index=int(row["arrival_index"]),
                arrival_time_s=float(row.get("arrival_time_s", 0.0)),
                service_type=str(row.get("service_type", "")),
                num_active_users=int(row["num_active_users"]),
                demand_override=demand_override,
            )
            requests.append(req)

        scenarios[(str(sname), int(sid))] = requests

    return scenarios


def load_eval_scenarios_grouped(cfg: dict,
                                slice_catalog: "SliceCatalog",
                                module2: Optional[Module2Lookup] = None,
                                path: str | Path | None = None,
                                ) -> Dict[str, List[List[SliceRequest]]]:
    """Group by scenario_name, returning lists of trials.

    Returns: {"load_25pct": [[req, req, ...], [req, ...], ...], ...}
    """
    flat = load_eval_scenarios(cfg, slice_catalog, module2, path)
    grouped: Dict[str, List[List[SliceRequest]]] = {}
    for (sname, sid), reqs in sorted(flat.items()):
        grouped.setdefault(sname, []).append(reqs)
    return grouped