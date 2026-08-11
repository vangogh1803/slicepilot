#!/usr/bin/env python
"""
Phase-1 synthetic dataset generator.

IMPORTANT
---------
SCHEMA PLACEHOLDER, not the paper's real data. The paper's data came from a
physical 5G testbed (Module 1 = UPTCB) and an OAI stress harness (Module 2 =
UPVSB). Only the CPU cells tagged `paper_fig5` / `paper_bound` are quoted from
the paper text.

Outputs (data/generated/)
-------------------------
module1_traffic_profile.csv            MODULE 1 (UPTCB)     3 rows
module2_vnf_resources.csv              MODULE 2 (UPVSB)    12 rows
module2_vnf_resources.provenance.csv   per-cell source tags 72 rows
sample_dataset.csv                     slice request stream (used by the env)
sample_vnf_demands.csv                 per-request VNF demands (optional override)
"""
from __future__ import annotations

import sys
from math import exp, log
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_all_configs          # noqa: E402
from src.utils.seeding import make_rng                 # noqa: E402

OUT = ROOT / "data" / "generated"
DATASET_ID = "synthetic_v2"


# --------------------------------------------------------------------------- #
#  MODULE 1 (UPTCB)                                                            #
#  Slice | Avg Packet Size | Packet Rate | Avg Inter-arrival                   #
# --------------------------------------------------------------------------- #
def build_module1(cfg) -> pd.DataFrame:
    cols = cfg["slices"]["module1_schema"]["columns"]
    rows = []
    for s in cfg["slices"]["slice_types"]:
        tp = s["traffic_profile"]
        rows.append({
            cols[0]: s["id"],
            cols[1]: tp["avg_packet_size_bytes"],
            cols[2]: tp["packet_rate_pps"],
            cols[3]: tp["avg_inter_arrival_s"],
        })
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- #
#  MODULE 2 (UPVSB)                                                            #
#  Slice | Users | DU_CPU | CU_CPU | UPF_CPU | DU_RAM | CU_RAM | UPF_RAM       #
# --------------------------------------------------------------------------- #
def _anchors_for(rp, slice_type, vnf):
    """Collect sorted (users, cpu_pct, provenance) anchors for one (slice, vnf)."""
    out = []
    for users_str, per_vnf in rp["paper_fig5_cpu_pct"].get(slice_type, {}).items():
        out.append((int(users_str), float(per_vnf[vnf]), "paper_fig5"))
    low = rp["low_load_anchor_pct"].get(slice_type)
    if low is not None:
        tag = "paper_bound" if low.get("_source") == "paper_bound" else "assumed_anchor"
        out.append((int(low["users"]), float(low["value"]), tag))
    return sorted(out, key=lambda t: t[0])


def _power_law(anchors):
    """Fit log(y) = a + b*log(x) through the two extreme anchors."""
    if len(anchors) < 2:
        raise ValueError(f"need >=2 anchors to fit a power law, got {anchors}")
    (x0, y0, _), (x1, y1, _) = anchors[0], anchors[-1]
    b = (log(y1) - log(y0)) / (log(x1) - log(x0))
    a = log(y0) - b * log(x0)
    return a, b


def build_module2(cfg):
    """Returns (wide_dataframe, provenance_dataframe)."""
    rp = cfg["vnfs"]["resource_profile"]
    quota = {v["id"]: v for v in cfg["vnfs"]["vnfs"]}
    slice_ids = [s["id"] for s in cfg["slices"]["slice_types"]]
    vnf_ids = rp["profiled_vnfs"]
    levels = rp["user_levels"]
    lo = rp["interpolation"]["clip_min_pct"]
    hi = rp["interpolation"]["clip_max_pct"]

    # ---- pass 1: CPU percentages ----------------------------------------- #
    cpu, prov = {}, {}
    for st in slice_ids:
        for vnf in vnf_ids:
            anchors = _anchors_for(rp, st, vnf)
            exact = {u: (y, tag) for u, y, tag in anchors}
            a, b = _power_law(anchors)
            for u in levels:
                if u in exact:
                    val, tag = exact[u]
                else:
                    val, tag = exp(a + b * log(u)), "fitted"
                cpu[(st, vnf, u)] = float(np.clip(round(val, 3), lo, hi))
                prov[(st, vnf, u, "CPU")] = tag

    # ---- pass 2: RAM (synthetic, bounded by the provisioned quota) -------- #
    rs = rp["ram_synthesis"]
    idle, peak = rs["idle_frac"], rs["peak_frac"]
    vnf_max = {v: max(cpu[(st, v, u)] for st in slice_ids for u in levels)
               for v in vnf_ids}

    ram = {}
    for st in slice_ids:
        for vnf in vnf_ids:
            for u in levels:
                load = cpu[(st, vnf, u)] / vnf_max[vnf] if vnf_max[vnf] > 0 else 0.0
                frac = idle + (peak - idle) * load
                ram[(st, vnf, u)] = round(quota[vnf]["memory_gib"] * frac, 4)
                prov[(st, vnf, u, "RAM")] = "synthetic"

    # ---- wide table exactly as specified ---------------------------------- #
    cols = rp["output_schema"]["columns"]
    rows = []
    for st in slice_ids:
        for u in levels:
            rows.append({
                "Slice": st, "Users": u,
                "DU_CPU": cpu[(st, "DU", u)],
                "CU_CPU": cpu[(st, "CU", u)],
                "UPF_CPU": cpu[(st, "UPF", u)],
                "DU_RAM": ram[(st, "DU", u)],
                "CU_RAM": ram[(st, "CU", u)],
                "UPF_RAM": ram[(st, "UPF", u)],
            })
    wide = pd.DataFrame(rows, columns=cols)

    prov_rows = [{"Slice": k[0], "Users": k[2], "column": f"{k[1]}_{k[3]}", "source": v}
                 for k, v in prov.items()]
    provenance = (pd.DataFrame(prov_rows)
                  .sort_values(["Slice", "Users", "column"])
                  .reset_index(drop=True))
    return wide, provenance


# --------------------------------------------------------------------------- #
#  SPB INPUTS                                                                  #
# --------------------------------------------------------------------------- #
def build_requests(cfg, rng) -> pd.DataFrame:
    sim = cfg["simulation"]
    stypes = {s["id"]: s for s in cfg["slices"]["slice_types"]}
    probs = sim["slice_type_sampling"]["probabilities"]
    order = list(stypes.keys())
    p = np.array([probs[k] for k in order], dtype=float)
    p /= p.sum()

    levels = cfg["vnfs"]["resource_profile"]["user_levels"]
    dt = sim["arrival_process"]["inter_arrival_time_s"]
    rows, rid = [], 0

    for sc in sim["scenarios"]:
        for trial in range(sim["num_trials"]):
            types = rng.choice(order, size=sc["num_slices"], p=p)
            for k, st in enumerate(types):
                spec = stypes[st]
                rows.append({
                    "dataset_id": DATASET_ID,
                    "scenario_name": sc["name"],
                    "scenario_num_slices": sc["num_slices"],
                    "scenario_id": trial,
                    "request_id": rid,
                    "arrival_index": k,
                    "arrival_time_s": round(k * dt, 6),
                    "slice_type": st,
                    "service_type": str(rng.choice(spec["example_service_types"])),
                    "num_active_users": int(rng.choice(levels)),
                    "latency_budget_ms": spec["latency_budget_ms"],
                    "demand_source": "oai_default",
                    "seed": int(sim["seeds"]["data_seed"]),
                })
                rid += 1
    return pd.DataFrame(rows)


def build_vnf_demands(cfg, requests: pd.DataFrame) -> pd.DataFrame:
    """Long format. Paper proof-of-concept: uniform OAI defaults for every slice."""
    vnfs = {v["id"]: v for v in cfg["vnfs"]["vnfs"]}
    stypes = {s["id"]: s for s in cfg["slices"]["slice_types"]}
    rows = []
    for r in requests.itertuples(index=False):
        for vid in stypes[r.slice_type]["vnfs"]:
            v = vnfs[vid]
            rows.append({
                "dataset_id": DATASET_ID, "request_id": r.request_id, "vnf_id": vid,
                "cpu_cores": v["cpu_cores"], "memory_gib": v["memory_gib"],
                "source": "oai_default_paper",
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main() -> int:
    cfg = load_all_configs()
    rng = make_rng(cfg["simulation"]["seeds"]["data_seed"])
    OUT.mkdir(parents=True, exist_ok=True)

    m1 = build_module1(cfg)
    m1.to_csv(OUT / "module1_traffic_profile.csv", index=False)

    m2, m2p = build_module2(cfg)
    m2.to_csv(OUT / "module2_vnf_resources.csv", index=False)
    m2p.to_csv(OUT / "module2_vnf_resources.provenance.csv", index=False)

    req = build_requests(cfg, rng)
    req.to_csv(OUT / "sample_dataset.csv", index=False)

    dem = build_vnf_demands(cfg, req)
    dem.to_csv(OUT / "sample_vnf_demands.csv", index=False)

    print("=" * 78)
    print("MODULE 1 (UPTCB) -> module1_traffic_profile.csv        [ALL SYNTHETIC]")
    print("=" * 78)
    print(m1.to_string(index=False))

    print("\n" + "=" * 78)
    print("MODULE 2 (UPVSB) -> module2_vnf_resources.csv")
    print("CPU = %, RAM = GiB. CPU: paper Fig.5 where available, else power-law fit.")
    print("RAM: fully synthetic (the paper reports no RAM values).")
    print("=" * 78)
    print(m2.to_string(index=False))

    print("\nprovenance counts (36 CPU cells + 36 RAM cells = 72):")
    print(m2p.source.value_counts().to_string())

    print("\n" + "=" * 78)
    print("SPB INPUTS")
    print("=" * 78)
    print(f"sample_dataset.csv        rows={len(req):>6}")
    print(f"sample_vnf_demands.csv    rows={len(dem):>6}")
    print("\nslice-type mix (target 0.3 eMBB / 0.2 URLLC / 0.5 mMTC):")
    print(req.slice_type.value_counts(normalize=True).round(3).to_string())
    print("\nrequests per scenario size:")
    print(req.groupby("scenario_num_slices").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())