"""
Configuration loading and validation.

Design rules
------------
* Nothing that appears in the paper may be hard-coded outside configs/.
* Every config value carrying a "_source" key states whether it comes from the
  paper or is an implementation assumption.
* load_all_configs() returns a plain dict-of-dicts; downstream modules build
  typed dataclasses from it (Phase 2).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

CONFIG_FILES = {
    "infrastructure": "infrastructure.json",
    "vnfs": "vnfs.json",
    "slices": "slices.json",
    "simulation": "simulation.json",
    "reward": "reward.json",
    "rl": "rl_config.json",
}

# Independent transcription of the paper's own numbers. Used to catch typos in
# the config files. DO NOT edit these to match a config -- edit the config.
PAPER_TOTAL_NFVI_CPU = 112              # 16 + 32 + 64
PAPER_SLICE_CPU = 5.30                  # sum of the 7 OAI VNF CPU demands
PAPER_SLICE_MEM = 4.560                 # sum of the 7 OAI VNF RAM demands
PAPER_LATENCY_BUDGETS = {"eMBB": 20.0, "URLLC": 10.0, "mMTC": 50.0}
PAPER_ARRIVAL_PROBS = {"eMBB": 0.3, "URLLC": 0.2, "mMTC": 0.5}
PAPER_DELTA2 = [1.0, 2.0, 4.0]
PAPER_USER_LEVELS = [10, 50, 100, 200]
PAPER_PROFILED_VNFS = ["DU", "CU", "UPF"]
PAPER_FIG5_CPU_PCT = {
    ("eMBB", "50"):   {"DU": 11.01, "CU": 9.18,  "UPF": 14.15},
    ("eMBB", "200"):  {"DU": 31.67, "CU": 31.04, "UPF": 41.48},
    ("URLLC", "200"): {"DU": 2.93,  "CU": 1.19,  "UPF": 2.71},
    ("mMTC", "200"):  {"DU": 2.77,  "CU": 1.82,  "UPF": 2.82},
}
MODULE2_COLUMNS = ["Slice", "Users", "DU_CPU", "CU_CPU", "UPF_CPU",
                   "DU_RAM", "CU_RAM", "UPF_RAM"]
MODULE1_COLUMNS = ["Slice", "Avg Packet Size", "Packet Rate", "Avg Inter-arrival"]


def _project_root() -> Path:
    # src/utils/config.py -> src/utils -> src -> root
    return Path(__file__).resolve().parents[2]


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_all_configs(config_dir: str | Path | None = None) -> Dict[str, Any]:
    cfg_dir = Path(config_dir) if config_dir else _project_root() / "configs"
    cfg: Dict[str, Any] = {}
    for key, fname in CONFIG_FILES.items():
        fpath = cfg_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing config file: {fpath}")
        cfg[key] = load_json(fpath)
    cfg["_config_dir"] = str(cfg_dir)
    return cfg


def snapshot_config(cfg: Dict[str, Any], out_path: str | Path) -> None:
    """Persist an exact copy of the configs used by an experiment."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, sort_keys=False)


# --------------------------------------------------------------------------- #
#                                  reporting                                   #
# --------------------------------------------------------------------------- #
@dataclass
class ValidationReport:
    errors: List[str]
    warnings: List[str]
    facts: Dict[str, Any]

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        lines = ["=" * 72, "CONFIG VALIDATION REPORT", "=" * 72]
        for k, v in self.facts.items():
            lines.append(f"  [fact ] {k}: {v}")
        for w in self.warnings:
            lines.append(f"  [WARN ] {w}")
        for e in self.errors:
            lines.append(f"  [ERROR] {e}")
        lines.append("-" * 72)
        lines.append("RESULT: " + ("PASS" if self.ok else "FAIL"))
        lines.append("=" * 72)
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
#                            individual validators                             #
# --------------------------------------------------------------------------- #
def _validate_infrastructure(cfg, errors, warnings, facts) -> None:
    infra = cfg["infrastructure"]
    nodes = infra["nodes"]

    if len(nodes) != infra["num_clouds"]:
        errors.append("num_clouds does not match len(nodes)")
    if [n["index"] for n in nodes] != list(range(len(nodes))):
        errors.append("node indices must be 0..M-1 in order")

    total_cpu = sum(n["cpu_cores"] for n in nodes)
    total_mem = sum(n["memory_gib"] for n in nodes)
    facts["total NFVI CPU (cores)"] = total_cpu
    facts["total NFVI RAM (GiB)"] = total_mem
    if total_cpu != PAPER_TOTAL_NFVI_CPU:
        errors.append(f"total CPU {total_cpu} != {PAPER_TOTAL_NFVI_CPU} "
                      "expected from the paper (16+32+64)")

    costs = [n["cost_per_unit_hour"] for n in nodes]
    if not all(costs[i] > costs[i + 1] for i in range(len(costs) - 1)):
        errors.append(f"cloud costs must decrease edge->central, got {costs}")

    ids = [n["id"] for n in nodes]
    pairs = {(p["from"], p["to"]) for p in infra["inter_cloud_latency_ms"]["pairs"]}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if (a, b) not in pairs and (b, a) not in pairs:
                errors.append(f"missing inter-cloud latency for pair ({a},{b})")
    for p in infra["inter_cloud_latency_ms"]["pairs"]:
        if p["std"] < 0:
            errors.append(f"negative latency std for pair {p['from']}->{p['to']}")


def _validate_vnfs(cfg, errors, warnings, facts) -> None:
    vnf_list = cfg["vnfs"]["vnfs"]
    vnf_ids = [v["id"] for v in vnf_list]
    if len(set(vnf_ids)) != len(vnf_ids):
        errors.append("duplicate VNF ids")

    slice_cpu = sum(v["cpu_cores"] for v in vnf_list)
    slice_mem = sum(v["memory_gib"] for v in vnf_list)
    facts["CPU per slice (cores)"] = round(slice_cpu, 4)
    facts["RAM per slice (GiB)"] = round(slice_mem, 4)
    if abs(slice_cpu - PAPER_SLICE_CPU) > 1e-9:
        errors.append(f"per-slice CPU {slice_cpu} != {PAPER_SLICE_CPU} (paper OAI defaults)")
    if abs(slice_mem - PAPER_SLICE_MEM) > 1e-9:
        errors.append(f"per-slice RAM {slice_mem} != {PAPER_SLICE_MEM} (paper OAI defaults)")

    up = [v["id"] for v in vnf_list if v["plane"] == "user"]
    if set(up) != set(PAPER_PROFILED_VNFS):
        errors.append(f"user-plane VNFs must be DU/CU/UPF (Figs. 2-3), got {up}")
    if cfg["vnfs"]["user_plane_chain"]["order"] != PAPER_PROFILED_VNFS:
        warnings.append("user_plane_chain order deviates from DU->CU->UPF")
    if sorted(cfg["vnfs"]["placement_order"]["order"]) != sorted(vnf_ids):
        errors.append("placement_order must be a permutation of all VNF ids")


def _validate_load_arithmetic(cfg, errors, warnings, facts) -> None:
    """Reproduce the paper's own claim: 5/10/15 slices == 25/50/75% of capacity."""
    total_cpu = sum(n["cpu_cores"] for n in cfg["infrastructure"]["nodes"])
    slice_cpu = sum(v["cpu_cores"] for v in cfg["vnfs"]["vnfs"])
    if total_cpu <= 0:
        return
    for sc in cfg["simulation"]["scenarios"]:
        frac = 100.0 * sc["num_slices"] * slice_cpu / total_cpu
        facts[f"CPU load @ {sc['num_slices']} slices"] = f"{frac:.1f}%"
    for n_sl, expected in [(5, 25), (10, 50), (15, 75)]:
        frac = 100.0 * n_sl * slice_cpu / total_cpu
        if abs(frac - expected) > 5.0:
            errors.append(
                f"{n_sl} slices -> {frac:.1f}% CPU but the paper claims ~{expected}% "
                "(>5pp deviation: VNF demands or capacities are misread)")


def _validate_slices(cfg, errors, warnings, facts) -> None:
    slices_c, sim = cfg["slices"], cfg["simulation"]
    vnf_ids = {v["id"] for v in cfg["vnfs"]["vnfs"]}

    probs = {s["id"]: s["arrival_probability"] for s in slices_c["slice_types"]}
    if abs(sum(probs.values()) - 1.0) > 1e-9:
        errors.append(f"slice arrival probabilities must sum to 1, got {probs}")
    if probs != PAPER_ARRIVAL_PROBS:
        warnings.append(f"arrival probabilities differ from paper "
                        f"{PAPER_ARRIVAL_PROBS}: {probs}")
    sim_probs = sim["slice_type_sampling"]["probabilities"]
    if {k: probs.get(k) for k in sim_probs} != sim_probs:
        errors.append("slices.json and simulation.json disagree on arrival probabilities")

    for s in slices_c["slice_types"]:
        unknown = set(s["vnfs"]) - vnf_ids
        if unknown:
            errors.append(f"slice {s['id']} references unknown VNFs {unknown}")
        ac = s["active_constraints"]
        if not (ac["user_plane_latency_eq4"] or ac["consolidation_eq5"]):
            warnings.append(f"slice {s['id']} activates NO slice-specific constraint")

    lat = {s["id"]: s["latency_budget_ms"] for s in slices_c["slice_types"]}
    facts["latency budgets (ms)"] = lat
    if lat != PAPER_LATENCY_BUDGETS:
        errors.append(f"latency budgets differ from paper "
                      f"{PAPER_LATENCY_BUDGETS}: {lat}")


def _validate_reward(cfg, errors, warnings, facts) -> None:
    rew = cfg["reward"]
    ids = [n["id"] for n in cfg["infrastructure"]["nodes"]]
    stypes = {s["id"] for s in cfg["slices"]["slice_types"]}

    if rew["r1_constraint_violation"]["delta1"] >= 0:
        errors.append("delta1 must be negative (paper: delta1 < 0)")

    d2 = rew["r2_cost_efficiency"]["delta2"]
    if set(d2) != set(ids):
        errors.append(f"delta2 keys {set(d2)} must match cloud ids {set(ids)}")
    else:
        vec = [d2[i] for i in ids]
        facts["delta2 [edge,dist,central]"] = vec
        if vec != PAPER_DELTA2:
            warnings.append(f"delta2 differs from paper {PAPER_DELTA2}: {vec}")

    d3 = rew["r3_sla"]["delta3"]
    if any(v <= 0 for v in d3.values()):
        errors.append("all delta3 must be positive (paper: delta3 > 0)")
    if set(d3) != stypes:
        errors.append("delta3 must define a value for every slice type")

    mode = rew["invalid_action_handling"]["mode"]
    if mode not in ("penalize_and_stay", "penalize_and_reject"):
        errors.append(f"unknown invalid_action_handling mode '{mode}'")


def _validate_rl(cfg, errors, warnings, facts) -> None:
    rl, sim = cfg["rl"], cfg["simulation"]
    stypes = {s["id"] for s in cfg["slices"]["slice_types"]}
    sh = rl["shared"]

    for key in ["batch_size", "replay_buffer_size", "num_episodes",
                "target_sync_interval", "gamma"]:
        if key not in sh:
            errors.append(f"rl_config.shared missing '{key}'")
    if sh.get("batch_size", 0) > sh.get("replay_buffer_size", 0):
        errors.append("batch_size > replay_buffer_size")
    if not (0 < sh.get("gamma", -1) <= 1):
        errors.append("gamma must be in (0,1]")
    if sh.get("optimizer") not in ("adam", "sgd", "rmsprop"):
        errors.append(f"unknown optimizer '{sh.get('optimizer')}'")

    ex = sh["exploration"]
    if not (0 < ex["epsilon_end"] <= ex["epsilon_start"] <= 1.0):
        errors.append("require 0 < epsilon_end <= epsilon_start <= 1")
    if ex["decay_constant"] <= 0:
        errors.append("exploration decay_constant must be > 0")

    if set(rl["agents"]) != stypes:
        errors.append(f"rl_config.agents must define one agent per slice type "
                      f"({stypes}), got {set(rl['agents'])}")
    facts["agents (hidden, lr)"] = {k: (v["hidden_size"], v["learning_rate"])
                                    for k, v in rl["agents"].items()}

    max_scen = max(s["num_slices"] for s in sim["scenarios"])
    if sim["state"]["max_queue_length"] < max_scen:
        errors.append(f"state.max_queue_length ({sim['state']['max_queue_length']}) "
                      f"< largest scenario size ({max_scen})")


def _validate_profiles(cfg, errors, warnings, facts) -> None:
    """Validate the MODULE 1 and MODULE 2 configuration blocks."""
    slices_c, vnfs_c = cfg["slices"], cfg["vnfs"]

    # ------------------------------ MODULE 1 ------------------------------ #
    m1s = slices_c.get("module1_schema")
    if m1s is None:
        errors.append("slices.json missing 'module1_schema' (Module 1)")
    else:
        if m1s["columns"] != MODULE1_COLUMNS:
            errors.append(f"module1_schema.columns deviates from the agreed schema "
                          f"{MODULE1_COLUMNS}")
        tol = m1s.get("consistency_tolerance", 0.05)
        m1_facts = {}
        for s in slices_c["slice_types"]:
            tp = s.get("traffic_profile")
            if tp is None:
                errors.append(f"slice {s['id']} missing 'traffic_profile' (Module 1)")
                continue
            missing = [k for k in ("avg_packet_size_bytes", "packet_rate_pps",
                                   "avg_inter_arrival_s") if k not in tp]
            if missing:
                errors.append(f"slice {s['id']}.traffic_profile missing {missing}")
                continue
            rate, iat = tp["packet_rate_pps"], tp["avg_inter_arrival_s"]
            if rate <= 0 or iat <= 0 or tp["avg_packet_size_bytes"] <= 0:
                errors.append(f"slice {s['id']}: Module-1 values must all be > 0")
                continue
            expected = 1.0 / rate
            if abs(iat - expected) / expected > tol:
                errors.append(
                    f"slice {s['id']}: avg_inter_arrival_s={iat} inconsistent with "
                    f"1/packet_rate={expected:.6g} (tol {tol:.0%})")
            m1_facts[s["id"]] = (tp["avg_packet_size_bytes"], rate, iat)
        facts["Module1 (size B, rate pps, iat s)"] = m1_facts

    # ------------------------------ MODULE 2 ------------------------------ #
    rp = vnfs_c.get("resource_profile")
    if rp is None:
        errors.append("vnfs.json missing 'resource_profile' (Module 2)")
        return

    if rp["user_levels"] != PAPER_USER_LEVELS:
        errors.append(f"user_levels must be {PAPER_USER_LEVELS} (Fig. 5), "
                      f"got {rp['user_levels']}")
    if rp["profiled_vnfs"] != PAPER_PROFILED_VNFS:
        errors.append(f"profiled_vnfs must be {PAPER_PROFILED_VNFS} (Fig. 5), "
                      f"got {rp['profiled_vnfs']}")

    got = rp["paper_fig5_cpu_pct"]
    flat = {(st, u): v for st, per_u in got.items() for u, v in per_u.items()}
    if set(flat) != set(PAPER_FIG5_CPU_PCT):
        errors.append(f"paper_fig5_cpu_pct keys {sorted(flat)} != the paper's "
                      f"reported cells {sorted(PAPER_FIG5_CPU_PCT)}")
    for k, exp_v in PAPER_FIG5_CPU_PCT.items():
        if k in flat and flat[k] != exp_v:
            errors.append(f"paper_fig5_cpu_pct{k} = {flat[k]} != paper {exp_v}")
    facts["Module2 paper Fig.5 cells"] = len(flat) * len(PAPER_PROFILED_VNFS)

    for s in slices_c["slice_types"]:
        st = s["id"]
        n_anchors = len(got.get(st, {})) + (1 if st in rp["low_load_anchor_pct"] else 0)
        if n_anchors < 2:
            errors.append(f"Module 2: slice {st} has {n_anchors} anchor(s); "
                          "the power-law fit needs at least 2")

    if rp["cpu_unit"] != "percent":
        warnings.append(f"resource_profile.cpu_unit='{rp['cpu_unit']}' "
                        "(paper Fig. 5 reports percent)")
    if rp["cpu_pct_reference"] not in ("vnf_quota", "one_core", "host"):
        errors.append(f"unknown cpu_pct_reference '{rp['cpu_pct_reference']}'")
    if rp["interpolation"]["method"] != "power_law":
        warnings.append(f"interpolation method '{rp['interpolation']['method']}' "
                        "is not the documented default 'power_law'")

    rs = rp["ram_synthesis"]
    if not (0 <= rs["idle_frac"] < rs["peak_frac"] <= 1.0):
        errors.append("ram_synthesis requires 0 <= idle_frac < peak_frac <= 1")

    if rp["output_schema"]["columns"] != MODULE2_COLUMNS:
        errors.append(f"Module-2 output_schema.columns deviates from the agreed "
                      f"schema {MODULE2_COLUMNS}")


# --------------------------------------------------------------------------- #
#                                 entry point                                  #
# --------------------------------------------------------------------------- #
def validate_configs(cfg: Dict[str, Any]) -> ValidationReport:
    errors: List[str] = []
    warnings: List[str] = []
    facts: Dict[str, Any] = {}

    _validate_infrastructure(cfg, errors, warnings, facts)
    _validate_vnfs(cfg, errors, warnings, facts)
    _validate_load_arithmetic(cfg, errors, warnings, facts)
    _validate_slices(cfg, errors, warnings, facts)
    _validate_reward(cfg, errors, warnings, facts)
    _validate_rl(cfg, errors, warnings, facts)
    _validate_profiles(cfg, errors, warnings, facts)

    return ValidationReport(errors, warnings, facts)


def summarize_assumptions(cfg: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """Walk the config tree and collect every field flagged as an assumption."""
    found: List[Tuple[str, str, str]] = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, str) and k.startswith("_") and "assumption" in v.lower():
                    found.append((path or "<root>", k, v))
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(cfg, "")
    return found