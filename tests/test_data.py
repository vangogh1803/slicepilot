from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src.data.loader import Module2Lookup, load_eval_scenarios_grouped
from src.data.generator import ScenarioGenerator
from src.utils.seeding import make_rng


def test_sample_dataset_exists(project_root):
    path = project_root / "data" / "generated" / "sample_dataset.csv"
    assert path.exists(), "Run scripts/make_sample_dataset.py or provide sample_dataset.csv"


def test_sample_dataset_schema(project_root):
    path = project_root / "data" / "generated" / "sample_dataset.csv"
    df = pd.read_csv(path)

    required = {
        "scenario_name",
        "scenario_num_slices",
        "scenario_id",
        "request_id",
        "arrival_index",
        "slice_type",
        "num_active_users",
        "latency_budget_ms",
    }

    assert required.issubset(df.columns)
    assert len(df) == 6000


def test_eval_scenario_grouping(cfg, slices, project_root):
    path = project_root / "data" / "generated" / "sample_dataset.csv"

    grouped = load_eval_scenarios_grouped(cfg, slices, module2=None, path=path)

    assert set(grouped.keys()) == {"load_25pct", "load_50pct", "load_75pct"}
    assert len(grouped["load_25pct"]) == 200
    assert len(grouped["load_50pct"]) == 200
    assert len(grouped["load_75pct"]) == 200

    assert all(len(trial) == 5 for trial in grouped["load_25pct"])
    assert all(len(trial) == 10 for trial in grouped["load_50pct"])
    assert all(len(trial) == 15 for trial in grouped["load_75pct"])


def test_eval_requests_are_oai_default_in_path_a(cfg, slices, project_root):
    path = project_root / "data" / "generated" / "sample_dataset.csv"

    grouped = load_eval_scenarios_grouped(cfg, slices, module2=None, path=path)

    req = grouped["load_25pct"][0][0]

    assert req.demand_override is None
    assert req.demand("DU") == (3.0, 2.0)


def test_module2_lookup_if_file_exists(cfg, project_root):
    path = project_root / "data" / "generated" / "module2_vnf_resources.csv"

    if not path.exists():
        pytest.skip("module2_vnf_resources.csv not present")

    lookup = Module2Lookup.from_csv(cfg, path, rng=make_rng(1))
    stats = lookup.stats()

    assert stats["total_rows"] > 0
    assert set(stats["slice_types"]) == {"eMBB", "URLLC", "mMTC"}

    d = lookup.sample_demands("mMTC", 172)

    assert set(d.keys()) == {"DU", "CU", "UPF"}
    assert all(d[v]["cpu_cores"] > 0 for v in d)
    assert all(d[v]["memory_gib"] > 0 for v in d)


def test_module2_lookup_determinism_if_file_exists(cfg, project_root):
    path = project_root / "data" / "generated" / "module2_vnf_resources.csv"

    if not path.exists():
        pytest.skip("module2_vnf_resources.csv not present")

    a = Module2Lookup.from_csv(cfg, path, rng=make_rng(99))
    b = Module2Lookup.from_csv(cfg, path, rng=make_rng(99))

    assert a.sample_demands("eMBB", 122) == b.sample_demands("eMBB", 122)


def test_lookup_table_mode_attaches_demands_if_file_exists(cfg_copy, slices, project_root):
    path = project_root / "data" / "generated" / "module2_vnf_resources.csv"
    req_path = project_root / "data" / "generated" / "sample_dataset.csv"

    if not path.exists():
        pytest.skip("module2_vnf_resources.csv not present")

    cfg_copy["simulation"]["demand_source"]["mode"] = "lookup_table"
    cfg_copy["simulation"]["demand_sampling"]["method"] = "random"

    lookup = Module2Lookup.from_csv(cfg_copy, path, rng=make_rng(5))
    grouped = load_eval_scenarios_grouped(cfg_copy, slices, module2=lookup, path=req_path)

    req = grouped["load_25pct"][0][0]

    assert req.demand_override is not None
    assert set(req.demand_override.keys()) == {"DU", "CU", "UPF"}

    # DU should now come from lookup table, not necessarily the OAI default.
    cpu, mem = req.demand("DU")
    assert cpu > 0
    assert mem > 0


def test_training_generator_slice_distribution(cfg, slices):
    gen = ScenarioGenerator(cfg, slices, module2=None, rng=make_rng(123))

    types = []
    for i in range(1000):
        scenario = gen.generate(num_slices=10, scenario_id=i)
        types.extend([r.slice_type.id for r in scenario])

    counts = Counter(types)
    total = sum(counts.values())

    frac_embb = counts["eMBB"] / total
    frac_urllc = counts["URLLC"] / total
    frac_mmtc = counts["mMTC"] / total

    assert abs(frac_embb - 0.3) < 0.03
    assert abs(frac_urllc - 0.2) < 0.03
    assert abs(frac_mmtc - 0.5) < 0.03


def test_training_generator_reproducibility(cfg, slices):
    g1 = ScenarioGenerator(cfg, slices, module2=None, rng=make_rng(77))
    g2 = ScenarioGenerator(cfg, slices, module2=None, rng=make_rng(77))

    s1 = g1.generate(num_slices=15, scenario_id=0)
    s2 = g2.generate(num_slices=15, scenario_id=0)

    assert [r.slice_type.id for r in s1] == [r.slice_type.id for r in s2]
    assert [r.num_active_users for r in s1] == [r.num_active_users for r in s2]