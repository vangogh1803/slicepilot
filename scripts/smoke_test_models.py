
#!/usr/bin/env python
"""Phase 3 smoke test: data loading, generation, and preprocessing."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_all_configs
from src.utils.seeding import make_rng
from src.models import build_models, SliceRequest
from src.data.loader import Module2Lookup, load_eval_scenarios_grouped
from src.data.generator import ScenarioGenerator
from src.data.preprocessing import StateNormalizer

OK, FAIL = "  [ok]  ", "  [FAIL]"
_s = {"n": 0, "bad": 0}

def check(name, cond, extra=""):
    _s["n"] += 1
    if cond:
        print(f"{OK}{name}" + (f"  ({extra})" if extra else ""))
    else:
        _s["bad"] += 1
        print(f"{FAIL}{name}" + (f"  ({extra})" if extra else ""))


def main() -> int:
    cfg = load_all_configs()
    rng = make_rng(cfg["simulation"]["seeds"]["base_seed"])
    vnfs, slices, infra = build_models(cfg, rng=rng)

    print("=" * 72)
    print("PHASE 3 SMOKE TEST — DATA LOADING + GENERATION")
    print("=" * 72)

    # ================================ Module 2 Lookup =======================
    print("\n[1] Module 2 Lookup Table")
    m2_path = ROOT / "data" / "generated" / "module2_vnf_resources.csv"
    if m2_path.exists():
        m2 = Module2Lookup.from_csv(cfg, m2_path, rng=make_rng(99))
        stats = m2.stats()
        check("Module 2 loaded", stats["total_rows"] > 0,
              f"{stats['total_rows']} rows")
        check("3 slice types", len(stats["slice_types"]) == 3,
              f"{stats['slice_types']}")

        # test sampling
        d = m2.sample_demands("mMTC", 172)
        check("sample_demands returns DU/CU/UPF", set(d.keys()) == {"DU", "CU", "UPF"},
              f"{d}")
        check("DU has cpu_cores and memory_gib",
              "cpu_cores" in d["DU"] and "memory_gib" in d["DU"])
        check("cpu_cores > 0", all(d[v]["cpu_cores"] > 0 for v in d))
        check("memory_gib > 0", all(d[v]["memory_gib"] > 0 for v in d))

        # test nearest user snapping
        d2 = m2.sample_demands("eMBB", 999)  # should snap to nearest
        check("nearest-user snap works for out-of-range users",
              set(d2.keys()) == {"DU", "CU", "UPF"})

        # test mean
        d3 = m2.mean_demands("URLLC", 100)
        check("mean_demands works", set(d3.keys()) == {"DU", "CU", "UPF"})

        # reproducibility
        rng1 = make_rng(42)
        rng2 = make_rng(42)
        m2a = Module2Lookup.from_csv(cfg, m2_path, rng=rng1)
        m2b = Module2Lookup.from_csv(cfg, m2_path, rng=rng2)
        da = m2a.sample_demands("eMBB", 100)
        db = m2b.sample_demands("eMBB", 100)
        check("same seed -> same sample", da == db)

        print(f"\n        Module 2 stats: {stats['rows_per_slice']}")
    else:
        print(f"  [SKIP] Module 2 CSV not found at {m2_path}")
        m2 = None

    # ============================== Eval Scenarios ==========================
    print("\n[2] Evaluation Scenario Loading")
    req_path = ROOT / "data" / "generated" / "sample_dataset.csv"
    if req_path.exists():
        grouped = load_eval_scenarios_grouped(cfg, slices, module2=None, path=req_path)
        check("3 scenario groups", len(grouped) == 3, f"{list(grouped.keys())}")

        total_trials = sum(len(trials) for trials in grouped.values())
        check("600 total trials (200 × 3)", total_trials == 600, f"{total_trials}")

        for sname, trials in grouped.items():
            n = len(trials[0])
            expected = {"load_25pct": 5, "load_50pct": 10, "load_75pct": 15}
            check(f"  {sname}: {len(trials)} trials × {n} slices each",
                  n == expected.get(sname, -1) and len(trials) == 200)

        # verify request objects are proper SliceRequest instances
        first = grouped["load_25pct"][0][0]
        check("requests are SliceRequest", isinstance(first, SliceRequest))
        check("request has correct type", first.slice_type.id in ["eMBB", "URLLC", "mMTC"])
        check("demand_override is None (oai_default mode)",
              first.demand_override is None)

        # demand in oai_default mode
        cpu, mem = first.demand("DU")
        check("DU demand = OAI default (3.0 cores)", abs(cpu - 3.0) < 1e-9, f"{cpu}")
    else:
        print(f"  [SKIP] sample_dataset.csv not found at {req_path}")

    # ============================== Generator ===============================
    print("\n[3] Training Scenario Generator")
    train_rng = make_rng(cfg["simulation"]["seeds"]["train_seed"])
    gen = ScenarioGenerator(cfg, slices, module2=m2, rng=train_rng)

    # generate a 5-slice scenario
    sc5 = gen.generate(num_slices=5, scenario_id=0)
    check("generated 5 requests", len(sc5) == 5)
    check("all are SliceRequest", all(isinstance(r, SliceRequest) for r in sc5))

    # type distribution over many scenarios
    all_types = []
    for i in range(1000):
        sc = gen.generate(num_slices=10, scenario_id=i)
        for r in sc:
            all_types.append(r.slice_type.id)
    from collections import Counter
    counts = Counter(all_types)
    total = sum(counts.values())
    fracs = {k: counts[k] / total for k in sorted(counts)}
    check("eMBB fraction ~ 0.3", abs(fracs.get("eMBB", 0) - 0.3) < 0.03,
          f"{fracs.get('eMBB', 0):.3f}")
    check("URLLC fraction ~ 0.2", abs(fracs.get("URLLC", 0) - 0.2) < 0.03,
          f"{fracs.get('URLLC', 0):.3f}")
    check("mMTC fraction ~ 0.5", abs(fracs.get("mMTC", 0) - 0.5) < 0.03,
          f"{fracs.get('mMTC', 0):.3f}")

    # random scenario size
    sc_rand = gen.generate()
    check("random scenario size in {5,10,15}", len(sc_rand) in [5, 10, 15],
          f"{len(sc_rand)}")

    # reproducibility
    g1 = ScenarioGenerator(cfg, slices, module2=m2, rng=make_rng(77))
    g2 = ScenarioGenerator(cfg, slices, module2=m2, rng=make_rng(77))
    s1 = g1.generate(5)
    s2 = g2.generate(5)
    check("same seed -> same scenario",
          [r.slice_type.id for r in s1] == [r.slice_type.id for r in s2])

    # different seeds -> different
    g3 = ScenarioGenerator(cfg, slices, module2=m2, rng=make_rng(78))
    s3 = g3.generate(10)
    check("different seed -> likely different",
          [r.slice_type.id for r in s1] != [r.slice_type.id for r in s3][:5])

    # ============================== Normalizer ==============================
    print("\n[4] State Normalizer")
    norm = StateNormalizer(cfg)
    desc = norm.describe()
    check("state_dim = 2M+1+2+Q_max = 24", norm.state_dim == 24,
          f"2*3+1+2+15 = {norm.state_dim}")
    print(f"        blocks: {desc['blocks']}")

    # normalize a realistic state
    state = {
        "c_hat": infra.available_vector(),
        "q_z": 5.0,
        "t_z": np.array([26.5, 22.8]),
        "l_z": np.concatenate([np.array([20, 10, 50, 20, 50]),
                               np.zeros(10)]),
    }
    flat = norm.normalize(state)
    check("normalized state shape", flat.shape == (24,), f"{flat.shape}")
    check("all values in [0, 1]", np.all(flat >= -1e-9) and np.all(flat <= 1.0 + 1e-9),
          f"min={flat.min():.4f}, max={flat.max():.4f}")

    # empty infra -> c_hat = 1.0 everywhere
    infra.reset()
    state_empty = {
        "c_hat": infra.available_vector(),
        "q_z": 0,
        "t_z": np.array([0.0, 0.0]),
        "l_z": np.zeros(15),
    }
    flat_empty = norm.normalize(state_empty)
    check("empty state c_hat = 1.0", np.allclose(flat_empty[:6], 1.0),
          f"{flat_empty[:6]}")
    check("empty state q_z = 0", flat_empty[6] == 0.0)

    # ============================== Summary =================================
    print("\n" + "=" * 72)
    print(f"RESULT: {_s['n'] - _s['bad']}/{_s['n']} checks passed — "
          + ("PASS" if _s["bad"] == 0 else f"FAIL ({_s['bad']} failures)"))
    print("=" * 72)
    return 0 if _s["bad"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())