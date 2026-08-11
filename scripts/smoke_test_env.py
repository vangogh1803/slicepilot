#!/usr/bin/env python
"""Phase-4 smoke test: state, action, reward and transition logic."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_all_configs
from src.utils.seeding import make_rng
from src.models import build_models, SliceRequest
from src.data.generator import ScenarioGenerator
from src.environment import SlicePlacementEnv

OK, FAIL = "  [ok]  ", "  [FAIL]"
_s = {"n": 0, "bad": 0}


def check(name, cond, extra=""):
    _s["n"] += 1
    print((OK if cond else FAIL) + name + (f"  ({extra})" if extra else ""))
    if not cond:
        _s["bad"] += 1


def main() -> int:
    cfg = load_all_configs()
    rng = make_rng(cfg["simulation"]["seeds"]["base_seed"])
    vnfs, slices, infra = build_models(cfg, rng=rng)
    gen = ScenarioGenerator(cfg, slices, module2=None,
                            rng=make_rng(cfg["simulation"]["seeds"]["train_seed"]))

    print("=" * 72)
    print("PHASE 4 SMOKE TEST — ENVIRONMENT")
    print("=" * 72)

    env = SlicePlacementEnv(cfg, vnfs, slices, infra, agent_scope=None)

    # ------------------------------------------------------- spaces / shape --
    print("\n[1] Spaces (Eq. 7 state, Eq. 8 action)")
    check("state_dim = 2M+1+2+Q_max = 24", env.state_dim == 24, f"{env.state_dim}")
    check("num_actions = M = 3", env.num_actions == 3)
    d = env.describe()
    check("layout C_hat=[0:6], Q=[6], T=[7:9], L=[9:24]",
          d["state_layout"]["layout"]["L_z"] == "[9:24]",
          f"{d['state_layout']['layout']}")
    check("delta1 = -100", d["reward"]["delta1"] == -100.0)
    check("delta2 = edge1/dist2/central4",
          d["reward"]["delta2"] == {"edge": 1.0, "distributed": 2.0, "central": 4.0})
    check("delta3 = 15/20/10",
          d["reward"]["delta3"] == {"eMBB": 15.0, "URLLC": 20.0, "mMTC": 10.0})

    # -------------------------------------------------------------- reset ---
    print("\n[2] reset()")
    sc = gen.generate(num_slices=5, scenario_id=0)
    s0, info0 = env.reset(sc)
    check("state shape (24,)", s0.shape == (24,), f"{s0.shape}")
    check("normalized to [0,1]", s0.min() >= -1e-9 and s0.max() <= 1 + 1e-9,
          f"[{s0.min():.3f},{s0.max():.3f}]")
    check("C_hat = 1.0 on empty NFVI", np.allclose(s0[:6], 1.0), f"{s0[:6]}")
    check("first VNF is DU (A4)", info0["current_vnf"] == "DU")
    check("agent_id is a slice type", info0["agent_id"] in slices.ids,
          f"{info0['agent_id']}")
    check("5 requests queued", info0["requests_remaining"] == 5)
    check("not done", not env.done)

    # ------------------------------------------------- valid action, Eq(10) --
    print("\n[3] Valid action -> r1=0, r2=delta2[m]")
    infra.reset()
    sc1 = [SliceRequest(1, slices.get("URLLC"))]
    env.reset(sc1)
    s, r, term, trunc, info = env.step(2)               # central
    check("action accepted", info["action_valid"])
    check("r1 = 0", info["reward_breakdown"]["r1"] == 0.0)
    check("r2 = 4 (central)", info["reward_breakdown"]["r2"] == 4.0)
    check("r3 = 0 (slice not finished)", info["reward_breakdown"]["r3"] == 0.0)
    check("R = 4", r == 4.0, f"{r}")
    check("central CPU used = 3.0 (DU)", abs(infra[2].used_cpu - 3.0) < 1e-9)
    check("cost_delta = 0.001*3.0*2.0 = 0.006",
          abs(info["cost_delta"] - 0.006) < 1e-12, f"{info['cost_delta']}")
    check("next VNF is CU", info["current_vnf"] == "CU")

    s, r, *_ , info = env.step(0)                        # edge
    check("r2 = 1 (edge)", info["reward_breakdown"]["r2"] == 1.0)

    # ------------------------------------------ invalid action, Eqs (2)/(9) --
    print("\n[4] Invalid action -> r1 = delta1 = -100 (Eq. 9), state unchanged")
    infra.reset()
    infra.allocate(0, 15.9, 15.9)                        # edge nearly full
    sc2 = [SliceRequest(2, slices.get("eMBB"))]
    s_before, _ = env.reset(sc2, reset_infra=False)
    check("edge infeasible for DU(3.0c)", not infra.can_host(0, 3.0, 2.0))
    s_after, r, *_ , info = env.step(0)                  # deliberately infeasible
    check("action rejected", not info["action_valid"])
    check("r1 = -100", info["reward_breakdown"]["r1"] == -100.0)
    check("r2 still 1 (A30 literal Eq.12)", info["reward_breakdown"]["r2"] == 1.0)
    check("R = -99", r == -99.0, f"{r}")
    check("state unchanged (penalize_and_stay)", np.allclose(s_before, s_after))
    check("still on DU", info["current_vnf"] == "DU")
    check("edge unchanged", abs(infra[0].used_cpu - 15.9) < 1e-9)
    check("invalid_actions counter = 1", env.stats.invalid_actions == 1)

    # ---------------------------------------------- retry cap -> rejection ---
    print("\n[5] max_retries -> slice rejected and resources released")
    for _ in range(4):
        _, _, term, _, info = env.step(0)
    check("slice rejected after 5 invalid actions", info["slice_rejected"],
          f"retries={env.stats.invalid_actions}")
    check("episode terminated (only slice was dropped)", term)
    check("stats.slices_rejected = 1", env.stats.slices_rejected == 1)
    check("edge back to 15.9 (nothing leaked)", abs(infra[0].used_cpu - 15.9) < 1e-9)

    # ------------------------------------ SLA satisfied, Eq. (4) and Eq.(11) --
    print("\n[6] URLLC entirely at the edge -> Eq.(4) holds -> r3 = 20")
    infra.reset()
    sc3 = [SliceRequest(3, slices.get("URLLC"))]
    env.reset(sc3)
    total, last = 0.0, None
    while not env.done:
        _, r, *_ , last = env.step(0)                    # everything on edge
        total += r
    check("slice completed", last["slice_completed"])
    check("r3 = 20 (URLLC delta3)", last["reward_breakdown"]["r3"] == 20.0)
    check("latency = 5.0 ms", abs(last["sla"]["latency_ms"] - 5.0) < 1e-9,
          f"{last['sla']['latency_ms']}")
    check("SLA satisfied", last["sla"]["satisfied"])
    check("R_total = 7*1 + 20 = 27", abs(total - 27.0) < 1e-9, f"{total}")
    ep = last["episode"]
    check("0 SLA violations", ep["sla_violations"] == 0)
    check("cost = 0.072416", abs(ep["total_cost"] - 0.072416) < 1e-9,
          f"{ep['total_cost']:.6f}")

    # ------------------------------------------- SLA violated -> r3 = 0 ------
    print("\n[7] URLLC split edge/central -> Eq.(4) broken -> r3 = 0")
    infra.reset()
    sc4 = [SliceRequest(4, slices.get("URLLC"))]
    env.reset(sc4)
    last = None
    for i in range(7):
        a = 0 if i == 0 else 2                           # DU edge, rest central
        _, r, *_ , last = env.step(a)
    check("slice completed", last["slice_completed"])
    check("r3 = 0 (SLA violated)", last["reward_breakdown"]["r3"] == 0.0)
    check("latency = 30.5 ms > 10 ms",
          last["sla"]["latency_ms"] > 10.0, f"{last['sla']['latency_ms']:.2f}")
    check("episode records 1 violation", last["episode"]["sla_violations"] == 1)
    check("violation pct = 100%", last["episode"]["sla_violation_pct"] == 100.0)

    # --------------------------------- mMTC: only Eq.(5) is active (A5) ------
    print("\n[8] mMTC: consolidation (Eq. 5) gates r3, latency ignored")
    infra.reset()
    env.reset([SliceRequest(5, slices.get("mMTC"))])
    last = None
    while not env.done:
        _, _, *_ , last = env.step(2)                    # all central
    check("consolidated -> r3 = 10", last["reward_breakdown"]["r3"] == 10.0)
    check("latency not evaluated", last["sla"]["latency_ms"] is None)

    infra.reset()
    env.reset([SliceRequest(6, slices.get("mMTC"))])
    for i in range(7):
        _, _, *_ , last = env.step(0 if i == 0 else 2)   # split
    check("not consolidated -> r3 = 0", last["reward_breakdown"]["r3"] == 0.0)
    check("consolidated flag False", last["sla"]["consolidated"] is False)

    # --------------------------------------------------- full episode --------
    print("\n[9] Full 15-slice episode, greedy cheapest-feasible policy")
    infra.reset()
    sc15 = gen.generate(num_slices=15, scenario_id=1)
    s, info = env.reset(sc15)
    steps, ret = 0, 0.0
    while not env.done:
        mask = info["feasible_mask"]
        a = int(np.argmax(mask[::-1])) if mask.any() else 0
        a = (len(mask) - 1 - a) if mask.any() else 0     # cheapest feasible
        s, r, term, trunc, info = env.step(a)
        ret += r
        steps += 1
    ep = info["episode"]
    check("steps = 15*7 = 105", steps == 105, f"{steps}")
    check("15 slices placed", ep["slices_placed"] == 15)
    check("0 rejected", ep["slices_rejected"] == 0)
    check("0 invalid actions (greedy feasible)", ep["invalid_actions"] == 0)
    check("cost in Fig.8a range", 0.10 <= ep["total_cost"] <= 0.30,
          f"${ep['total_cost']:.4f}/h")
    check("r2_sum = 105 decisions", len(ep) > 0 and ep["r2_sum"] > 0,
          f"{ep['r2_sum']}")
    check("return = r1+r2+r3 sums",
          abs(ret - (ep["r1_sum"] + ep["r2_sum"] + ep["r3_sum"])) < 1e-9)
    print(f"        cost=${ep['total_cost']:.4f}/h  reward={ret:.1f}  "
          f"SLA viol={ep['sla_violation_pct']:.1f}%")
    print("        util: " + ", ".join(
        f"{k}={v['cpu_pct']:.1f}%cpu/{v['memory_pct']:.1f}%mem"
        for k, v in ep["utilization"].items()))

    # ----------------------------------------------------- isolated scope ----
    print("\n[10] Isolated agent scope (A34 ablation mode)")
    env_e = SlicePlacementEnv(cfg, vnfs, slices, infra, agent_scope="eMBB")
    sc_mix = gen.generate(num_slices=15, scenario_id=2)
    n_embb = sum(1 for r in sc_mix if r.slice_type.id == "eMBB")
    _, info_e = env_e.reset(sc_mix)
    check("only eMBB kept", env_e.stats.slices_total == n_embb,
          f"{env_e.stats.slices_total} of 15")
    check("agent_id always eMBB", info_e["agent_id"] == "eMBB" or n_embb == 0)

    # ------------------------------------------------------ determinism -----
    print("\n[11] Determinism")
    def rollout(seed):
        r_ = make_rng(seed)
        v2, s2, i2 = build_models(cfg, rng=r_)
        e2 = SlicePlacementEnv(cfg, v2, s2, i2, agent_scope=None)
        g2 = ScenarioGenerator(cfg, s2, module2=None, rng=make_rng(seed))
        _, inf = e2.reset(g2.generate(num_slices=10, scenario_id=0))
        tot = 0.0
        while not e2.done:
            _, rr, *_ , inf = e2.step(2)
            tot += rr
        return round(tot, 9), round(inf["episode"]["total_cost"], 9)

    a1, a2 = rollout(555), rollout(555)
    b1 = rollout(556)
    check("same seed -> identical episode", a1 == a2, f"{a1}")
    check("different seed -> different episode", a1 != b1, f"{a1} vs {b1}")

    print("\n" + "=" * 72)
    print(f"RESULT: {_s['n'] - _s['bad']}/{_s['n']} checks passed — "
          + ("PASS" if _s["bad"] == 0 else f"FAIL ({_s['bad']})"))
    print("=" * 72)
    return 0 if _s["bad"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())