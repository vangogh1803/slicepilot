#!/usr/bin/env python
"""Phase-8 smoke test: MARL coordination & Monolithic RL architecture."""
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
from src.agents import MARLManager, MonolithicStateBuilder, MonolithicAgent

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
    gen = ScenarioGenerator(cfg, slices, module2=None, rng=make_rng(123))

    print("=" * 72)
    print("PHASE 8 SMOKE TEST — MARL MANAGER & MONOLITHIC RL")
    print("=" * 72)

    # -------------------------------------------------- 1. MARL Manager ----
    print("\n[1] MARL Manager Initialization & Routing")
    env = SlicePlacementEnv(cfg, vnfs, slices, infra, agent_scope=None)
    marl = MARLManager(cfg, env.state_dim, env.num_actions, seed=42)

    check("Initialized 3 agents", len(marl.agents) == 3, f"{list(marl.agents.keys())}")
    check("eMBB lr=0.05", marl.agents["eMBB"].learning_rate == 0.05)
    check("URLLC lr=0.01", marl.agents["URLLC"].learning_rate == 0.01)
    check("mMTC lr=0.005", marl.agents["mMTC"].learning_rate == 0.005)

    # Test routing
    sc = gen.generate(num_slices=5, scenario_id=0)
    state, info = env.reset(sc)
    agent_id = info["agent_id"]
    check("Environment provides agent_id", agent_id in marl.agents)

    action = marl.select_action(agent_id, state, explore=True)
    check("MARL selects valid action", action in [0, 1, 2])

    # Store transition for specific agent
    next_state, reward, term, trunc, info_next = env.step(action)
    marl.store(agent_id, state, action, reward, next_state, term)
    check(f"Transition stored in {agent_id} buffer", len(marl.agents[agent_id].buffer) == 1)
    check("Other buffers remain empty", sum(len(a.buffer) for k, a in marl.agents.items() if k != agent_id) == 0)

    # ----------------------------------------------- 2. Monolithic Baseline -
    print("\n[2] Monolithic RL Baseline & 33-Dim State Builder")
    mono_builder = MonolithicStateBuilder(cfg, infra)
    check("Monolithic state dimension = 33", mono_builder.state_dim == 33, f"{mono_builder.state_dim}")

    mono_agent = MonolithicAgent(cfg, state_dim=mono_builder.state_dim, num_actions=3, seed=99)
    check("Monolithic agent ID", mono_agent.agent_id == "Monolithic")
    check("Monolithic lr = 0.05", mono_agent.learning_rate == 0.05)

    mono_state = mono_builder.build(sc, sc[0])
    check("Monolithic state vector shape", mono_state.shape == (33,), f"{mono_state.shape}")
    check("Monolithic state in [0, 1]", np.all(mono_state >= 0.0) and np.all(mono_state <= 1.0))

    mono_action = mono_agent.select_action(mono_state, explore=True)
    check("Monolithic action valid", mono_action in [0, 1, 2])

    # --------------------------------------------- 3. MARL Episode Execution -
       # --------------------------------------------- 3. MARL Episode Execution -
    print("\n[3] Full MARL Scenario Execution")
    infra.reset()
    sc_full = gen.generate(num_slices=10, scenario_id=1)
    state, info = env.reset(sc_full)

    buffers_before = sum(len(agent.buffer) for agent in marl.agents.values())

    steps = 0

    while not env.done:
        acting_agent = info["agent_id"]

        # Observe state for the active slice-specialized agent.
        agent_state = env.observe_for(acting_agent)

        # Deterministic feasible action for smoke test.
        # We are testing MARL routing/storage here, not exploration.
        mask = info["feasible_mask"]
        assert mask is not None and mask.any(), "No feasible action in smoke test"

        # choose cheapest feasible cloud: central -> distributed -> edge
        action = max(i for i, feasible in enumerate(mask) if feasible)

        next_state, reward, term, trunc, info = env.step(action)

        # Store transition in the acting agent's buffer.
        next_agent_state = env.observe_for(acting_agent) if not env.done else next_state
        marl.store(
            acting_agent,
            agent_state,
            action,
            reward,
            next_agent_state,
            term,
        )

        steps += 1

    buffers_after = sum(len(agent.buffer) for agent in marl.agents.values())
    stored_delta = buffers_after - buffers_before

    check("MARL completed scenario", env.done)
    check("Total steps = 70 (10 slices * 7 VNFs)", steps == 70, f"{steps}")
    check("New stored transitions = 70", stored_delta == 70, f"{stored_delta}")
    print("\n" + "=" * 72)
    print(f"RESULT: {_s['n'] - _s['bad']}/{_s['n']} checks passed — "
          + ("PASS" if _s["bad"] == 0 else f"FAIL ({_s['bad']})"))
    print("=" * 72)
    return 0 if _s["bad"] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())