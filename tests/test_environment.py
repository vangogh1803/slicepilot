import math

import numpy as np

from src.models import SliceRequest
from src.environment import SlicePlacementEnv
from src.data.generator import ScenarioGenerator
from src.utils.seeding import make_rng
from src.models import build_models


def test_env_reset_contract(env, generator):
    scenario = generator.generate(num_slices=5, scenario_id=0)

    obs, info = env.reset(scenario)

    assert obs.shape == (24,)
    assert not env.done
    assert info["current_vnf"] == "DU"
    assert info["agent_id"] in ["eMBB", "URLLC", "mMTC"]
    assert info["requests_remaining"] == 5
    assert info["feasible_mask"].shape == (3,)


def test_env_valid_step_reward_and_transition(env, infra, one_urllc):
    env.reset(one_urllc)

    obs, reward, terminated, truncated, info = env.step(2)

    assert info["action_valid"] is True
    assert reward == 4.0
    assert info["reward_breakdown"]["r1"] == 0.0
    assert info["reward_breakdown"]["r2"] == 4.0
    assert info["reward_breakdown"]["r3"] == 0.0
    assert info["current_vnf"] == "CU"
    assert not terminated
    assert not truncated
    assert math.isclose(infra[2].used_cpu, 3.0)


def test_env_invalid_action_penalize_and_stay(env, infra, one_embb):
    infra.reset()
    infra.allocate(0, 15.9, 15.9)

    obs_before, _ = env.reset(one_embb, reset_infra=False)
    obs_after, reward, terminated, truncated, info = env.step(0)

    assert info["action_valid"] is False
    assert reward == -99.0
    assert info["reward_breakdown"]["r1"] == -100.0
    assert info["reward_breakdown"]["r2"] == 1.0
    assert np.allclose(obs_before, obs_after)
    assert info["current_vnf"] == "DU"
    assert not terminated
    assert not truncated


def test_env_retry_cap_rejects_slice(env, infra, one_embb):
    infra.reset()
    infra.allocate(0, 15.9, 15.9)

    env.reset(one_embb, reset_infra=False)

    last = None
    for _ in range(5):
        _, _, terminated, _, last = env.step(0)

    assert last["slice_rejected"] is True
    assert terminated is True
    assert env.stats.slices_rejected == 1
    assert env.stats.slices_placed == 0


def test_env_urllc_all_edge_gets_r3(env, infra, one_urllc):
    env.reset(one_urllc)

    total_reward = 0.0
    last = None

    while not env.done:
        _, r, _, _, last = env.step(0)
        total_reward += r

    assert last["slice_completed"] is True
    assert last["reward_breakdown"]["r3"] == 20.0
    assert last["sla"]["satisfied"] is True
    assert last["episode"]["sla_violations"] == 0
    assert total_reward == 27.0


def test_env_urllc_split_violates_sla(env, infra, one_urllc):
    env.reset(one_urllc)

    last = None
    for i in range(7):
        action = 0 if i == 0 else 2
        _, _, _, _, last = env.step(action)

    assert last["slice_completed"] is True
    assert last["reward_breakdown"]["r3"] == 0.0
    assert last["sla"]["satisfied"] is False
    assert last["episode"]["sla_violations"] == 1
    assert last["episode"]["sla_violation_pct"] == 100.0


def test_env_mmtc_consolidation_reward(env, infra, one_mmtc):
    env.reset(one_mmtc)

    last = None
    while not env.done:
        _, _, _, _, last = env.step(2)

    assert last["reward_breakdown"]["r3"] == 10.0
    assert last["sla"]["satisfied"] is True
    assert last["sla"]["latency_ms"] is None


def test_env_mmtc_split_no_r3(env, infra, one_mmtc):
    env.reset(one_mmtc)

    last = None
    for i in range(7):
        action = 0 if i == 0 else 2
        _, _, _, _, last = env.step(action)

    assert last["reward_breakdown"]["r3"] == 0.0
    assert last["sla"]["satisfied"] is False
    assert last["sla"]["consolidated"] is False


def test_env_full_episode_cheapest_feasible(cfg, models):
    vnfs, slices, infra = models
    gen = ScenarioGenerator(cfg, slices, rng=make_rng(99))
    env = SlicePlacementEnv(cfg, vnfs, slices, infra)

    scenario = gen.generate(num_slices=15, scenario_id=0)
    obs, info = env.reset(scenario)

    steps = 0
    last = None

    while not env.done:
        mask = info["feasible_mask"]
        assert mask.any()

        # choose highest cloud index that is feasible: central first, then distributed, then edge
        action = max(i for i, feasible in enumerate(mask) if feasible)

        obs, reward, terminated, truncated, info = env.step(action)
        last = info
        steps += 1

    ep = last["episode"]

    assert steps == 15 * 7
    assert ep["slices_placed"] == 15
    assert ep["slices_rejected"] == 0
    assert ep["invalid_actions"] == 0
    assert 0.10 <= ep["total_cost"] <= 0.30


def test_env_resource_ledger_equals_sum_of_placed_vnfs(cfg, models):
    """Invariant: cloud.used == sum of placed VNF demands over non-rejected slices."""
    vnfs, slices, infra = models
    gen = ScenarioGenerator(cfg, slices, rng=make_rng(123))
    env = SlicePlacementEnv(cfg, vnfs, slices, infra)

    scenario = gen.generate(num_slices=10, scenario_id=0)
    _, info = env.reset(scenario)

    while not env.done:
        mask = info["feasible_mask"]
        action = max(i for i, feasible in enumerate(mask) if feasible)
        _, _, _, _, info = env.step(action)

    expected_cpu = [0.0, 0.0, 0.0]
    expected_mem = [0.0, 0.0, 0.0]

    for req in env._requests:
        if req.status.value != "placed":
            continue
        for vid, m in req.placement.items():
            cpu, mem = req.demand(vid)
            expected_cpu[m] += cpu
            expected_mem[m] += mem

    for m in range(3):
        assert math.isclose(infra[m].used_cpu, expected_cpu[m])
        assert math.isclose(infra[m].used_memory, expected_mem[m])


def test_env_deterministic_rollout(cfg):
    def rollout(seed):
        rng = make_rng(seed)
        vnfs, slices, infra = build_models(cfg, rng=rng)
        gen = ScenarioGenerator(cfg, slices, rng=make_rng(seed))
        env = SlicePlacementEnv(cfg, vnfs, slices, infra)

        scenario = gen.generate(num_slices=10, scenario_id=0)
        _, info = env.reset(scenario)

        total_reward = 0.0
        while not env.done:
            _, r, _, _, info = env.step(2)
            total_reward += r

        return round(total_reward, 8), round(info["episode"]["total_cost"], 8)

    assert rollout(555) == rollout(555)
    assert rollout(555) != rollout(556)