"""Pytest suite for MARLManager and Monolithic RL baseline."""
import pytest
import numpy as np
from pathlib import Path

from src.agents import MARLManager, MonolithicStateBuilder, MonolithicAgent
from src.environment import SlicePlacementEnv
from src.models import SliceRequest
from src.data.generator import ScenarioGenerator
from src.utils.seeding import make_rng


def test_marl_manager_initialization(cfg):
    marl = MARLManager(cfg, state_dim=24, num_actions=3, seed=42)
    assert set(marl.agents.keys()) == {"eMBB", "URLLC", "mMTC"}
    assert marl.agents["eMBB"].learning_rate == 0.05
    assert marl.agents["URLLC"].learning_rate == 0.01
    assert marl.agents["mMTC"].learning_rate == 0.005


def test_marl_independent_replay_buffers(cfg):
    marl = MARLManager(cfg, state_dim=24, num_actions=3, seed=42)
    s = np.zeros(24, dtype=np.float32)

    marl.store("eMBB", s, 0, 1.0, s, False)
    marl.store("eMBB", s, 1, 2.0, s, False)
    marl.store("URLLC", s, 2, 3.0, s, False)

    assert len(marl.agents["eMBB"].buffer) == 2
    assert len(marl.agents["URLLC"].buffer) == 1
    assert len(marl.agents["mMTC"].buffer) == 0


def test_monolithic_state_builder_dimension(cfg, models):
    vnfs, slices, infra = models
    builder = MonolithicStateBuilder(cfg, infra)
    assert builder.state_dim == 33

    req = SliceRequest(1, slices.get("eMBB"))
    state = builder.build([req], req)
    assert state.shape == (33,)
    assert np.all(state >= 0.0) and np.all(state <= 1.0)


def test_monolithic_agent_action_selection(cfg):
    agent = MonolithicAgent(cfg, state_dim=33, num_actions=3, seed=10)
    state = np.random.rand(33).astype(np.float32)

    action = agent.select_action(state, explore=False)
    assert action in [0, 1, 2]


def test_marl_checkpoint_saving_loading(cfg, tmp_path):
    marl = MARLManager(cfg, state_dim=24, num_actions=3, seed=42)
    save_dir = tmp_path / "marl_ckpts"

    marl.save_checkpoints(save_dir)
    assert (save_dir / "agent_eMBB.pt").exists()
    assert (save_dir / "agent_URLLC.pt").exists()
    assert (save_dir / "agent_mMTC.pt").exists()

    marl_loaded = MARLManager(cfg, state_dim=24, num_actions=3, seed=999)
    marl_loaded.load_checkpoints(save_dir)

    state = np.random.rand(24).astype(np.float32)
    for st_id in ["eMBB", "URLLC", "mMTC"]:
        act_orig = marl.select_action(st_id, state, explore=False)
        act_loaded = marl_loaded.select_action(st_id, state, explore=False)
        assert act_orig == act_loaded