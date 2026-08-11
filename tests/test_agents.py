import numpy as np
import pytest
import torch

from src.agents import DQNAgent, QNetwork, ReplayBuffer
from src.environment import SlicePlacementEnv
from src.models import SliceRequest
from src.utils.seeding import make_rng
from copy import deepcopy


@pytest.fixture()
def fast_cfg(cfg_copy):
    cfg_copy["rl"]["shared"]["min_buffer_before_learning"] = 32
    cfg_copy["rl"]["shared"]["target_sync_interval"] = 5
    return cfg_copy


def test_qnetwork_shapes(cfg):
    q = QNetwork(state_dim=24, num_actions=3, hidden_size=128, num_hidden_layers=3)
    out = q(torch.zeros(4, 24))
    assert out.shape == (4, 3)


def test_per_agent_hyperparameters(cfg):
    assert DQNAgent("eMBB", cfg, 24, 3).learning_rate == 0.05
    assert DQNAgent("URLLC", cfg, 24, 3).learning_rate == 0.01
    assert DQNAgent("mMTC", cfg, 24, 3).learning_rate == 0.005
    assert DQNAgent("mMTC", cfg, 24, 3).hidden_size == 256
    for aid in ["eMBB", "URLLC", "mMTC"]:
        assert DQNAgent(aid, cfg, 24, 3).gamma == 0.01


def test_epsilon_schedule(cfg):
    a = DQNAgent("eMBB", cfg, 24, 3, seed=0)
    assert abs(a.current_epsilon() - 1.0) < 1e-9
    a.steps = 25000
    assert abs(a.current_epsilon() - (0.01 + 0.99 * np.exp(-1))) < 1e-6
    a.steps = 10**9
    assert abs(a.current_epsilon() - 0.01) < 1e-6


def test_buffer_fifo_and_sample(cfg):
    buf = ReplayBuffer(100, 24, rng=make_rng(0))
    for i in range(150):
        buf.add(np.zeros(24), 0, float(i), np.zeros(24), False)
    assert len(buf) == 100
    assert 149.0 in buf.rewards
    assert 49.0 not in buf.rewards
    assert buf.sample(32)["states"].shape == (32, 24)


def test_greedy_is_argmax(cfg):
    a = DQNAgent("eMBB", cfg, 24, 3, seed=10)
    state = np.random.rand(24).astype(np.float32)

    with torch.no_grad():
        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=a.device,
        ).unsqueeze(0)

        q = a.q_online(state_tensor)

    assert a.select_action(state, explore=False) == int(q.argmax().item())


def test_exploration_covers_all_actions(cfg):
    a = DQNAgent("eMBB", cfg, 24, 3, seed=11)   # eps starts at 1.0
    state = np.zeros(24, dtype=np.float32)
    seen = {a.select_action(state, explore=True) for _ in range(200)}
    assert seen == {0, 1, 2}


def test_target_sync(fast_cfg):
    a = DQNAgent("eMBB", fast_cfg, 24, 3, seed=4)
    rng = make_rng(0)
    for i in range(64):
        a.store(rng.random(24).astype(np.float32), i % 3, 1.0, np.zeros(24), False)
    for _ in range(5):
        a.learn()
    assert a.learn_steps == 5
    for p1, p2 in zip(a.q_online.parameters(), a.q_target.parameters()):
        assert torch.equal(p1, p2)


def test_overfit_fixed_transition(fast_cfg):
    a = DQNAgent("eMBB", fast_cfg, 24, 3, seed=5)
    s = np.random.rand(24).astype(np.float32)
    for _ in range(64):
        a.store(s, 2, 4.0, np.zeros(24), True)
    first = a.learn()
    for _ in range(300):
        last = a.learn()
    assert last < first


def test_checkpoint_roundtrip(fast_cfg, tmp_path):
    a = DQNAgent("mMTC", fast_cfg, 24, 3, seed=6)
    rng = make_rng(0)
    for _ in range(64):
        a.store(rng.random(24).astype(np.float32), 0, 1.0, np.zeros(24), False)
    a.learn()
    state = rng.random(24).astype(np.float32)
    p = tmp_path / "ckpt.pt"
    a.save(p)
    b = DQNAgent("mMTC", fast_cfg, 24, 3, seed=999)
    b.load(p)
    assert b.select_action(state, explore=False) == a.select_action(state, explore=False)


def test_deterministic_learning(fast_cfg):
    def losses(seed):
        a = DQNAgent("eMBB", fast_cfg, 24, 3, seed=seed)
        rng = make_rng(seed)
        for _ in range(64):
            a.store(rng.random(24).astype(np.float32), 1, 1.0, np.zeros(24), False)
        return [a.learn() for _ in range(5)]
    assert losses(42) == losses(42)


def test_short_learning_run_mmtc(cfg, models):
    """Train on a single mMTC slice and verify the greedy policy."""
    vnfs, slices, infra = models
    env = SlicePlacementEnv(cfg, vnfs, slices, infra, agent_scope=None)
    agent = DQNAgent(
        "mMTC",
        cfg,
        env.state_dim,
        env.num_actions,
        seed=123,
    )

    returns = []

    # Use 800 episodes, matching the successful Phase-7 smoke test.
    for ep in range(800):
        state, _ = env.reset([
            SliceRequest(ep, slices.get("mMTC"))
        ])

        total = 0.0

        while not env.done:
            action = agent.select_action(state, explore=True)

            next_state, reward, terminated, truncated, _ = env.step(action)

            # A37: only true termination disables bootstrapping.
            agent.store(
                state,
                action,
                reward,
                next_state,
                terminated,
            )
            agent.learn()

            state = next_state
            total += reward

        returns.append(total)

    # IMPORTANT: these checks must be outside the episode loop.
    assert len(returns) == 800

    early_return = float(np.mean(returns[:50]))
    late_return = float(np.mean(returns[-50:]))

    # Training remains epsilon-greedy, so do not expect the optimal return of 38.
    assert late_return > early_return

    # Evaluate the learned policy without exploration.
    state, _ = env.reset([
        SliceRequest(9999, slices.get("mMTC"))
    ])

    greedy_return = 0.0
    greedy_actions = []

    while not env.done:
        action = agent.select_action(state, explore=False)

        state, reward, terminated, truncated, _ = env.step(action)

        greedy_actions.append(action)
        greedy_return += reward

    # Optimal mMTC policy:
    #   7 central-cloud decisions × r2=4 = 28
    #   consolidated-slice reward r3 = 10
    #   total = 38
    assert greedy_actions == [2, 2, 2, 2, 2, 2, 2]
    assert abs(greedy_return - 38.0) < 1e-6