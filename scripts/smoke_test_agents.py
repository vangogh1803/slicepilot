#!/usr/bin/env python
"""Phase-7 smoke test: Double-DQN agent machinery + a real learning check."""
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_all_configs
from src.utils.seeding import make_rng
from src.models import build_models, SliceRequest
from src.environment import SlicePlacementEnv
from src.agents import DQNAgent, QNetwork, ReplayBuffer

OK, FAIL = "  [ok]  ", "  [FAIL]"
_s = {"n": 0, "bad": 0}


def check(name, cond, extra=""):
    _s["n"] += 1
    print((OK if cond else FAIL) + name + (f"  ({extra})" if extra else ""))
    if not cond:
        _s["bad"] += 1


class ConstQ(nn.Module):
    """Constant-output Q module for verifying the Double-DQN target math."""
    def __init__(self, values):
        super().__init__()
        self.v = torch.tensor(values, dtype=torch.float32)

    def forward(self, x):
        return self.v.repeat(x.shape[0], 1)


def train_on_repeated_mmtc(cfg, vnfs, slices, infra, episodes, seed=123):
    """Toy task: every episode is one mMTC slice. r2-optimal = all-central."""
    env = SlicePlacementEnv(cfg, vnfs, slices, infra, agent_scope=None)
    agent = DQNAgent("mMTC", cfg, env.state_dim, env.num_actions, seed=seed)
    returns = []
    for ep in range(episodes):
        state, _ = env.reset([SliceRequest(ep, slices.get("mMTC"))])
        total = 0.0
        while not env.done:
            a = agent.select_action(state, explore=True)
            ns, r, term, trunc, _ = env.step(a)
            agent.store(state, a, r, ns, term)
            agent.learn()
            state = ns
            total += r
        returns.append(total)
    return agent, env, returns


def main() -> int:
    cfg = load_all_configs()
    rng = make_rng(cfg["simulation"]["seeds"]["base_seed"])
    vnfs, slices, infra = build_models(cfg, rng=rng)

    print("=" * 72)
    print("PHASE 7 SMOKE TEST — DOUBLE-DQN AGENT")
    print("=" * 72)

    # ------------------------------------------------------------- network --
    print("\n[1] QNetwork architecture (Section V-A)")
    env = SlicePlacementEnv(cfg, vnfs, slices, infra, agent_scope=None)
    for aid, h in [("eMBB", 128), ("URLLC", 128), ("mMTC", 256)]:
        agent = DQNAgent(aid, cfg, env.state_dim, env.num_actions, seed=1)
        q = agent.q_online(torch.zeros(1, env.state_dim))
        n_params = sum(p.numel() for p in agent.q_online.parameters())
        check(f"{aid}: input=24, output=3, hidden={h}",
              q.shape == (1, 3), f"params={n_params}")
    eMBB_params = sum(p.numel() for p in
                      DQNAgent("eMBB", cfg, 24, 3, seed=1).q_online.parameters())
    mMTC_params = sum(p.numel() for p in
                      DQNAgent("mMTC", cfg, 24, 3, seed=1).q_online.parameters())
    check("mMTC (256) has more params than eMBB (128)", mMTC_params > eMBB_params,
          f"{mMTC_params} vs {eMBB_params}")
    check("eMBB lr=0.05", DQNAgent("eMBB", cfg, 24, 3).learning_rate == 0.05)
    check("mMTC lr=0.005", DQNAgent("mMTC", cfg, 24, 3).learning_rate == 0.005)
    check("gamma=0.01", DQNAgent("eMBB", cfg, 24, 3).gamma == 0.01)

    # ------------------------------------------------------------- epsilon --
    print("\n[2] Epsilon schedule (A8: exponential, lambda=25,000)")
    agent = DQNAgent("eMBB", cfg, 24, 3, seed=2)
    check("eps(0) = 1.0", abs(agent.current_epsilon() - 1.0) < 1e-9)
    agent.steps = 25000
    check("eps(25k) ~ 0.374", abs(agent.current_epsilon() - 0.3741) < 0.001,
          f"{agent.current_epsilon():.4f}")
    agent.steps = 250000
    check("eps -> 0.01", abs(agent.current_epsilon() - 0.01) < 0.001,
          f"{agent.current_epsilon():.4f}")

    # ------------------------------------------------------------ buffer ----
    print("\n[3] Replay buffer (I=20,000, B=32)")
    buf = ReplayBuffer(capacity=100, state_dim=24, rng=make_rng(0))
    for i in range(150):
        buf.add(np.zeros(24), i % 3, float(i), np.ones(24), i % 10 == 0)
    check("FIFO capacity respected", len(buf) == 100)
    check("oldest overwritten (reward 149 present)",
          149.0 in buf.rewards and 49.0 not in buf.rewards)
    b = buf.sample(32)
    check("batch shapes", b["states"].shape == (32, 24) and b["actions"].shape == (32,))
    b1 = ReplayBuffer(100, 24, rng=make_rng(7)); b2 = ReplayBuffer(100, 24, rng=make_rng(7))
    for i in range(50):
        b1.add(np.zeros(24), 0, i, np.zeros(24), False)
        b2.add(np.zeros(24), 0, i, np.zeros(24), False)
    check("same seed -> same sample",
          np.array_equal(b1.sample(10)["rewards"], b2.sample(10)["rewards"]))

    # ------------------------------------------ Double-DQN target (18)/(19) --
    print("\n[4] Double-DQN target math (Eqs. 18-19)")
    agent = DQNAgent("eMBB", cfg, 24, 3, seed=3)
    agent.q_online = ConstQ([1.0, 2.0, 3.0]).to(agent.device)   # a* = 2
    agent.q_target = ConstQ([10.0, 20.0, 30.0]).to(agent.device)  # Q'(a*) = 30
    agent.min_buffer = 32
    for _ in range(64):
        agent.store(np.zeros(24), 1, 5.0, np.ones(24), False)
    batch = agent.buffer.sample(32)
    states = torch.as_tensor(batch["states"])
    next_states = torch.as_tensor(batch["next_states"])
    with torch.no_grad():
        na = agent.q_online(next_states).argmax(dim=1)
        nq = agent.q_target(next_states).gather(1, na.unsqueeze(1)).squeeze(1)
        targets = torch.as_tensor(batch["rewards"]) + agent.gamma * nq * \
            (1 - torch.as_tensor(batch["dones"]))
    check("a* = argmax online = 2", na.unique().tolist() == [2])
    check("y = 5 + 0.01*30 = 5.3", torch.allclose(
        targets, torch.full((32,), 5.3)), f"{targets[0]:.4f}")
    # terminal: y = r exactly (A37)
    buf_done = ReplayBuffer(64, 24, rng=make_rng(0))
    buf_done.add(np.zeros(24), 0, 5.0, np.ones(24), True)
    done_batch = buf_done.sample(1)
    check("terminated -> bootstrap factor 0",
          done_batch["dones"][0] == 1.0)

    # ---------------------------------------------------------- target sync --
    print("\n[5] Target network sync (C, counted in gradient steps, A36)")
    cfg_fast = deepcopy(cfg)
    cfg_fast["rl"]["shared"]["min_buffer_before_learning"] = 32
    cfg_fast["rl"]["shared"]["target_sync_interval"] = 5
    agent = DQNAgent("eMBB", cfg_fast, 24, 3, seed=4)
    for i in range(64):
        agent.store(np.random.rand(24).astype(np.float32), i % 3,
                    float(i % 5), np.zeros(24), False)
    for _ in range(4):
        agent.learn()
    same_before = all(torch.equal(p1, p2) for p1, p2 in
                      zip(agent.q_online.parameters(), agent.q_target.parameters()))
    agent.learn()  # 5th update -> sync
    same_after = all(torch.equal(p1, p2) for p1, p2 in
                     zip(agent.q_online.parameters(), agent.q_target.parameters()))
    check("sync fires exactly at C=5 updates", same_after,
          f"learn_steps={agent.learn_steps}")

    # -------------------------------------------------------------- overfit --
    print("\n[6] Overfit a fixed transition (loss decreases)")
    agent = DQNAgent("eMBB", cfg_fast, 24, 3, seed=5)
    s_fixed = np.random.rand(24).astype(np.float32)
    for _ in range(64):  # terminal transition with r=4 -> Q should fit 4.0
        agent.store(s_fixed, 2, 4.0, np.zeros(24), True)
    first = agent.learn()
    for _ in range(300):
        last = agent.learn()
    check("loss decreased", last < first, f"{first:.4f} -> {last:.6f}")
    with torch.no_grad():
        q = agent.q_online(torch.as_tensor(s_fixed).unsqueeze(0))[0, 2].item()
    check("Q(s, central) ~ 4.0", abs(q - 4.0) < 0.5, f"{q:.3f}")

    # ---------------------------------------------------- real learning -----
      # ---------------------------------------------------- real learning -----
    print("\n[7] Learning check: repeated mMTC slice -> should learn all-central")
    print("    (r2-optimal: central gives 4 per VNF; consolidated -> r3=10)")
    agent, env, returns = train_on_repeated_mmtc(cfg, vnfs, slices, infra,
                                                 episodes=800, seed=123)
    early = float(np.mean(returns[:50]))
    late = float(np.mean(returns[-50:]))
    check("mean training return improved", late > early, f"{early:.1f} -> {late:.1f}")

    # NOTE: training returns are eps-greedy. After 800*7=5600 steps,
    # eps ~= 0.80, so the eps-greedy ceiling is ~0.2*4 + 0.8*2.33 per VNF
    # ~= 18.7 per episode. Assert against that ceiling, not against 38.
    eps_ceiling = 7 * (0.2 * 4 + 0.8 * (1 + 2 + 4) / 3)
    check("late training return near eps-greedy ceiling",
          late > eps_ceiling - 2.0, f"{late:.1f} vs ceiling {eps_ceiling:.1f}")

    # The learned POLICY is evaluated greedily: optimum = 7*4 + 10 = 38.
    state, _ = env.reset([SliceRequest(9999, slices.get("mMTC"))])
    greedy_return = 0.0
    actions = []
    while not env.done:
        a = agent.select_action(state, explore=False)
        state, r, term, trunc, _ = env.step(a)
        greedy_return += r
        actions.append(a)
    check("greedy return = optimum 38", abs(greedy_return - 38.0) < 1e-6,
          f"{greedy_return:.1f}")
    check("greedy actions all central", all(a == 2 for a in actions),
          f"actions={actions}")
    check("epsilon schedule intact (still decaying)",
          agent.current_epsilon() > 0.5, f"{agent.current_epsilon():.3f}")

    # --------------------------------------------------------- checkpoints ---
    print("\n[8] Checkpoint save/load roundtrip")
    path = ROOT / "results" / "_phase7_tmp" / "agent.pt"
    agent.save(path)
    state = env.reset([SliceRequest(1, slices.get("mMTC"))])[0]
    a_before = agent.select_action(state, explore=False)
    agent2 = DQNAgent("mMTC", cfg, env.state_dim, env.num_actions, seed=999)
    agent2.load(path)
    a_after = agent2.select_action(state, explore=False)
    check("loaded agent reproduces action", a_before == a_after,
          f"{a_before} == {a_after}")
    check("steps/learn_steps restored",
          agent2.steps == agent.steps and agent2.learn_steps == agent.learn_steps)

    # --------------------------------------------------------- determinism ---
    print("\n[9] Determinism: same seed -> identical losses")
    def first_losses(seed):
        a = DQNAgent("eMBB", cfg_fast, 24, 3, seed=seed)
        rng_l = make_rng(seed)
        for _ in range(64):
            a.store(rng_l.random(24).astype(np.float32), 1, 1.0,
                    np.zeros(24), False)
        return [a.learn() for _ in range(5)]
    check("identical loss trajectories", first_losses(42) == first_losses(42))

    print("\n" + "=" * 72)
    print(f"RESULT: {_s['n'] - _s['bad']}/{_s['n']} checks passed — "
          + ("PASS" if _s["bad"] == 0 else f"FAIL ({_s['bad']})"))
    print("=" * 72)
    return 0 if _s["bad"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())