"""
Multi-Agent Reinforcement Learning (MARL) Manager — paper Section III-C & Fig. 6.

Manages the disaggregated SlicePilot framework comprising 3 slice-specialized
Double-DQN agents (eMBB, URLLC, mMTC).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.agents.dqn import DQNAgent


class MARLManager:
    """Orchestrates disaggregated slice-specialized RL agents."""

    def __init__(self, cfg: dict, state_dim: int, num_actions: int, seed: int = 42):
        self.cfg = cfg
        self.slice_types = list(cfg["rl"]["agents"].keys())  # ["eMBB", "URLLC", "mMTC"]
        self.state_dim = state_dim
        self.num_actions = num_actions

        # Initialize 3 independent, slice-specialized DQN agents
        self.agents: Dict[str, DQNAgent] = {}
        for idx, st_id in enumerate(self.slice_types):
            agent_seed = seed + idx * 1000
            self.agents[st_id] = DQNAgent(
                agent_id=st_id,
                cfg=cfg,
                state_dim=state_dim,
                num_actions=num_actions,
                seed=agent_seed,
            )

    def select_action(self, agent_id: str, state: np.ndarray, explore: bool = True) -> int:
        """Route action selection to the specialized agent for `agent_id`."""
        if agent_id not in self.agents:
            raise KeyError(f"Unknown agent_id '{agent_id}'. Expected one of {self.slice_types}")
        return self.agents[agent_id].select_action(state, explore=explore)

    def store(self, agent_id: str, state: np.ndarray, action: int,
              reward: float, next_state: np.ndarray, done: bool) -> None:
        """Route transition storage to the active agent's independent buffer."""
        if agent_id not in self.agents:
            raise KeyError(f"Unknown agent_id '{agent_id}'. Expected one of {self.slice_types}")
        self.agents[agent_id].store(state, action, reward, next_state, done)

    def learn(self, agent_id: Optional[str] = None) -> Dict[str, Optional[float]]:
        """Perform gradient update for specified agent or all agents."""
        losses = {}
        if agent_id is not None:
            losses[agent_id] = self.agents[agent_id].learn()
        else:
            for st_id, agent in self.agents.items():
                losses[st_id] = agent.learn()
        return losses

    def current_epsilons(self) -> Dict[str, float]:
        """Return the current exploration rate for each agent."""
        return {st_id: agent.current_epsilon() for st_id, agent in self.agents.items()}

    def save_checkpoints(self, directory: str | Path) -> None:
        """Save network weights for all 3 agents."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        for st_id, agent in self.agents.items():
            agent.save(out_dir / f"agent_{st_id}.pt")

    def load_checkpoints(self, directory: str | Path) -> None:
        """Load network weights for all 3 agents."""
        in_dir = Path(directory)
        for st_id, agent in self.agents.items():
            ckpt_path = in_dir / f"agent_{st_id}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint for agent '{st_id}': {ckpt_path}")
            agent.load(ckpt_path)

    def describe(self) -> dict:
        return {st_id: agent.describe() for st_id, agent in self.agents.items()}