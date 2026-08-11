"""
Double DQN agent — paper Section III-C, Eqs. (13)-(19).

  (13) Q*(s,a) = E[ r + gamma * max_a' Q*(s',a') ]
  (14) L(theta) = E[ (y - Q_theta(s,a))^2 ]                -> MSE loss
  (16) theta <- theta - alpha * grad L                     -> Adam (A9)
  (17) target network Q_theta'  (hard sync every C = 1000 updates, A36)
  (18) a* = argmax_a' Q_theta(s', a')                      -> online selects
  (19) y = r + gamma * Q_theta'(s', a*)                    -> target evaluates

One DQNAgent = one slice-type expert (eMBB / URLLC / mMTC), each with its own
network, replay buffer, epsilon schedule and learning rate (paper Section V-A).
The MARL orchestration across the three agents arrives in Phase 8.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .replay_buffer import ReplayBuffer


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class QNetwork(nn.Module):
    """MLP value approximator: state_dim -> hidden x L (ReLU) -> num_actions."""

    def __init__(self, state_dim: int, num_actions: int,
                 hidden_size: int = 128, num_hidden_layers: int = 3):
        super().__init__()
        dims = [state_dim] + [hidden_size] * num_hidden_layers
        layers = []
        for i in range(num_hidden_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-1], num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    """Double-DQN agent for one slice type (or the monolithic baseline)."""

    def __init__(self, agent_id: str, cfg: dict, state_dim: int, num_actions: int,
                 hidden_size: Optional[int] = None,
                 learning_rate: Optional[float] = None,
                 seed: int = 0):
        rl = cfg["rl"]
        shared = rl["shared"]

        # per-agent paper hyperparameters (Section V-A); explicit args override
        # so Phase 8 can also build the monolithic baseline from rl["monolithic"].
        if hidden_size is None or learning_rate is None:
            per = rl["agents"][agent_id]
            hidden_size = per["hidden_size"] if hidden_size is None else hidden_size
            learning_rate = per["learning_rate"] if learning_rate is None else learning_rate

        self.agent_id = agent_id
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.hidden_size = int(hidden_size)
        self.learning_rate = float(learning_rate)

        self.gamma = float(shared["gamma"])
        self.batch_size = int(shared["batch_size"])
        self.min_buffer = int(shared["min_buffer_before_learning"])
        self.learn_every = int(shared["learn_every_steps"])
        self.target_sync_interval = int(shared["target_sync_interval"])
        self.grad_clip = float(shared["grad_clip_norm"])

        ex = shared["exploration"]
        self.eps_start = float(ex["epsilon_start"])
        self.eps_end = float(ex["epsilon_end"])
        self.eps_decay = float(ex["decay_constant"])

        self.device = _resolve_device(shared.get("device", "auto"))

        # ---- reproducibility: one seed drives torch init, epsilon-greedy, buffer
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        h = self.hidden_size
        L = int(shared["num_hidden_layers"])
        self.q_online = QNetwork(self.state_dim, self.num_actions, h, L).to(self.device)
        self.q_target = QNetwork(self.state_dim, self.num_actions, h, L).to(self.device)
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.eval()

        opt = shared.get("optimizer", "adam")
        if opt == "adam":
            self.optimizer = torch.optim.Adam(self.q_online.parameters(),
                                              lr=self.learning_rate)
        elif opt == "sgd":
            self.optimizer = torch.optim.SGD(self.q_online.parameters(),
                                             lr=self.learning_rate)
        elif opt == "rmsprop":
            self.optimizer = torch.optim.RMSprop(self.q_online.parameters(),
                                                 lr=self.learning_rate)
        else:
            raise ValueError(f"unknown optimizer '{opt}'")

        self.buffer = ReplayBuffer(int(shared["replay_buffer_size"]),
                                   self.state_dim,
                                   rng=np.random.default_rng(seed + 1))

        self.steps = 0        # exploratory action selections (drives epsilon)
        self.learn_steps = 0  # gradient updates (drives target sync, A36)
        self._since_learn = 0

    # ------------------------------------------------------------ exploration --
    def current_epsilon(self) -> float:
        """eps(t) = eps_end + (eps_start - eps_end) * exp(-t / decay)."""
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -self.steps / self.eps_decay)

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """epsilon-greedy over Q_theta. explore=False -> pure greedy (evaluation)."""
        if explore:
            self.steps += 1
            if self.rng.random() < self.current_epsilon():
                return int(self.rng.integers(0, self.num_actions))
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32,
                                device=self.device).unsqueeze(0)
            return int(self.q_online(s).argmax(dim=1).item())

    # ---------------------------------------------------------------- memory --
    def store(self, state, action: int, reward: float, next_state,
              terminated: bool) -> None:
        self.buffer.add(state, action, reward, next_state, terminated)

    # --------------------------------------------------------------- learning --
    def learn(self) -> Optional[float]:
        """One Double-DQN gradient step. Returns the loss, or None during warm-up."""
        self._since_learn += 1
        if len(self.buffer) < self.min_buffer:
            return None
        if self._since_learn % self.learn_every != 0:
            return None

        batch = self.buffer.sample(self.batch_size)
        states = torch.as_tensor(batch["states"], device=self.device)
        actions = torch.as_tensor(batch["actions"], device=self.device)
        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        next_states = torch.as_tensor(batch["next_states"], device=self.device)
        dones = torch.as_tensor(batch["dones"], device=self.device)

        # Q_theta(s, a)
        q_values = self.q_online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Eq. (18): online network SELECTS
            next_actions = self.q_online(next_states).argmax(dim=1)
            # Eq. (19): target network EVALUATES
            next_q = self.q_target(next_states).gather(
                1, next_actions.unsqueeze(1)).squeeze(1)
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        # Eq. (14): MSE loss
        loss = F.mse_loss(q_values, targets)

        # Eq. (16): gradient step
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_online.parameters(), self.grad_clip)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_sync_interval == 0:
            self.sync_target()

        return float(loss.item())

    def sync_target(self) -> None:
        self.q_target.load_state_dict(self.q_online.state_dict())

    # ---------------------------------------------------------- checkpointing --
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "agent_id": self.agent_id,
            "state_dim": self.state_dim,
            "num_actions": self.num_actions,
            "hidden_size": self.hidden_size,
            "learning_rate": self.learning_rate,
            "online": self.q_online.state_dict(),
            "target": self.q_target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps": self.steps,
            "learn_steps": self.learn_steps,
        }, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(Path(path), map_location=self.device)
        self.q_online.load_state_dict(ckpt["online"])
        self.q_target.load_state_dict(ckpt["target"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.steps = ckpt["steps"]
        self.learn_steps = ckpt["learn_steps"]

    def describe(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "state_dim": self.state_dim,
            "num_actions": self.num_actions,
            "hidden_size": self.hidden_size,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "epsilon": round(self.current_epsilon(), 4),
            "device": str(self.device),
            "params": sum(p.numel() for p in self.q_online.parameters()),
        }

    def __repr__(self) -> str:
        return (f"DQNAgent({self.agent_id}, h={self.hidden_size}, "
                f"lr={self.learning_rate}, eps={self.current_epsilon():.3f})")