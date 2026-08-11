"""
Training pipeline — paper Section V-A.

  * E = 50,000 episodes; one episode = one scenario (A10)
  * shared-NFVI MARL training (A34): mixed multinomial scenarios; the agent
    owning the current slice type acts / stores / learns
  * periodic GREEDY evaluation on a fixed, disjoint validation set (A43)
  * checkpointing: every save_every_episodes, plus 'best' (by eval return)
    and 'final'

Modes
-----
mode="marl"        -> SlicePilot: 3 slice-specialized Double-DQN agents
mode="monolithic"  -> Baseline 6: single DQN, 33-dim union state (A17)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from src.agents.marl import MARLManager
from src.agents.monolithic import MonolithicAgent, MonolithicStateBuilder
from src.data.generator import ScenarioGenerator
from src.environment import SlicePlacementEnv
from src.models import build_models
from src.models.request import SliceRequest
from src.training.logger import CSVLogger
from src.utils.config import snapshot_config
from src.utils.seeding import make_rng, set_global_seed

TRAIN_COLUMNS = [
    "episode", "scenario_size", "return", "r1_sum", "r2_sum", "r3_sum",
    "total_cost", "slices_placed", "slices_rejected",
    "sla_violations", "sla_violation_pct", "invalid_actions", "steps",
    "eps_eMBB", "eps_URLLC", "eps_mMTC",
    "loss_eMBB", "loss_URLLC", "loss_mMTC", "elapsed_s",
]

EVAL_COLUMNS = [
    "episode", "scenario_size", "eval_idx", "return", "total_cost",
    "slices_placed", "slices_rejected", "sla_violations",
    "sla_violation_pct", "invalid_actions", "steps", "elapsed_s",
]


class Trainer:
    """Unified trainer for the MARL scheduler and the monolithic baseline."""

    def __init__(self, cfg: dict, out_dir: str | Path, mode: str = "marl",
                 scenario_sampler: Optional[Callable[[int], List[SliceRequest]]] = None):
        if mode not in ("marl", "monolithic"):
            raise ValueError(f"unknown mode '{mode}'")
        self.cfg = cfg
        self.mode = mode
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "model").mkdir(exist_ok=True)

        sim = cfg["simulation"]
        rl = cfg["rl"]
        tr = rl["training"]

        # ---- reproducibility ---------------------------------------------
        self.train_seed = int(sim["seeds"]["train_seed"])
        set_global_seed(self.train_seed)

        # ---- models / env --------------------------------------------------
        self.vnfs, self.slices, self.infra = build_models(
            cfg, rng=make_rng(self.train_seed + 1))
        self.env = SlicePlacementEnv(cfg, self.vnfs, self.slices, self.infra,
                                     agent_scope=None)

        # ---- scenario sources ----------------------------------------------
        sizes = list(tr["train_scenario_sizes"])
        self.generator = ScenarioGenerator(
            cfg, self.slices, module2=None, rng=make_rng(self.train_seed))
        if scenario_sampler is not None:
            self._sampler = scenario_sampler
        else:
            self._sampler = lambda ep: self.generator.generate(
                num_slices=int(sizes[ep % len(sizes)]) if False else None,
                scenario_id=ep)

        # fixed validation set (A43)
        self.eval_rng = make_rng(sim["seeds"]["eval_seed"])
        eval_gen = ScenarioGenerator(cfg, self.slices, module2=None,
                                     rng=make_rng(sim["seeds"]["eval_seed"]))
        k = int(tr["eval_scenarios_per_size"])
        self.eval_set: List[List[SliceRequest]] = [
            eval_gen.generate(num_slices=s, scenario_id=1000 + i)
            for i, s in enumerate(sizes) for _ in range(k)
        ]

        # ---- agents ---------------------------------------------------------
        if self.mode == "marl":
            self.marl = MARLManager(cfg, self.env.state_dim, self.env.num_actions,
                                    seed=self.train_seed)
            self.mono = None
            self.mono_builder = None
        else:
            self.marl = None
            self.mono_builder = MonolithicStateBuilder(cfg, self.infra)
            self.mono = MonolithicAgent(cfg,
                                        state_dim=self.mono_builder.state_dim,
                                        num_actions=self.env.num_actions,
                                        seed=self.train_seed)

        # ---- schedule --------------------------------------------------------
        self.num_episodes = int(rl["shared"]["num_episodes"])
        self.eval_every = int(tr["eval_every_episodes"])
        self.save_every = int(rl["checkpointing"]["save_every_episodes"])
        self.print_every = int(tr.get("print_every_episodes", 1000))
        self.best_eval_return = -float("inf")

        # ---- loggers ---------------------------------------------------------
        self.train_log = CSVLogger(self.out_dir / "train_metrics.csv", TRAIN_COLUMNS)
        self.eval_log = CSVLogger(self.out_dir / "eval_metrics.csv", EVAL_COLUMNS)

        snapshot_config(cfg, self.out_dir / "config.json")

    # ------------------------------------------------------------- episodes --
    def _run_episode(self, scenario: List[SliceRequest], explore: bool) -> dict:
        """One episode: rollout the scenario, training when explore=True."""
        t0 = time.perf_counter()
        _, info = self.env.reset(scenario)
        total_return, losses = 0.0, {k: [] for k in ("eMBB", "URLLC", "mMTC")}

        while not self.env.done:
            if self.mode == "marl":
                agent_id = info["agent_id"]
                s = self.env.observe_for(agent_id)
                a = self.marl.select_action(agent_id, s, explore=explore)
                ns, r, term, trunc, info = self.env.step(a)
                ns_agent = (self.env.state_builder.zero_state() if term
                            else self.env.observe_for(agent_id))
                if explore:
                    self.marl.store(agent_id, s, a, r, ns_agent, term)
                    loss = self.marl.agents[agent_id].learn()
                    if loss is not None:
                        losses[agent_id].append(loss)
            else:
                s = self.mono_builder.build(self.env.pending_requests(),
                                            self.env.current_request)
                a = self.mono.select_action(s, explore=explore)
                ns, r, term, trunc, info = self.env.step(a)
                ns_mono = (np.zeros(self.mono_builder.state_dim, dtype=np.float32)
                           if term else
                           self.mono_builder.build(self.env.pending_requests(),
                                                   self.env.current_request))
                if explore:
                    self.mono.store(s, a, r, ns_mono, term)
                    loss = self.mono.learn()
                    if loss is not None:
                        losses["eMBB"].append(loss)   # single-agent column reuse
            total_return += r

        ep = info.get("episode", self.env.stats.as_dict())
        return {
            "return": total_return,
            "r1_sum": ep["r1_sum"], "r2_sum": ep["r2_sum"], "r3_sum": ep["r3_sum"],
            "total_cost": ep["total_cost"],
            "slices_placed": ep["slices_placed"],
            "slices_rejected": ep["slices_rejected"],
            "sla_violations": ep["sla_violations"],
            "sla_violation_pct": ep["sla_violation_pct"],
            "invalid_actions": ep["invalid_actions"],
            "steps": ep["steps"],
            "losses": losses,
            "elapsed_s": time.perf_counter() - t0,
        }

    # ----------------------------------------------------------- evaluation --
    def evaluate(self, episode: int, log: bool = True) -> Dict[str, float]:
        """Greedy rollouts on the fixed validation set.

        log=False is useful after train() has closed the CSV loggers.
        """
        returns = []

        for idx, scenario in enumerate(self.eval_set):
            res = self._run_episode(scenario, explore=False)
            returns.append(res["return"])

            if log and not self.eval_log.closed:
                self.eval_log.log({
                    "episode": episode,
                    "scenario_size": len(scenario),
                    "eval_idx": idx,
                    **{
                        k: res[k]
                        for k in (
                            "return",
                            "total_cost",
                            "slices_placed",
                            "slices_rejected",
                            "sla_violations",
                            "sla_violation_pct",
                            "invalid_actions",
                            "steps",
                            "elapsed_s",
                        )
                    },
                })

        return {
            "eval_mean_return": float(np.mean(returns)) if returns else 0.0
        }

    # --------------------------------------------------------- checkpointing --
    def _save(self, tag: str) -> None:
        d = self.out_dir / "model" / tag
        if self.mode == "marl":
            self.marl.save_checkpoints(d)
        else:
            self.mono.save(d / "agent_monolithic.pt")

    # ----------------------------------------------------------------- loop --
    def train(self, num_episodes: Optional[int] = None) -> None:
        n = int(num_episodes) if num_episodes is not None else self.num_episodes

        for ep in range(1, n + 1):
            scenario = self._sampler(ep)
            res = self._run_episode(scenario, explore=True)

            row = {
                "episode": ep, "scenario_size": len(scenario),
                **{k: res[k] for k in ("return", "r1_sum", "r2_sum", "r3_sum",
                                       "total_cost", "slices_placed",
                                       "slices_rejected", "sla_violations",
                                       "sla_violation_pct", "invalid_actions",
                                       "steps", "elapsed_s")},
            }
            if self.mode == "marl":
                eps = self.marl.current_epsilons()
                row.update({"eps_eMBB": eps["eMBB"], "eps_URLLC": eps["URLLC"],
                            "eps_mMTC": eps["mMTC"]})
                for aid in ("eMBB", "URLLC", "mMTC"):
                    ls = res["losses"][aid]
                    row[f"loss_{aid}"] = float(np.mean(ls)) if ls else ""
            else:
                row.update({"eps_eMBB": self.mono.current_epsilon(),
                            "eps_URLLC": "", "eps_mMTC": "",
                            "loss_URLLC": "", "loss_mMTC": ""})
                ls = res["losses"]["eMBB"]
                row["loss_eMBB"] = float(np.mean(ls)) if ls else ""
            self.train_log.log(row)

            if ep % self.eval_every == 0 or ep == n:
                ev = self.evaluate(ep)
                if ev["eval_mean_return"] > self.best_eval_return:
                    self.best_eval_return = ev["eval_mean_return"]
                    self._save("best")

            if ep % self.save_every == 0:
                self._save(f"ep_{ep}")

            if ep % self.print_every == 0 or ep == n:
                print(f"[{self.mode}] ep {ep}/{n}  "
                      f"return={res['return']:+.1f}  cost=${res['total_cost']:.4f}/h  "
                      f"SLA viol={res['sla_violation_pct']:.1f}%  "
                      f"invalid={res['invalid_actions']}  "
                      f"eps={row['eps_eMBB']:.3f}")

        self._save("final")
        self.train_log.close()
        self.eval_log.close()
        print(f"[{self.mode}] training complete -> {self.out_dir}")