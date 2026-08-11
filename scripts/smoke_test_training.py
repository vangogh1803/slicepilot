#!/usr/bin/env python
"""Phase-9 smoke test: the training loop runs, logs, checkpoints, and learns."""
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import SliceRequest
from src.training import Trainer
from src.utils.config import load_all_configs

OK, FAIL = "  [ok]  ", "  [FAIL]"
_s = {"n": 0, "bad": 0}


def check(name, cond, extra=""):
    _s["n"] += 1
    print((OK if cond else FAIL) + name + (f"  ({extra})" if extra else ""))
    if not cond:
        _s["bad"] += 1


def fast_cfg():
    cfg = deepcopy(load_all_configs())
    cfg["rl"]["shared"]["min_buffer_before_learning"] = 200
    cfg["rl"]["checkpointing"]["save_every_episodes"] = 400
    cfg["rl"]["training"]["eval_every_episodes"] = 200
    cfg["rl"]["training"]["eval_scenarios_per_size"] = 1
    cfg["rl"]["training"]["print_every_episodes"] = 100000  # silence
    return cfg


def main() -> int:
    print("=" * 72)
    print("PHASE 9 SMOKE TEST — TRAINING PIPELINE")
    print("=" * 72)

    # ------------------------------------------------ short MARL run --------
    print("\n[1] Short MARL training run (400 episodes)")
    out1 = ROOT / "results" / "_smoke_train_marl"
    cfg1 = fast_cfg()
    trainer = Trainer(cfg1, out_dir=out1, mode="marl")
    trainer.train(num_episodes=400)

    tm = pd.read_csv(out1 / "train_metrics.csv")
    em = pd.read_csv(out1 / "eval_metrics.csv")
    check("train_metrics has 400 rows", len(tm) == 400, f"{len(tm)}")
    check("eval_metrics written at 200 & 400", sorted(em.episode.unique()) == [200, 400],
          f"{sorted(em.episode.unique())}")
    check("3 eval scenarios per eval point (3 sizes x 1)",
          (em.groupby("episode").size() == 3).all())
    check("checkpoints saved",
          (out1 / "model" / "ep_400" / "agent_eMBB.pt").exists()
          and (out1 / "model" / "best" / "agent_mMTC.pt").exists()
          and (out1 / "model" / "final" / "agent_URLLC.pt").exists())
    check("config snapshot saved", (out1 / "config.json").exists())
    check("epsilon decayed from 1.0", tm.eps_eMBB.iloc[-1] < 1.0,
          f"{tm.eps_eMBB.iloc[-1]:.3f}")
    check("no NaN returns", tm["return"].notna().all())
    check("buffers received transitions",
          trainer.marl.agents["eMBB"].buffer.__len__() > 0)

    # --------------------------------------- learning through the Trainer ---
    print("\n[2] MARL learning through Trainer: repeated mMTC -> all-central")
    cfg2 = fast_cfg()
    cfg2["rl"]["shared"]["min_buffer_before_learning"] = 100

    def mmtc_sampler(ep):
        # closure needs fresh SliceRequests; built lazily against trainer slices
        return [SliceRequest(ep, trainer2.slices.get("mMTC"))]

    trainer2 = Trainer(cfg2, out_dir=ROOT / "results" / "_smoke_train_learn",
                       mode="marl", scenario_sampler=mmtc_sampler)
    trainer2.train(num_episodes=800)

    # Evaluate the learned mMTC policy greedily on ONE mMTC slice.
    # Do not use trainer2.evaluate() here, because that evaluates the fixed
    # mixed validation set, not the toy repeated-mMTC task.
    state, info = trainer2.env.reset([
        SliceRequest(9999, trainer2.slices.get("mMTC"))
    ])

    greedy_return = 0.0
    greedy_actions = []

    while not trainer2.env.done:
        acting_agent = info["agent_id"]
        agent_state = trainer2.env.observe_for(acting_agent)

        action = trainer2.marl.select_action(
            acting_agent,
            agent_state,
            explore=False,
        )

        state, reward, terminated, truncated, info = trainer2.env.step(action)

        greedy_actions.append(action)
        greedy_return += reward

    check(
        "greedy mMTC actions all central",
        greedy_actions == [2, 2, 2, 2, 2, 2, 2],
        f"{greedy_actions}",
    )

    check(
        "greedy mMTC return = optimum 38",
        abs(greedy_return - 38.0) < 1e-6,
        f"{greedy_return:.2f}",
    )

    # ------------------------------------------------ short monolithic run --
    print("\n[3] Short Monolithic training run (200 episodes)")
    cfg3 = fast_cfg()
    cfg3["rl"]["training"]["eval_every_episodes"] = 100
    trainer3 = Trainer(cfg3, out_dir=ROOT / "results" / "_smoke_train_mono",
                       mode="monolithic")
    trainer3.train(num_episodes=200)

    tm3 = pd.read_csv(ROOT / "results" / "_smoke_train_mono" / "train_metrics.csv")
    check("monolithic train_metrics has 200 rows", len(tm3) == 200)
    check("monolithic checkpoint saved",
          (ROOT / "results" / "_smoke_train_mono" / "model" / "final"
           / "agent_monolithic.pt").exists())
    check("monolithic state dim = 33", trainer3.mono_builder.state_dim == 33)

    # --------------------------------------------------------- determinism --
    print("\n[4] Determinism: two identical 60-episode runs")
    def short_run(tag):
        cfgx = fast_cfg()
        t = Trainer(cfgx, out_dir=ROOT / "results" / f"_smoke_det_{tag}", mode="marl")
        t.train(num_episodes=60)
        return pd.read_csv(ROOT / "results" / f"_smoke_det_{tag}"
                           / "train_metrics.csv")["return"].tolist()

    r1, r2 = short_run("a"), short_run("a")  # same seed -> same stream
    check("identical return sequences", r1 == r2)

    print("\n" + "=" * 72)
    print(f"RESULT: {_s['n'] - _s['bad']}/{_s['n']} checks passed — "
          + ("PASS" if _s["bad"] == 0 else f"FAIL ({_s['bad']})"))
    print("=" * 72)
    return 0 if _s["bad"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())