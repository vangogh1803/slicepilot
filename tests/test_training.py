import pandas as pd
import pytest
from copy import deepcopy

from src.models import SliceRequest
from src.training import CSVLogger, Trainer


@pytest.fixture()
def fast_cfg(cfg_copy):
    cfg_copy["rl"]["shared"]["min_buffer_before_learning"] = 100
    cfg_copy["rl"]["checkpointing"]["save_every_episodes"] = 200
    cfg_copy["rl"]["training"]["eval_every_episodes"] = 100
    cfg_copy["rl"]["training"]["eval_scenarios_per_size"] = 1
    cfg_copy["rl"]["training"]["print_every_episodes"] = 10**9
    return cfg_copy


def test_csv_logger(tmp_path):
    p = tmp_path / "log.csv"
    with CSVLogger(p, ["a", "b"]) as log:
        log.log({"a": 1, "b": 2.5})
        log.log({"a": 3, "b": 4.5})
    df = pd.read_csv(p)
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_marl_trainer_artifacts(fast_cfg, tmp_path):
    t = Trainer(fast_cfg, out_dir=tmp_path / "marl", mode="marl")
    t.train(num_episodes=120)

    tm = pd.read_csv(tmp_path / "marl" / "train_metrics.csv")
    assert len(tm) == 120
    assert (tmp_path / "marl" / "eval_metrics.csv").exists()
    assert (tmp_path / "marl" / "config.json").exists()
    assert (tmp_path / "marl" / "model" / "final" / "agent_eMBB.pt").exists()
    assert (tmp_path / "marl" / "model" / "best" / "agent_mMTC.pt").exists()


def test_monolithic_trainer_artifacts(fast_cfg, tmp_path):
    t = Trainer(fast_cfg, out_dir=tmp_path / "mono", mode="monolithic")
    t.train(num_episodes=60)
    assert (tmp_path / "mono" / "model" / "final" / "agent_monolithic.pt").exists()
    assert t.mono_builder.state_dim == 33


def test_trainer_determinism(fast_cfg, tmp_path):
    for tag in ("x", "y"):
        t = Trainer(fast_cfg, out_dir=tmp_path / tag, mode="marl")
        t.train(num_episodes=40)
    a = pd.read_csv(tmp_path / "x" / "train_metrics.csv")["return"]
    b = pd.read_csv(tmp_path / "y" / "train_metrics.csv")["return"]
    assert a.tolist() == b.tolist()


def test_trainer_learns_repeated_mmtc(fast_cfg, tmp_path):
    fast_cfg["rl"]["shared"]["min_buffer_before_learning"] = 100

    def sampler(ep):
        return [SliceRequest(ep, trainer.slices.get("mMTC"))]

    trainer = Trainer(
        fast_cfg,
        out_dir=tmp_path / "learn",
        mode="marl",
        scenario_sampler=sampler,
    )

    trainer.train(num_episodes=800)

    # Evaluate the learned mMTC agent greedily on one mMTC slice.
    state, info = trainer.env.reset([
        SliceRequest(9999, trainer.slices.get("mMTC"))
    ])

    greedy_return = 0.0
    greedy_actions = []

    while not trainer.env.done:
        acting_agent = info["agent_id"]
        agent_state = trainer.env.observe_for(acting_agent)

        action = trainer.marl.select_action(
            acting_agent,
            agent_state,
            explore=False,
        )

        state, reward, terminated, truncated, info = trainer.env.step(action)

        greedy_actions.append(action)
        greedy_return += reward

    assert greedy_actions == [2, 2, 2, 2, 2, 2, 2]
    assert abs(greedy_return - 38.0) < 1e-6