#!/usr/bin/env python
"""Train the SlicePilot disaggregated MARL scheduler.

  python scripts/train_marl.py --episodes 50000 --out results/marl_full
  python scripts/train_marl.py --episodes 500 --eval-every 100 --out results/marl_quick
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training import Trainer
from src.utils.config import load_all_configs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=None,
                    help="default: rl.shared.num_episodes (paper: 50,000)")
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--out", type=str, default="results/marl_full")
    args = ap.parse_args()

    cfg = load_all_configs()
    if args.eval_every:
        cfg["rl"]["training"]["eval_every_episodes"] = args.eval_every

    Trainer(cfg, out_dir=ROOT / args.out, mode="marl").train(args.episodes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())