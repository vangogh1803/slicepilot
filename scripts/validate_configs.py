#!/usr/bin/env python
"""Phase-1 gate: prove the configuration files encode the paper correctly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import (load_all_configs, validate_configs,   # noqa: E402
                              summarize_assumptions)


def main() -> int:
    cfg = load_all_configs()
    report = validate_configs(cfg)
    print(report.render())

    assumptions = summarize_assumptions(cfg)
    print(f"\nDeclared implementation assumptions in configs: {len(assumptions)}")
    for path, key, _note in assumptions:
        print(f"  - {path}.{key}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())