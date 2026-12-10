#!/usr/bin/env python3
"""Convenience wrapper. Prefer: python -m cyberbattle.eval.metrics ...

Aggregates logs/history_*.json into logs/summary.json and
logs/figures/learning_curves.png (attacker win-rate + detection P/R, GNN vs MLP,
mean +/- std across seeds)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cyberbattle.eval.metrics import main  # noqa: E402

if __name__ == "__main__":
    main()
