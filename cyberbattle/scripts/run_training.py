#!/usr/bin/env python3
"""Convenience wrapper. Prefer: python -m cyberbattle.training.train_loop ...

Examples
  # validate the whole pipeline fast (2k steps, gnn+mlp, 1 seed):
  python -m cyberbattle.training.train_loop --smoke
  # full poster matrix (2 conditions x 5 seeds x 50k steps):
  python -m cyberbattle.training.train_loop
  # one cell:
  python -m cyberbattle.training.train_loop --conditions gnn --seeds 0 --steps 50000
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cyberbattle.training.train_loop import main  # noqa: E402

if __name__ == "__main__":
    main()
