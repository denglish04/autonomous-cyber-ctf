"""Run configuration. Defaults are the poster's locked hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass, field

from .dqn import DQNConfig


@dataclass
class RunConfig:
    encoder: str = "gnn"              # "gnn" | "mlp"  (swapped on BOTH agents)
    seed: int = 0
    total_steps: int = 200_000        # 200k environment steps (poster 50k superseded)
    max_steps: int = 200              # steps per episode
    eval_every: int = 5_000
    eval_episodes: int = 30
    winrate_window: int = 50          # rolling train-time attacker-win window
    aux_detection: bool = True        # train+report the defender compromise head
    aux_lr: float = 1e-3
    aux_batch: int = 128
    device: str = "cpu"
    dqn: DQNConfig = field(default_factory=DQNConfig)


# The poster experiment matrix: 2 conditions x 5 seeds.
CONDITIONS = ("gnn", "mlp")
SEEDS = (0, 1, 2, 3, 4)
