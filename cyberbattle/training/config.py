"""Run configuration. Defaults are the poster's locked hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass, field

from .dqn import DQNConfig


@dataclass
class RunConfig:
    encoder: str = "gnn"              # "gnn" | "mlp"  (default for BOTH agents)
    attacker_encoder: str | None = None   # override for the attacker (2x2 matchups)
    defender_encoder: str | None = None   # override for the defender + its detector
    seed: int = 0
    total_steps: int = 50_000         # 50k environment steps (poster spec)
    max_steps: int = 200              # steps per episode
    eval_every: int = 5_000
    eval_episodes: int = 30
    winrate_window: int = 50          # rolling train-time attacker-win window
    aux_detection: bool = True        # train+report the defender compromise head
    aux_lr: float = 1e-3
    aux_batch: int = 128
    device: str = "cpu"
    dqn: DQNConfig = field(default_factory=DQNConfig)

    @property
    def atk_enc(self) -> str:
        return self.attacker_encoder or self.encoder

    @property
    def def_enc(self) -> str:
        return self.defender_encoder or self.encoder

    @property
    def label(self) -> str:
        """'gnn' / 'mlp' when both agents match, else '<attacker>-<defender>'."""
        a, d = self.atk_enc, self.def_enc
        return a if a == d else f"{a}-{d}"


# Experiment matrix: attacker x defender encoder matchups (<atk>-<def>) x seeds.
CONDITIONS = ("mlp-mlp", "gnn-gnn", "mlp-gnn", "gnn-mlp")
SEEDS = (0, 1, 2, 3, 4)
