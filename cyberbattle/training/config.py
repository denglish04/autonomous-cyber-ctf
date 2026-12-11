"""Run configuration. Defaults are the poster's locked hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..env.env_config import EnvConfig, LEGACY
from .dqn import DQNConfig


@dataclass
class RunConfig:
    encoder: str = "gnn"              # default for BOTH agents (see gnn/encoder.ENCODERS)
    attacker_encoder: str | None = None   # override for the attacker (2x2 matchups)
    defender_encoder: str | None = None   # override for the defender + its detector
    seed: int = 0
    total_steps: int = 50_000         # 50k environment steps (poster spec)
    max_steps: int = 200              # steps per episode (env.max_steps overrides)
    eval_every: int = 5_000
    eval_episodes: int = 30
    # FIXED eval map set, disjoint from training seeds: every eval of every run
    # plays the same maps, so curves differ by policy, not by which maps were drawn
    eval_seed: int = 10_000_000
    winrate_window: int = 50          # rolling train-time attacker-win window
    aux_detection: bool = True        # train+report the defender compromise head
    aux_lr: float = 1e-3
    aux_batch: int = 128
    det_every: int = 1                # env steps per detector update (--det-every)
    # 'learn' = self-play; 'passive' = the defender always NOOPs and does not learn
    # (diagnostic: can the attacker learn to win at all?). The detector still trains.
    opponent: str = "learn"
    device: str = "cpu"
    env: EnvConfig = field(default_factory=lambda: LEGACY)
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


# Headline 2x2: attacker x defender encoder. mrk_4 uses the deep GNN — the 2-layer
# mean GNN of mrk_3 cannot carry a signal across a multi-switch path (6+ hops).
CONDITIONS = ("mlp-mlp", "gnn_deep-gnn_deep", "mlp-gnn_deep", "gnn_deep-mlp")
# Encoder ladder (same encoder on both agents): positional vs relational information.
LADDER = ("mlp", "mlp_id", "mlp_flat", "gnn", "gnn_deep")
SEEDS = tuple(range(5))           # mrk_4 decision: 5 seeds per condition
