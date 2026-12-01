"""Two-agent cyber-battle environment.

A thin, self-contained ParallelEnv-style wrapper (we do not hard-depend on
PettingZoo; if it is importable a PettingZoo-compatible adapter can wrap this,
but the self-play loop and DQN talk to this native interface). The same class
drives either backend — ``SimBackend`` (fast, default) or ``MininetBackend``
(real) — because both expose the identical ``reset/step/*_valid`` surface and
their state is read by the same graph builders.

Interface
---------
obs = env.reset(seed)
obs, rewards, done, info = env.step({"attacker": a_id, "defender": d_id})

where obs = {
  "attacker": {node_x, edge_index, edge_attr},            # attacker graph view
  "defender": {node_x, edge_index, edge_attr, *labels},   # defender graph view
  "attacker_mask": 1-D bool over flat attacker actions,
  "defender_mask": 1-D bool over flat defender actions,
}
rewards = {"attacker": float, "defender": float}
"""
from __future__ import annotations

from ..graph_state.feature_schema import (
    split_action, N_ATTACKER_ACTION_TYPES, N_DEFENDER_ACTION_TYPES,
)
from ..graph_state.graph_build import build_attacker_graph, build_defender_graph
from .action_masking import flatten_mask
from .sim_backend import SimBackend

AGENTS = ("attacker", "defender")


class CyberBattleEnv:
    def __init__(self, backend=None, max_steps: int = 200):
        self.backend = backend or SimBackend(max_steps=max_steps)
        self.topo = self.backend.topo
        self.n_targets = self.topo.n_targets
        self.attacker_action_dim = N_ATTACKER_ACTION_TYPES * self.n_targets
        self.defender_action_dim = N_DEFENDER_ACTION_TYPES * self.n_targets

    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None):
        self.backend.reset(seed)
        return self._obs()

    def step(self, actions: dict):
        a_id = int(actions["attacker"])
        d_id = int(actions["defender"])
        at, atar = split_action(a_id, self.n_targets)
        dt, dtar = split_action(d_id, self.n_targets)
        r_atk, r_def, done, info = self.backend.step(at, atar, dt, dtar)
        obs = self._obs()
        return obs, {"attacker": r_atk, "defender": r_def}, done, info

    # ------------------------------------------------------------------ #
    def _obs(self):
        return {
            "attacker": build_attacker_graph(self.backend),
            "defender": build_defender_graph(self.backend),
            "attacker_mask": flatten_mask(self.backend.attacker_valid()),
            "defender_mask": flatten_mask(self.backend.defender_valid()),
        }

    # ------------------------------------------------------------------ #
    @property
    def action_dims(self):
        return {"attacker": self.attacker_action_dim,
                "defender": self.defender_action_dim}
