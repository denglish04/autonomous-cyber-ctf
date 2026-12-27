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
  "adj": [N, N] float32 0/1 adjacency with self-loops on real nodes. Fixed for the
         legacy env; a new graph every episode in a procedural env. Both agents
         see the same map (crown_intel gives the attacker the map explicitly; the
         adjacency is static structure, not hidden state).
}

node_x is sliced to `env.node_dim` columns (28 for the legacy env, so its
observations are byte-identical to mrk_3's).
rewards = {"attacker": float, "defender": float}
"""
from __future__ import annotations

import numpy as np

from ..graph_state.feature_schema import (
    split_action, N_ATTACKER_ACTION_TYPES, N_DEFENDER_ACTION_TYPES,
    NODE_FEATURE_DIM, LEGACY_NODE_FEATURE_DIM,
)
from ..graph_state.graph_build import build_attacker_graph, build_defender_graph
from .action_masking import flatten_mask
from .sim_backend import SimBackend

AGENTS = ("attacker", "defender")


class CyberBattleEnv:
    def __init__(self, backend=None, max_steps: int = 200, cfg=None):
        self.backend = backend or SimBackend(max_steps=max_steps, cfg=cfg)
        self.cfg = getattr(self.backend, "cfg", None)
        self.procedural = bool(self.cfg is not None and self.cfg.procedural)
        # `topo` = the fixed shape the networks are built for (the poster topology
        # in the legacy env; a padded slot layout in a procedural one)
        self.topo = getattr(self.backend, "layout", self.backend.topo)
        self.layout = self.topo
        self.node_dim = NODE_FEATURE_DIM if self.procedural else LEGACY_NODE_FEATURE_DIM
        self.n_targets = self.topo.n_targets
        self._adj = None
        self.attacker_action_dim = N_ATTACKER_ACTION_TYPES * self.n_targets
        self.defender_action_dim = N_DEFENDER_ACTION_TYPES * self.n_targets

    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None):
        self.backend.reset(seed)
        self._adj = self.backend.topo.adjacency()   # static within an episode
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
        ag = build_attacker_graph(self.backend)
        dg = build_defender_graph(self.backend)
        if self.node_dim != ag["node_x"].shape[1]:
            ag["node_x"] = np.ascontiguousarray(ag["node_x"][:, :self.node_dim])
            dg["node_x"] = np.ascontiguousarray(dg["node_x"][:, :self.node_dim])
        if self._adj is None:
            self._adj = self.backend.topo.adjacency()
        return {
            "attacker": ag,
            "defender": dg,
            "attacker_mask": flatten_mask(self.backend.attacker_valid()),
            "defender_mask": flatten_mask(self.backend.defender_valid()),
            "adj": self._adj,
        }

    # ------------------------------------------------------------------ #
    @property
    def action_dims(self):
        return {"attacker": self.attacker_action_dim,
                "defender": self.defender_action_dim}
