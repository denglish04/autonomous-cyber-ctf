"""Scripted policies for the env DESIGN CHECK (nothing is trained against these).

Question: does this env reward relational reasoning? Each role gets two scripted
policies that see exactly what the learning agent sees (its node_x view, the
adjacency, the action mask):

  local       scores every action from the TARGET NODE'S OWN ROW only — the best
              a per-node model (the "mlp" encoder) can possibly represent;
  relational  also reads other nodes through the adjacency (distance to the
              crown, which key shares the crown's subnet, lateral flow on uplinks).

If relational >> local, the env rewards message passing; if they tie, a GNN has
nothing to gain no matter how well it trains. Both policies break ties at random
and take a random useful action with probability `explore`, so a local policy
cannot get stuck repeating the same failed action forever.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..graph_state.feature_schema import (
    NODE_FEATURE_INDEX as NI, NODE_FEATURE_DIM, AttackerAction as AA, DefenderAction as DA,
)

NEG = -1e9


def _full(x):
    """Pad a legacy (28-column) view to the full schema so every slot exists."""
    if x.shape[1] >= NODE_FEATURE_DIM:
        return x
    out = np.zeros((x.shape[0], NODE_FEATURE_DIM), dtype=x.dtype)
    out[:, :x.shape[1]] = x
    return out


def _bfs(adj, src):
    N = adj.shape[0]
    dist = np.full(N, np.inf)
    dist[src] = 0
    q = deque([src])
    nbrs = [np.flatnonzero(adj[i]) for i in range(N)]
    while q:
        u = q.popleft()
        for v in nbrs[u]:
            if dist[v] == np.inf:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _pick(scores, mask, rng, explore):
    """Argmax over valid actions with random tie-break; with prob `explore`, a
    random valid action whose score is above NOOP-level (a 'useful' action)."""
    s = np.where(mask, scores, NEG)
    useful = np.flatnonzero(s > 0)
    if useful.size and rng.random() < explore:
        return int(rng.choice(useful))
    best = s.max()
    return int(rng.choice(np.flatnonzero(s >= best - 1e-9)))


def _host_core(adj, x, i):
    """Core switch a host hangs off (es/hp: its neighbour core; iot: via its AP)."""
    for j in np.flatnonzero(adj[i]):
        if j == i:
            continue
        if x[j, NI["kind_core"]] > 0:
            return int(j)
        if x[j, NI["kind_ap"]] > 0:
            for k in np.flatnonzero(adj[j]):
                if k != j and x[k, NI["kind_core"]] > 0:
                    return int(k)
    return -1


class _Base:
    """`target_ids[t]` = node row of target slot t (the layout's attackable ids:
    the first T rows in a procedural env, scattered in the legacy poster graph)."""

    def __init__(self, target_ids, seed=0, explore=0.1):
        self.tid = np.asarray(target_ids, dtype=int)
        self.T = len(self.tid)
        self.rng = np.random.default_rng(seed)
        self.explore = explore

    def _scores(self, n_types):
        s = np.full((n_types, self.T), 0.0)
        return s


# --------------------------------------------------------------------------- #
# Attacker
# --------------------------------------------------------------------------- #
class LocalAttacker(_Base):
    """Per-node rules: avoid honeypot tells, prefer the target, then key holders,
    then edge servers, then IoT. Never looks at another node."""

    def act(self, x, mask, adj=None):
        x = _full(x)
        s = self._scores(len(AA))
        for t, i in enumerate(self.tid):
            r = x[i]
            honeypot = r[NI["is_honeypot_known"]] > 0 or r[NI["n_open_ports"]] >= 4 \
                or r[NI["kind_honeypot"]] > 0
            es = r[NI["kind_edge_server"]] > 0
            tgt = r[NI["is_target"]] > 0
            # exploit
            if not honeypot and r[NI["has_vuln_service"]] > 0 and r[NI["compromised"]] == 0:
                # a locked target goes after the key holders: a per-node policy
                # cannot tell whether its lock is open, so it tries keys first
                locked = r[NI["locked"]] > 0
                s[AA.EXPLOIT, t] = (50 if locked else 100) if tgt \
                    else 60 if r[NI["key_holder"]] > 0 else 40 if es else 20
            # scan
            if r[NI["scanned"]] == 0:
                s[AA.SCAN, t] = 95 if tgt else 35 if es else 15
        s[AA.NOOP, 0] = 0.0
        return _pick(s.reshape(-1), mask, self.rng, self.explore)


class RelationalAttacker(_Base):
    """Uses the graph: go toward the crown (BFS distance), grab only the key that
    shares the crown's core, and don't hit the locked crown before holding it."""

    def act(self, x, mask, adj):
        x = _full(x)
        s = self._scores(len(AA))
        tgt_idx = np.flatnonzero(x[:, NI["is_target"]] > 0)
        crown = int(tgt_idx[0]) if tgt_idx.size else -1
        dist = _bfs(adj, crown) if crown >= 0 else np.zeros(x.shape[0])
        crown_core = _host_core(adj, x, crown) if crown >= 0 else -1
        same_sub = {i: crown_core >= 0 and _host_core(adj, x, i) == crown_core
                    for i in self.tid}
        key_held = any(x[i, NI["key_holder"]] > 0 and x[i, NI["compromised"]] > 0
                       and same_sub[i] for i in self.tid)
        for t, i in enumerate(self.tid):
            r = x[i]
            honeypot = r[NI["is_honeypot_known"]] > 0 or r[NI["n_open_ports"]] >= 4 \
                or r[NI["kind_honeypot"]] > 0
            d = dist[i] if np.isfinite(dist[i]) else 99
            if not honeypot and r[NI["has_vuln_service"]] > 0 and r[NI["compromised"]] == 0:
                if i == crown:
                    s[AA.EXPLOIT, t] = 100 if (r[NI["locked"]] == 0 or key_held) else 1
                elif r[NI["key_holder"]] > 0 and same_sub[i]:
                    s[AA.EXPLOIT, t] = 90
                else:
                    s[AA.EXPLOIT, t] = max(1.0, 50 - 5 * d)
            if r[NI["scanned"]] == 0:
                s[AA.SCAN, t] = 95 if i == crown else max(1.0, 45 - 5 * d)
        s[AA.NOOP, 0] = 0.0
        return _pick(s.reshape(-1), mask, self.rng, self.explore)


# --------------------------------------------------------------------------- #
# Defender
# --------------------------------------------------------------------------- #
SUSP_T = 0.3


class LocalDefender(_Base):
    """Block the most suspicious host (own suspicion only)."""

    def act(self, x, mask, adj=None):
        x = _full(x)
        s = self._scores(len(DA))
        for t, i in enumerate(self.tid):
            sus = x[i, NI["suspicion"]]
            if sus >= SUSP_T:
                s[DA.BLOCK_REQUEST, t] = 10 + 10 * sus
        s[DA.NOOP, 0] = 0.0
        return _pick(s.reshape(-1), mask, self.rng, 0.0)


class RelationalDefender(_Base):
    """Block a suspicious host only if its uplink switch/AP carries east-west
    (lateral) flow — corroboration that lives on a neighbour."""

    def act(self, x, mask, adj):
        x = _full(x)
        s = self._scores(len(DA))
        flow = x[:, NI["lateral_flow"]]
        for t, i in enumerate(self.tid):
            sus = x[i, NI["suspicion"]]
            if sus < SUSP_T:
                continue
            nb = [j for j in np.flatnonzero(adj[i]) if j != i]
            up = max((flow[j] for j in nb), default=0.0)
            if up > 0:
                s[DA.BLOCK_REQUEST, t] = 10 + 10 * sus + 5 * up
        s[DA.NOOP, 0] = 0.0
        return _pick(s.reshape(-1), mask, self.rng, 0.0)


class Passive:
    """Always NOOP (flat id of NOOP at target 0)."""

    def __init__(self, n_types, n_targets):
        self.noop = int(n_types - 1) * n_targets   # NOOP is the last action type

    def act(self, x, mask, adj=None):
        return self.noop


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, x, mask, adj=None):
        return int(self.rng.choice(np.flatnonzero(mask)))
