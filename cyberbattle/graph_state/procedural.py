"""Procedural topologies: a fresh SDN/IoT network every episode.

Same node kinds and wiring rules as the poster topology (core switches, edge
servers + honeypots on cores, access points on cores, IoT on APs, an attacker on
one AP), but the core switches form a random TREE and every count is drawn from
the EnvConfig ranges. Branching cores matter: at a branch, the hosts on each side
look identical by their own features, and only the graph says which way the crown
is.

Every episode is embedded in a fixed PADDED layout so tensors keep one shape:
  slots [0, t_max)        attackable hosts (es / hp / iot) in random order, then pads
  slots [t_max, n_max)    cores / APs / attacker in random order, then pads
Slot order is reshuffled every episode, so a slot index carries no information
(a flat or node-ID model cannot memorise "slot 7 is the crown").
"""
from __future__ import annotations

from collections import deque

from .topology_spec import BaseTopology

DEVICES = ("phone", "laptop", "watch", "camera", "car")


def _rint(rng, lo_hi):
    lo, hi = lo_hi
    return int(rng.integers(lo, hi + 1))


def _bfs(adj, src):
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


class ProceduralTopology(BaseTopology):
    """One random network, embedded in an (n_max, t_max) padded layout.

    Extra attributes beyond BaseTopology:
      crown        name of the crown-jewel edge server
      subnet       host name -> its core switch name (credential scope)
      core_of      alias of subnet for any non-core node (aps too)
    """

    def __init__(self, rng, cfg, n_max=None, t_max=None):
        dn, dt = cfg.max_sizes()
        n_max = n_max or dn
        t_max = t_max or dt

        # ---- 1. core tree ----
        n_core = _rint(rng, cfg.n_core)
        cores = [f"c{i}" for i in range(n_core)]
        core_edges = [(cores[i], cores[int(rng.integers(0, i))]) for i in range(1, n_core)]
        cadj = {c: [] for c in cores}
        for a, b in core_edges:
            cadj[a].append(b); cadj[b].append(a)

        # ---- 2. APs + IoT ----
        aps, ap_core = [], {}
        for c in cores:
            for _ in range(_rint(rng, cfg.aps_per_core)):
                name = f"ap{len(aps)}"
                aps.append(name); ap_core[name] = c
        iot, iot_ap, device = [], {}, {}
        for a in aps:
            for _ in range(_rint(rng, cfg.iot_per_ap)):
                name = f"iot{len(iot)}"
                iot.append(name); iot_ap[name] = a
                device[name] = DEVICES[int(rng.integers(0, len(DEVICES)))]

        # ---- 3. entry + crown core ----
        entry = aps[int(rng.integers(0, len(aps)))]
        entry_core = ap_core[entry]
        cdist = _bfs(cadj, entry_core)
        far = [c for c in cores if cdist[c] >= cfg.min_crown_core_dist]
        if not far:
            best = max(cdist.values())
            far = [c for c in cores if cdist[c] == best]
        crown_core = far[int(rng.integers(0, len(far)))]

        # ---- 4. edge servers (crown core gets 2 so a key holder always exists) ----
        es, es_core = [], {}
        for c in cores:
            k = 2 if c == crown_core else _rint(rng, cfg.es_per_core)
            for _ in range(k):
                name = f"es{len(es)}"
                es.append(name); es_core[name] = c
        crown_cands = [e for e in es if es_core[e] == crown_core]
        self.crown = crown_cands[int(rng.integers(0, len(crown_cands)))]

        # ---- 5. honeypots on random cores ----
        hp, hp_core = [], {}
        for _ in range(_rint(rng, cfg.n_honeypots)):
            name = f"hp{len(hp)}"
            hp.append(name); hp_core[name] = cores[int(rng.integers(0, n_core))]

        # ---- 6. padded, shuffled slot layout ----
        targets = es + hp + iot
        others = cores + aps + [self.attacker_name]
        if len(targets) > t_max or len(others) > n_max - t_max:
            raise ValueError(f"topology ({len(targets)} targets, {len(others)} infra) "
                             f"does not fit layout n_max={n_max}, t_max={t_max}")
        tperm = [targets[i] for i in rng.permutation(len(targets))]
        operm = [others[i] for i in rng.permutation(len(others))]
        n_tpad = t_max - len(tperm)
        n_opad = (n_max - t_max) - len(operm)
        nodes = (tperm + [f"pad{i}" for i in range(n_tpad)]
                 + operm + [f"pad{n_tpad + i}" for i in range(n_opad)])
        self.nodes = nodes
        self.index = {n: i for i, n in enumerate(nodes)}

        self.kind = {}
        for n in nodes:
            if n.startswith("pad"):
                self.kind[n] = "pad"
        for c in cores:
            self.kind[c] = "core"
        for a in aps:
            self.kind[a] = "ap"
        for e in es:
            self.kind[e] = "edge_server"
        for h in hp:
            self.kind[h] = "honeypot"
        for d in iot:
            self.kind[d] = "iot"
        self.kind[self.attacker_name] = "attacker"
        self.device = device

        self.ip = {self.attacker_name: "10.0.9.1"}
        for i, n in enumerate(es + hp):
            self.ip[n] = f"10.0.0.{i + 1}"
        for i, n in enumerate(iot):
            self.ip[n] = f"10.0.1.{i + 1}"

        # ---- 7. edges ----
        e = set()

        def link(u, v):
            iu, iv = self.index[u], self.index[v]
            e.add((min(iu, iv), max(iu, iv)))

        for a, b in core_edges:
            link(a, b)
        for n, c in {**es_core, **hp_core}.items():
            link(n, c)
        for a, c in ap_core.items():
            link(a, c)
        for d, a in iot_ap.items():
            link(d, a)
        link(self.attacker_name, entry)
        self.edges = sorted(e)
        self.entry = entry

        # attackable = the first t_max slots (pads included: they are never valid)
        self.attackable = nodes[:t_max]
        self.attackable_index = {n: i for i, n in enumerate(self.attackable)}

        # credential scope: every host's core switch
        self.subnet = {**es_core, **hp_core}
        for d, a in iot_ap.items():
            self.subnet[d] = ap_core[a]
        self.n_real = len(targets) + len(others)
        self._finalize()


class PaddedLayout:
    """What the networks need to know about a procedural env: fixed slot counts.
    Target slots are the first t_max node slots (see ProceduralTopology)."""

    procedural = True

    def __init__(self, n_max, t_max):
        self.nodes = [f"slot{i}" for i in range(n_max)]
        self.index = {n: i for i, n in enumerate(self.nodes)}
        self.attackable = self.nodes[:t_max]
        self.edges = []            # adjacency arrives per sample

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_targets(self):
        return len(self.attackable)
