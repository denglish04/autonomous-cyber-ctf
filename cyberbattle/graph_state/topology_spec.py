"""Canonical node/edge set for the cyber-battle graph.

Single source of truth = the poster topology in
``mininet_env/poster_top/topology_iot_sdn.py``. We import its spec dicts
directly (that module keeps all Mininet imports *inside* functions, so importing
the dicts works on any machine, no Mininet required) and flatten them into an
ordered node list, an undirected edge list, and a few role lookups used by the
graph builders and the simulator.

Node kinds
----------
core          OpenFlow core switch      (infrastructure, not attackable)
ap            wireless access point     (infrastructure, not attackable)
edge_server   edge compute server       (attackable; one is the crown jewel)
honeypot      decoy host                (attackable; stepping here = trap hit)
iot           IoT device                (attackable; typical pivot targets)
attacker      the attacker foothold     (not a target)

Only ``edge_server``, ``honeypot`` and ``iot`` nodes are *attackable targets*
(the action heads score over these). Switches / APs still appear in the graph so
the GNN has real relational structure (attack paths) to reason over.
"""
from __future__ import annotations

import importlib.util
import os
from functools import lru_cache

_POSTER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "mininet_env", "poster_top", "topology_iot_sdn.py",
)

ATTACKABLE_KINDS = ("edge_server", "honeypot", "iot")
INFRA_KINDS = ("core", "ap")


@lru_cache(maxsize=1)
def _spec():
    """Load the spec dicts from topology_iot_sdn.py by file path."""
    spec = importlib.util.spec_from_file_location("_poster_topo", _POSTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BaseTopology:
    """Shared surface of every topology (fixed poster graph or a procedural one).

    Subclasses fill nodes/index/kind/edges/attackable/... and call _finalize(),
    which precomputes neighbour lists in edge order (same iteration order the
    original O(E) neighbors() scan produced, so BFS results are unchanged)."""

    attacker_name = "atk"

    def _finalize(self):
        self._nbrs = {i: [] for i in range(len(self.nodes))}
        for u, v in self.edges:
            self._nbrs[u].append(v)
            self._nbrs[v].append(u)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_targets(self) -> int:
        return len(self.attackable)

    def neighbors(self, node_id: int):
        return self._nbrs.get(node_id, ())

    def adjacency(self):
        """[N, N] float32 0/1 adjacency with self-loops on real (non-pad) nodes."""
        import numpy as np
        N = self.n_nodes
        A = np.zeros((N, N), dtype=np.float32)
        for i, n in enumerate(self.nodes):
            if self.kind.get(n) != "pad":
                A[i, i] = 1.0
        for u, v in self.edges:
            A[u, v] = A[v, u] = 1.0
        return A


class Topology(BaseTopology):
    """Flattened, ordered view of the poster topology.

    Attributes
    ----------
    nodes        : list[str]              ordered node names (stable index = node id)
    index        : dict[str, int]         name -> node id
    kind         : dict[str, str]         name -> node kind
    edges        : list[tuple[int, int]]  undirected (u, v) node-id pairs, deduped
    attackable   : list[str]              names of attackable-target nodes
    ip           : dict[str, str]         name -> IP (for hosts that have one)
    entry        : str                    attacker's entry node (ap or edge switch)
    """

    def __init__(self, attacker_entry: str = "ap"):
        m = _spec()
        core = dict(m.CORE)                       # {s1:1,...}
        aps = dict(m.APS)                         # {ap1:(core, dpid),...}
        edge = dict(m.EDGE_SERVERS)               # {es1:(core, ip),...}
        hp = dict(m.HONEYPOTS)                    # {hp1:(core, ip),...}
        iot = list(m.IOT)                         # [(name, ap, kind_str),...]
        atk = dict(m.ATTACKER)

        self.kind = {}
        self.ip = {}
        order = []

        for s in core:
            order.append(s); self.kind[s] = "core"
        for a in aps:
            order.append(a); self.kind[a] = "ap"
        for n, (_c, ip) in edge.items():
            order.append(n); self.kind[n] = "edge_server"; self.ip[n] = ip
        for n, (_c, ip) in hp.items():
            order.append(n); self.kind[n] = "honeypot"; self.ip[n] = ip
        for i, (n, _ap, _dev) in enumerate(iot, 1):
            order.append(n); self.kind[n] = "iot"; self.ip[n] = f"10.0.1.{i}"
        order.append(atk["name"]); self.kind[atk["name"]] = "attacker"
        self.ip[atk["name"]] = atk["ip"]
        self.attacker_name = atk["name"]

        self.nodes = order
        self.index = {n: i for i, n in enumerate(order)}

        # IoT device kind string (phone/laptop/watch/camera/car) for features.
        self.device = {n: dev for (n, _ap, dev) in iot}

        # ---- undirected edges (physical links) ----
        e = set()

        def link(u, v):
            iu, iv = self.index[u], self.index[v]
            e.add((min(iu, iv), max(iu, iv)))

        for a, b in m.CORE_LINKS:
            link(a, b)
        for n, (c, _ip) in {**edge, **hp}.items():
            link(n, c)
        for a, (c, _dpid) in aps.items():
            link(a, c)
        for (n, ap, _dev) in iot:
            link(n, ap)
        self.entry = atk["entry"][attacker_entry]
        link(atk["name"], self.entry)

        self.edges = sorted(e)
        self.attackable = [n for n in order if self.kind[n] in ATTACKABLE_KINDS]
        self.attackable_index = {n: i for i, n in enumerate(self.attackable)}
        self._finalize()


DEVICE_KINDS = ("phone", "laptop", "watch", "camera", "car", "")  # "" = non-iot
NODE_KINDS = ("core", "ap", "edge_server", "honeypot", "iot", "attacker")


if __name__ == "__main__":  # quick self-test
    t = Topology()
    print(f"{t.n_nodes} nodes, {len(t.edges)} edges, {t.n_targets} attackable targets")
    print("attackable:", t.attackable)
    print("entry:", t.entry)
