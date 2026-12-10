"""Turn simulator state into graph-tensor observations (numpy).

Produces, for each agent view, a dict of plain numpy arrays:
    node_x      [N, NODE_FEATURE_DIM]   float32
    edge_index  [2, E]                  int64   (both directions, for SAGE)
    edge_attr   [E, EDGE_FEATURE_DIM]   float32
plus, for the defender view only, ground-truth labels for the aux heads:
    compromise_label [N] int64, attack_edge_label [E] int64

The node set is the FULL fixed topology (stable tensor shape — good for DQN
batching). The attacker view encodes its knowledge purely in node features:
undiscovered nodes are left as all-zero "unknown" rows, and the hidden-truth
slots (suspicion, real compromise, real honeypot) are never populated from
ground truth. test_attacker_view_isolation.py asserts this.
"""
from __future__ import annotations

import numpy as np

from .feature_schema import (
    NODE_FEATURE_DIM, NODE_FEATURE_INDEX as NI,
    EDGE_FEATURE_DIM, EDGE_FEATURE_INDEX as EI,
)
from .topology_spec import Topology

_LEGACY_CFG = None


def _cfg(sim):
    """The backend's EnvConfig (MininetBackend / older sims: legacy defaults)."""
    global _LEGACY_CFG
    cfg = getattr(sim, "cfg", None)
    if cfg is None:
        if _LEGACY_CFG is None:
            from ..env.env_config import LEGACY
            _LEGACY_CFG = LEGACY
        cfg = _LEGACY_CFG
    return cfg

_KIND_SLOT = {
    "core": "kind_core", "ap": "kind_ap", "edge_server": "kind_edge_server",
    "honeypot": "kind_honeypot", "iot": "kind_iot", "attacker": "kind_attacker",
}
_DEV_SLOT = {"phone": "dev_phone", "laptop": "dev_laptop", "watch": "dev_watch",
             "camera": "dev_camera", "car": "dev_car"}


def _edge_kind_slot(ka, kb):
    kinds = {ka, kb}
    if kinds == {"core"}:
        return "e_core_core"
    if "attacker" in kinds:
        return "e_attacker_link"
    if "iot" in kinds and "ap" in kinds:
        return "e_iot_ap"
    if "ap" in kinds and "core" in kinds:
        return "e_ap_switch"
    return "e_host_switch"


def _edge_arrays(topo: Topology, on_path):
    """Build bidirectional edge_index + edge_attr. on_path(u,v)->bool."""
    src, dst, attr = [], [], []
    for (u, v) in topo.edges:
        ku, kv = topo.kind[topo.nodes[u]], topo.kind[topo.nodes[v]]
        row = np.zeros(EDGE_FEATURE_DIM, dtype=np.float32)
        row[EI[_edge_kind_slot(ku, kv)]] = 1.0
        if on_path(u, v):
            row[EI["on_attack_path"]] = 1.0
        for a, b in ((u, v), (v, u)):   # both directions
            src.append(a); dst.append(b); attr.append(row)
    edge_index = np.array([src, dst], dtype=np.int64) if src else np.zeros((2, 0), np.int64)
    edge_attr = np.stack(attr).astype(np.float32) if attr else np.zeros((0, EDGE_FEATURE_DIM), np.float32)
    return edge_index, edge_attr


def _synth_flow(hs):
    """Cheap flow-feature proxy for the abstract sim (defender vantage)."""
    if hs is None:
        return [0.0] * 7
    if hs.flooding:
        return [2.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    base = 0.1 + hs.suspicion
    return [base, base, 0.8, 0.2, 0.2, 1.0, float(min(len(hs.open_ports), 5))]


def build_defender_graph(sim):
    topo = sim.topo
    cfg = _cfg(sim)
    N = topo.n_nodes
    node_x = np.zeros((N, NODE_FEATURE_DIM), dtype=np.float32)
    comp_label = np.zeros(N, dtype=np.int64)
    flow = getattr(sim, "infra_flow", None) or {}

    for name in topo.nodes:
        i = topo.index[name]
        kind = topo.kind[name]
        if kind == "pad":
            continue
        node_x[i, NI[_KIND_SLOT[kind]]] = 1.0
        if i in flow:                              # lateral_traffic (infra nodes)
            node_x[i, NI["lateral_flow"]] = float(flow[i])
        dev = topo.device.get(name)
        if dev in _DEV_SLOT:
            node_x[i, NI[_DEV_SLOT[dev]]] = 1.0
        hs = sim.hosts.get(name)
        if hs is None:
            continue
        node_x[i, NI["is_attackable"]] = 1.0
        node_x[i, NI["discovered"]] = 1.0          # defender sees everything
        node_x[i, NI["scanned"]] = 1.0
        node_x[i, NI["n_open_ports"]] = float(len(hs.open_ports))
        node_x[i, NI["has_vuln_service"]] = 1.0 if hs.vuln_port is not None else 0.0
        # compromise is HIDDEN from the defender's observation: it is the latent
        # state the defender must INFER (the aux-head label below), not an input
        # feature. The defender reasons from suspicion + flow features + topology.
        # node_x[compromised] stays 0.
        node_x[i, NI["is_honeypot_known"]] = 1.0 if (hs.is_honeypot or hs.trap_armed) else 0.0
        node_x[i, NI["rate_limited"]] = 1.0 if hs.rate_limited_port else 0.0
        node_x[i, NI["port_closed_frac"]] = 1.0 if hs.port_closed else 0.0
        node_x[i, NI["suspicion"]] = float(hs.suspicion)
        node_x[i, NI["packet_rate"]:NI["packet_rate"] + 7] = _synth_flow(hs)
        if cfg.procedural and name == sim.crown:
            node_x[i, NI["is_target"]] = 1.0       # the defender knows its own crown
        if cfg.credentials:
            node_x[i, NI["locked"]] = 1.0 if hs.locked else 0.0
            node_x[i, NI["key_holder"]] = 1.0 if hs.key_holder else 0.0
        comp_label[i] = 1 if hs.compromised else 0

    def on_path(u, v):
        hu = sim.hosts.get(topo.nodes[u]); hv = sim.hosts.get(topo.nodes[v])
        return bool((hu and hu.compromised) or (hv and hv.compromised))

    edge_index, edge_attr = _edge_arrays(topo, on_path)
    attack_edge = np.zeros(edge_index.shape[1], dtype=np.int64)
    for e in range(edge_index.shape[1]):
        attack_edge[e] = 1 if on_path(edge_index[0, e], edge_index[1, e]) else 0
    return {"node_x": node_x, "edge_index": edge_index, "edge_attr": edge_attr,
            "compromise_label": comp_label, "attack_edge_label": attack_edge}


def build_attacker_graph(sim):
    topo = sim.topo
    cfg = _cfg(sim)
    N = topo.n_nodes
    node_x = np.zeros((N, NODE_FEATURE_DIM), dtype=np.float32)
    throttled = sim.attacker_ip in sim.rate_limited_ips

    for name in topo.nodes:
        i = topo.index[name]
        kind = topo.kind[name]
        if kind == "pad":
            continue
        if kind == "honeypot" and cfg.hide_honeypot_kind:
            kind = "edge_server"                   # no free honeypot label
        hs = sim.hosts.get(name)
        if cfg.crown_intel:
            # the attacker has the network map (kinds + edges) and target intel
            node_x[i, NI[_KIND_SLOT[kind]]] = 1.0
            if name == sim.crown:
                node_x[i, NI["is_target"]] = 1.0
        # attacker node = its own foothold is always known
        if kind == "attacker":
            node_x[i, NI[_KIND_SLOT[kind]]] = 1.0
            continue
        if hs is None:
            # infrastructure: reveal kind only once it's in the reachable set
            if topo.index[name] in sim.reachable:
                node_x[i, NI[_KIND_SLOT[kind]]] = 1.0
            continue
        if not hs.k_discovered:
            continue                               # unknown blank row
        node_x[i, NI[_KIND_SLOT[kind]]] = 1.0
        dev = topo.device.get(name)
        if dev in _DEV_SLOT:
            node_x[i, NI[_DEV_SLOT[dev]]] = 1.0
        node_x[i, NI["is_attackable"]] = 1.0
        node_x[i, NI["discovered"]] = 1.0
        node_x[i, NI["scanned"]] = 1.0 if hs.k_scanned else 0.0
        node_x[i, NI["n_open_ports"]] = float(len(hs.open_ports)) if hs.k_scanned else 0.0
        node_x[i, NI["has_vuln_service"]] = 1.0 if hs.k_vuln_known else 0.0
        node_x[i, NI["compromised"]] = 1.0 if hs.k_owned else 0.0        # own knowledge
        node_x[i, NI["is_honeypot_known"]] = 1.0 if hs.k_trap_known else 0.0
        node_x[i, NI["rate_limited"]] = 1.0 if (throttled and hs.attacker_touched) else 0.0
        node_x[i, NI["port_closed_frac"]] = 1.0 if (hs.port_closed and hs.k_scanned) else 0.0
        if cfg.credentials:
            node_x[i, NI["locked"]] = 1.0 if hs.k_locked_known else 0.0
            node_x[i, NI["key_holder"]] = 1.0 if hs.k_key_known else 0.0
        # suspicion: HIDDEN from attacker -> stays 0
        # flow features: attacker has no detection vantage -> stays 0

    def on_path(u, v):
        return bool(u in sim.reachable and v in sim.reachable)

    edge_index, edge_attr = _edge_arrays(topo, on_path)
    return {"node_x": node_x, "edge_index": edge_index, "edge_attr": edge_attr}
