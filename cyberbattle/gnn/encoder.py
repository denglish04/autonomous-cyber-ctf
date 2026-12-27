"""Swappable node encoders — the experimental variable — all sized to ~400k params.

Every encoder maps node features x [B, N, F] (+ optional adjacency adj [B, N, N],
0/1 with self-loops on real nodes) to node embeddings [B, N, OUT_DIM], and feeds
the identical downstream Q-head, so a performance difference is attributable to
what the encoder can see and compute.

The ladder (mrk_4) separates *positional* from *relational* information:

  mlp       per-node MLP, shared weights, no neighbour access     (mrk_3 baseline)
  mlp_id    per-node MLP + one-hot slot id: knows WHERE a node is, not its neighbours
  mlp_flat  one MLP over the whole flattened graph: sees every node at once, but
            gets no adjacency (it must infer structure from slot positions — which
            the procedural env reshuffles every episode)
  gnn       2-layer GraphSAGE, mean aggregation                    (mrk_3 GNN)
  gnn_deep  6-layer residual GNN: [self || mean || sum] of neighbours, LayerNorm,
            padded nodes masked out. Enough depth to carry "the crown is that way"
            across a multi-switch path (mean-only 2-layer SAGE cannot).

If mlp_id ≈ gnn, the GNN's edge is positional (memorising a fixed graph); if the
GNNs beat mlp_id and mlp_flat, it is relational reasoning. gnn, gnn_deep and mlp
are size-agnostic (same weights on any graph size), so they can be tested on
bigger held-out topologies; mlp_id / mlp_flat are tied to their training N.

Without `adj` (the legacy fixed-topology env), the graph encoders fall back to
the adjacency precomputed from the topology at build time — mrk_3 behaviour.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graph_state.feature_schema import NODE_FEATURE_DIM

DEFAULT_HIDDEN = 280
OUT_DIM = 280            # every encoder emits 280-d embeddings -> identical Q-heads
GNN_LAYERS = 2
MLP_LAYERS = 4
DEEP_LAYERS = 6
FLAT_NODE_CODE = 16      # per-node code width the flat MLP emits
TARGET_PARAMS = 400_000


def topo_adjacency(topo) -> np.ndarray:
    """0/1 adjacency with self-loops, [N, N] float32, from a fixed topology."""
    N = topo.n_nodes
    A = np.eye(N, dtype=np.float32)
    for (u, v) in topo.edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    return A


def normalized_adjacency(topo) -> np.ndarray:
    """Row-normalized adjacency with self-loops, [N, N] float32 (mrk_3)."""
    A = topo_adjacency(topo)
    deg = A.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    return A / deg


def _mix(A, h):
    """A [N,N] or [B,N,N] times h [B,N,D]."""
    if A.dim() == 2:
        return torch.einsum("ij,bjf->bif", A, h)
    return torch.bmm(A, h)


def _solve_hidden(param_fn, target=TARGET_PARAMS, lo=8, hi=4096):
    """Smallest hidden width whose parameter count reaches `target`."""
    while lo < hi:
        mid = (lo + hi) // 2
        if param_fn(mid) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------- #
# mrk_3 encoders
# --------------------------------------------------------------------------- #
class _SAGELayer(nn.Module):
    """out = ReLU(W [x || mean_neighbours])  with a row-normalized mean operator."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(2 * in_dim, out_dim, bias=False)

    def forward(self, x, A):
        agg = _mix(A, x)
        return F.relu(self.linear(torch.cat([x, agg], dim=-1)))


class GraphSAGEEncoder(nn.Module):
    kind = "gnn"

    def __init__(self, topo, node_dim=NODE_FEATURE_DIM, hidden=DEFAULT_HIDDEN,
                 n_layers=GNN_LAYERS, out_dim=None):
        super().__init__()
        out_dim = out_dim or hidden
        self.out_dim = out_dim
        self.in_proj = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(_SAGELayer(hidden, hidden) for _ in range(n_layers))
        self.out_proj = nn.Linear(hidden, out_dim)
        A = torch.from_numpy(normalized_adjacency(topo))
        self.register_buffer("A", A, persistent=False)

    def forward(self, x, adj=None):
        if adj is None:
            A = self.A
        else:
            A = adj / adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h = F.relu(self.in_proj(x))
        for layer in self.layers:
            h = layer(h, A)
        return self.out_proj(h)


class FlatMLPEncoder(nn.Module):
    """Per-node MLP — no message passing. Same input/output contract.
    (Named 'flat' in mrk_3; it is per-node: shared weights on every node row.)"""
    kind = "mlp"

    def __init__(self, topo=None, node_dim=NODE_FEATURE_DIM, hidden=DEFAULT_HIDDEN,
                 n_layers=MLP_LAYERS, out_dim=None):
        super().__init__()
        out_dim = out_dim or hidden
        self.out_dim = out_dim
        layers = [nn.Linear(node_dim, hidden), nn.ReLU()]
        for _ in range(n_layers):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        layers += [nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, adj=None):
        return self.net(x)   # broadcast over [B, N, F]


PerNodeMLPEncoder = FlatMLPEncoder


# --------------------------------------------------------------------------- #
# mrk_4 ladder
# --------------------------------------------------------------------------- #
class NodeIDMLPEncoder(nn.Module):
    """Per-node MLP whose input also carries a one-hot of the node's slot: it can
    learn position-specific behaviour (memorise a fixed graph) but cannot read
    any neighbour's features."""
    kind = "mlp_id"

    def __init__(self, topo, node_dim=NODE_FEATURE_DIM, hidden=DEFAULT_HIDDEN,
                 n_layers=MLP_LAYERS, out_dim=OUT_DIM):
        super().__init__()
        self.n_nodes = topo.n_nodes
        self.out_dim = out_dim
        self.mlp = FlatMLPEncoder(None, node_dim + self.n_nodes, hidden, n_layers, out_dim)
        self.register_buffer("eye", torch.eye(self.n_nodes), persistent=False)

    def forward(self, x, adj=None):
        B = x.shape[0]
        ids = self.eye.unsqueeze(0).expand(B, -1, -1)
        return self.mlp(torch.cat([x, ids], dim=-1))


class WholeGraphMLPEncoder(nn.Module):
    """One MLP over all node features at once (no adjacency): flatten [N*F] ->
    hidden -> hidden -> a small code per node; each node's embedding is a linear
    map of [its own features || its code]. Sees everything, structure included
    only through slot positions."""
    kind = "mlp_flat"

    def __init__(self, topo, node_dim=NODE_FEATURE_DIM, hidden=None,
                 code=FLAT_NODE_CODE, out_dim=OUT_DIM):
        super().__init__()
        N = topo.n_nodes
        self.n_nodes, self.code, self.out_dim = N, code, out_dim
        if hidden is None:
            hidden = _solve_hidden(lambda h: self.param_count(N, node_dim, h, code, out_dim))
        self.trunk = nn.Sequential(
            nn.Linear(N * node_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N * code))
        self.node_out = nn.Linear(node_dim + code, out_dim)

    @staticmethod
    def param_count(N, F_, h, code, out):
        return (N * F_ * h + h) + (h * h + h) + (h * N * code + N * code) \
            + ((F_ + code) * out + out)

    def forward(self, x, adj=None):
        B, N, _ = x.shape
        c = self.trunk(x.reshape(B, -1)).reshape(B, N, self.code)
        return self.node_out(torch.cat([x, F.relu(c)], dim=-1))


class _DeepLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(3 * d)
        self.lin = nn.Linear(3 * d, d)

    def forward(self, h, nb, deg, valid):
        s = _mix(nb, h)                       # sum of neighbours
        m = s / deg                           # mean of neighbours
        h = h + F.relu(self.lin(self.norm(torch.cat([h, m, s], dim=-1))))
        return h * valid


class DeepGNNEncoder(nn.Module):
    """Residual message passing: h <- h + ReLU(W LN[h || mean_nb(h) || sum_nb(h)]).
    Sum keeps counts (how many compromised/flowing neighbours), mean keeps scale;
    6 layers reach 6 hops, the residual path stops the signal washing out, and
    padded slots are masked out of every layer."""
    kind = "gnn_deep"

    def __init__(self, topo, node_dim=NODE_FEATURE_DIM, hidden=None,
                 n_layers=DEEP_LAYERS, out_dim=OUT_DIM):
        super().__init__()
        self.out_dim = out_dim
        if hidden is None:
            hidden = _solve_hidden(lambda h: self.param_count(node_dim, h, n_layers, out_dim))
        self.in_proj = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList(_DeepLayer(hidden) for _ in range(n_layers))
        self.out_proj = nn.Linear(hidden, out_dim)
        self.register_buffer("A0", torch.from_numpy(topo_adjacency(topo)), persistent=False)

    @staticmethod
    def param_count(F_, h, L, out):
        return (F_ * h + h) + L * (6 * h + 3 * h * h + h) + (h * out + out)

    def forward(self, x, adj=None):
        B, N, _ = x.shape
        A = self.A0.unsqueeze(0).expand(B, N, N) if adj is None else adj
        valid = torch.diagonal(A, dim1=-2, dim2=-1).unsqueeze(-1)       # [B,N,1]
        nb = A * (1.0 - torch.eye(N, device=A.device, dtype=A.dtype))
        deg = nb.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h = F.relu(self.in_proj(x)) * valid
        for layer in self.layers:
            h = layer(h, nb, deg, valid)
        return self.out_proj(h)


ENCODERS = {
    "gnn": GraphSAGEEncoder,
    "mlp": FlatMLPEncoder,
    "gnn_deep": DeepGNNEncoder,
    "mlp_id": NodeIDMLPEncoder,
    "mlp_flat": WholeGraphMLPEncoder,
}
ENCODER_KINDS = tuple(ENCODERS)
# encoders whose weights do not depend on the number of nodes (graph-size transfer)
SIZE_AGNOSTIC = ("gnn", "gnn_deep", "mlp")


def build_encoder(kind: str, topo, node_dim: int = NODE_FEATURE_DIM, **kw):
    if kind not in ENCODERS:
        raise ValueError(f"unknown encoder {kind!r}; choose from {ENCODER_KINDS}")
    return ENCODERS[kind](topo=topo, node_dim=node_dim, **kw)


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())
