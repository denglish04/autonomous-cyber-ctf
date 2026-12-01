"""Swappable node encoders: GraphSAGE (relational) vs flat MLP (per-node).

The single experimental variable. Both consume node features ``x [B, N, F]`` and
return node embeddings ``[B, N, D]`` through the *identical* downstream Q-head, so
any performance difference is attributable to message passing alone. Both are
sized to ~400k parameters (poster spec) — see ``tests/test_encoder_parity``.

Because the physical topology is fixed for the whole study, the normalized
adjacency is precomputed once from the ``Topology`` and reused for every forward
pass, so GraphSAGE message passing is a couple of dense matmuls over the tiny
25-node graph (no per-sample edge bookkeeping, trivially batchable).

GraphSAGE conv (reused from mrk_1/nids/training/models.py):
    out = ReLU( W · [ x_self || mean(x_neighbours) ] )
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graph_state.feature_schema import NODE_FEATURE_DIM

# Defaults chosen so each encoder lands at ~400k params (see analysis in plan /
# test_encoder_parity). GNN: 2 SAGE layers. MLP: 4 hidden layers. hidden=280.
DEFAULT_HIDDEN = 280
GNN_LAYERS = 2
MLP_LAYERS = 4


def normalized_adjacency(topo) -> np.ndarray:
    """Row-normalized adjacency with self-loops, [N, N] float32.
    Uses the fixed bidirectional physical edge set."""
    N = topo.n_nodes
    A = np.eye(N, dtype=np.float32)
    for (u, v) in topo.edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    deg = A.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    return A / deg


class _SAGELayer(nn.Module):
    """out = ReLU(W [x || mean_neighbours])  with a precomputed mean operator."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(2 * in_dim, out_dim, bias=False)

    def forward(self, x, A):
        # x: [B, N, in]; A: [N, N] row-normalized mean operator
        agg = torch.einsum("ij,bjf->bif", A, x)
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
        self.register_buffer("A", A)

    def forward(self, x):
        h = F.relu(self.in_proj(x))
        for layer in self.layers:
            h = layer(h, self.A)
        return self.out_proj(h)


class FlatMLPEncoder(nn.Module):
    """Per-node MLP — no message passing. Same input/output contract."""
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

    def forward(self, x):
        return self.net(x)   # broadcast over [B, N, F]


ENCODERS = {"gnn": GraphSAGEEncoder, "mlp": FlatMLPEncoder}


def build_encoder(kind: str, topo, **kw):
    return ENCODERS[kind](topo=topo, **kw)


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())
