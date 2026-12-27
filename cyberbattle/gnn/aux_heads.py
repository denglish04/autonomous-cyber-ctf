"""Defender-only auxiliary heads.

The compromise classifier is trained (as a side loss on the defender's encoder)
to predict, per node, whether it is compromised — the relational detection signal
the research question targets. Reporting its precision/recall over training is the
defender-side "detection precision/recall curve" in the eval plan.

An optional attack-path edge scorer predicts, per physical edge, whether it lies
on the attacker's current foothold path. Kept simple and optional.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CompromiseHead(nn.Module):
    """Per-node binary classifier on encoder embeddings. x[B,N,F] -> logits[B,N,2]."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.cls = nn.Linear(encoder.out_dim, 2)

    def forward(self, x, adj=None):
        return self.cls(self.encoder(x, adj))   # [B, N, 2]

    @torch.no_grad()
    def predict(self, x, adj=None):
        return self.forward(x, adj).argmax(dim=-1)   # [B, N]
