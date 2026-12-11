"""DQN Q-head over the flat action space, on top of a swappable encoder.

Flat action id = action_type * n_targets + target_index.
  * targeted action types  -> Q comes from the *target node's* embedding
  * global action types     -> Q comes from the mean-pooled graph embedding,
                               broadcast across target columns (only column 0 is
                               ever unmasked, so the broadcast is harmless).

The encoder holds the ~400k parameters; this head is deliberately tiny so the
GNN-vs-MLP comparison isolates the encoder.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..graph_state.feature_schema import (
    AttackerAction as AA, DefenderAction as DA,
    N_ATTACKER_ACTION_TYPES, N_DEFENDER_ACTION_TYPES,
    ATTACKER_TARGETED, DEFENDER_TARGETED,
)


class QNetwork(nn.Module):
    def __init__(self, encoder, topo, n_action_types, targeted_types,
                 use_detection=False):
        super().__init__()
        self.encoder = encoder
        self.n_types = n_action_types
        self.n_targets = topo.n_targets
        D = encoder.out_dim
        # ordered lists of type ids
        self.targeted_types = list(int(t) for t in targeted_types)
        self.global_types = [t for t in range(n_action_types)
                             if t not in self.targeted_types]
        self.targeted_pos = {t: i for i, t in enumerate(self.targeted_types)}
        self.global_pos = {t: i for i, t in enumerate(self.global_types)}

        # Detection coupling (defender only): the per-node compromise probability
        # from the shared detection head is concatenated (detached) to each target
        # node's embedding, so a better detector targets interdiction/eviction
        # better. The head ref lives in a plain list so its params are NOT
        # re-registered here (the encoder is already shared) — set after build.
        self.use_detection = use_detection
        self._det_ref = [None]
        tgt_in = D + (1 if use_detection else 0)

        self.targeted_head = nn.Linear(tgt_in, len(self.targeted_types))
        self.global_head = nn.Linear(D, max(1, len(self.global_types)))

        # q[:, t, :] = cat([targeted..., global...])[:, type_perm[t], :]  (one gather
        # instead of a Python loop of slice-assignments per action type)
        order = self.targeted_types + self.global_types
        self.register_buffer("type_perm",
                             torch.tensor([order.index(t) for t in range(n_action_types)],
                                          dtype=torch.long), persistent=False)

        attackable_ids = [topo.index[n] for n in topo.attackable]
        # layout-specific -> not saved, so a policy can be rebuilt on a bigger layout
        self.register_buffer("attackable_ids", torch.tensor(attackable_ids, dtype=torch.long),
                             persistent=False)

    def set_detection_head(self, det_head):
        """Attach the (already-built) compromise head whose detached prediction
        feeds the targeted-action scoring. Shared by online and target nets."""
        self._det_ref[0] = det_head

    @torch.no_grad()
    def detection_prob(self, x, adj=None):
        """Detached P(compromised) per node [B, N, 1] from the attached detector, or
        None. Compute it once and pass it as `det_prob` when several Q-nets (online,
        target) score the same states, so the detector runs once, not per net."""
        det = self._det_ref[0]
        if not self.use_detection or det is None:
            return None
        return torch.softmax(det(x, adj), dim=-1)[:, :, 1:2]

    def forward(self, x, adj=None, det_prob=None):
        """x: [B, N, F], adj: optional [B, N, N] -> Q [B, n_types * n_targets].
        det_prob: optional precomputed `detection_prob(x, adj)`."""
        h = self.encoder(x, adj)                  # [B, N, D]
        B = h.shape[0]
        h_t = h[:, self.attackable_ids, :]        # [B, T, D]
        if adj is None:
            g = h.mean(dim=1)                     # [B, D]
        else:                                     # mean over real (non-pad) nodes
            valid = torch.diagonal(adj, dim1=-2, dim2=-1).unsqueeze(-1)
            g = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        if self.use_detection:
            # P(compromised) per node from the detector's OWN encoder (never
            # trained by the DQN loss, so policy updates cannot collapse it)
            dprob = det_prob if det_prob is not None else self.detection_prob(x, adj)
            if dprob is not None:
                d_t = dprob[:, self.attackable_ids, :]        # [B, T, 1]
            else:                                              # not yet attached
                d_t = h_t.new_zeros((B, h_t.shape[1], 1))
            h_t = torch.cat([h_t, d_t], dim=-1)   # [B, T, D+1]

        T = self.n_targets
        parts = [self.targeted_head(h_t).transpose(1, 2)]          # [B, n_targeted, T]
        if self.global_types:                                      # broadcast over T
            parts.append(self.global_head(g).unsqueeze(-1).expand(B, -1, T))
        q = torch.cat(parts, dim=1).index_select(1, self.type_perm)  # [B, n_types, T]
        return q.reshape(B, self.n_types * T)


def build_attacker_q(encoder, topo):
    return QNetwork(encoder, topo, N_ATTACKER_ACTION_TYPES, ATTACKER_TARGETED)


def build_defender_q(encoder, topo, use_detection=False):
    return QNetwork(encoder, topo, N_DEFENDER_ACTION_TYPES, DEFENDER_TARGETED,
                    use_detection=use_detection)
