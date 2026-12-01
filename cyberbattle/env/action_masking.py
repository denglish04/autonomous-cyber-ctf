"""Flatten the simulator's 2-D [action_type, target] validity masks into the
flat action-id space the DQN scores over, and decode back.

Flat id = action_type * n_targets + target_index  (see feature_schema).
Masked (invalid) actions get Q = -inf at selection time so argmax never picks
them; a fully-masked row always keeps NOOP valid, so there is always ≥1 action.
"""
from __future__ import annotations

import numpy as np


def flatten_mask(mask2d: np.ndarray) -> np.ndarray:
    """[n_types, n_targets] bool -> [n_types*n_targets] bool."""
    return mask2d.reshape(-1).copy()


def apply_mask_to_q(q: np.ndarray, flat_mask: np.ndarray, neg=-1e9) -> np.ndarray:
    out = q.copy()
    out[~flat_mask] = neg
    return out


def greedy_action(q: np.ndarray, flat_mask: np.ndarray) -> int:
    return int(np.argmax(apply_mask_to_q(q, flat_mask)))


def random_valid_action(q_shape: int, flat_mask: np.ndarray, rng) -> int:
    valid = np.flatnonzero(flat_mask)
    return int(rng.choice(valid)) if valid.size else 0
