"""Append-only feature & action schema for the cyber-battle graphs.

Discipline (borrowed from mrk_1/nids/netgenfeature_schema.py): features are an
*ordered, append-only* list. Never reorder or delete a slot — only append — so
saved checkpoints keep meaning across iterations. ``NODE_FEATURE_DIM`` /
``EDGE_FEATURE_DIM`` are derived, never hand-typed.

Two observation views share this schema:
  * defender view  -- full ground truth (compromise, honeypot, suspicion)
  * attacker view  -- hidden slots are zeroed unless the attacker has learned
                      them (a sprung trap reveals honeypot; a successful
                      exploit reveals own compromise). Enforced in the builders
                      and checked by tests/test_attacker_view_isolation.py.
"""
from __future__ import annotations

from enum import IntEnum

# --------------------------------------------------------------------------- #
# Node features (order is the contract)
# --------------------------------------------------------------------------- #
NODE_FEATURES = [
    # node-kind one-hot (6)
    "kind_core", "kind_ap", "kind_edge_server", "kind_honeypot", "kind_iot",
    "kind_attacker",
    # iot device one-hot (5)
    "dev_phone", "dev_laptop", "dev_watch", "dev_camera", "dev_car",
    # static role
    "is_attackable",
    # discovery / recon state
    "discovered", "scanned", "n_open_ports", "has_vuln_service",
    # ownership / trap (visibility-gated)
    "compromised", "is_honeypot_known",
    # defender mitigations (observable through their effect)
    "rate_limited", "port_closed_frac",
    # defender inference
    "suspicion",
    # dynamic flow features (mirrors flow_graphs._host_features 7-tuple)
    "packet_rate", "byte_rate", "tcp_ratio", "udp_ratio", "syn_ratio",
    "uniq_dst_ips", "uniq_dst_ports",
    # ---- mrk_4 relational-env slots (appended; the legacy env never fills them
    #      and slices them off, so legacy observations are byte-identical) ----
    "is_target",      # the crown jewel (defender always; attacker with crown_intel)
    "locked",         # host needs a subnet credential to exploit (revealed by scan)
    "key_holder",     # host stores its subnet's credential (revealed by scan)
    "lateral_flow",   # east-west traffic seen on an infra node (defender, decays)
]
NODE_FEATURE_INDEX = {n: i for i, n in enumerate(NODE_FEATURES)}
NODE_FEATURE_DIM = len(NODE_FEATURES)
# The legacy (mrk_3) env uses only the first 28 slots: same tensors, same params.
LEGACY_NODE_FEATURE_DIM = NODE_FEATURE_INDEX["is_target"]

# Slots the attacker view must NEVER populate from ground truth.
ATTACKER_HIDDEN_FEATURES = ("suspicion",)
# ("compromised" and "is_honeypot_known" ARE allowed for the attacker, but only
#  carry the attacker's *own* knowledge, not the hidden ground truth — the
#  builder passes a restricted state for the attacker view.)

# --------------------------------------------------------------------------- #
# Edge features
# --------------------------------------------------------------------------- #
EDGE_FEATURES = [
    "e_core_core", "e_host_switch", "e_ap_switch", "e_iot_ap", "e_attacker_link",
    "on_attack_path",
]
EDGE_FEATURE_INDEX = {n: i for i, n in enumerate(EDGE_FEATURES)}
EDGE_FEATURE_DIM = len(EDGE_FEATURES)


# --------------------------------------------------------------------------- #
# Action spaces (README Tables 3 & 4). Each concrete action = (type, target).
# Target is an attackable-node index; typeless actions ignore it (target 0).
# --------------------------------------------------------------------------- #
class AttackerAction(IntEnum):
    SCAN = 0            # port scan a node            (-0.125)
    EXPLOIT = 1         # exploit attempt on a node   (-0.25; +100 win / -80 trap)
    FLOOD = 2           # flood attempt on a node     (-1; +15/25 / -30 detected)
    CANCEL_EXPLOIT = 3  # bail out of an exploit      (-4)          [no target]
    CHANGE_IP = 4       # evade rate-limit-ip         (-8)          [no target]
    NOOP = 5            # wait                        (0)           [no target]


class DefenderAction(IntEnum):
    RATE_LIMIT_IP = 0    # (-8)   counter change-ip
    RATE_LIMIT_PORT = 1  # (-12)  counter sustained flood
    CLOSE_PORT = 2       # (-40)  deny a port (and legit traffic)
    TRAP_SET = 3         # (-4)   place / arm a honeypot trap on a node
    BLOCK_REQUEST = 4    # (-8)   drop traffic from a node (may be false positive)
    NOOP = 5             # (0)    wait

# Which action types need a target node (vs. global actions).
ATTACKER_TARGETED = (AttackerAction.SCAN, AttackerAction.EXPLOIT, AttackerAction.FLOOD)
DEFENDER_TARGETED = (DefenderAction.RATE_LIMIT_IP, DefenderAction.RATE_LIMIT_PORT,
                     DefenderAction.CLOSE_PORT, DefenderAction.TRAP_SET,
                     DefenderAction.BLOCK_REQUEST)

N_ATTACKER_ACTION_TYPES = len(AttackerAction)
N_DEFENDER_ACTION_TYPES = len(DefenderAction)


def flat_action_dim(n_action_types: int, n_targets: int) -> int:
    """Flat discrete action id = action_type * n_targets + target_index."""
    return n_action_types * n_targets


def split_action(flat_id: int, n_targets: int):
    """Inverse of the flat encoding -> (action_type, target_index)."""
    return flat_id // n_targets, flat_id % n_targets


def make_action(action_type: int, target_index: int, n_targets: int) -> int:
    return int(action_type) * n_targets + int(target_index)
