"""Reward-table loader. Reads configs/reward_tables.yaml when PyYAML is
available, otherwise falls back to a built-in copy of the same values so the
simulator runs with nothing but numpy installed."""
from __future__ import annotations

import os

_DEFAULTS = {
    "attacker": {
        "successful_exploit": 100.0, "trap_hit": -80.0, "port_scan": -0.125,
        "exploit_attempt": -0.25, "cancel_exploit": -4.0, "change_ip": -8.0,
        "flood_attempt": -1.0, "flood_success": 8.0, "flood_detected": -30.0,
        "foothold_lost": -12.0,       # a pivot rolled back by defender eviction
        "noop": 0.0,
        # goal-directed shaping (dense signal toward the sparse +100 win, so DQN
        # does not collapse to all-NOOP). Set to 0 to recover the raw README table.
        "compromise_progress": 10.0,  # each NEW non-crown host compromised (pivot)
        "discover_bonus": 0.5,        # first scan of a host that reveals a vuln
        "key_bonus": 0.0,             # first compromise of the key in the crown's subnet
                                      # (credentials env; set per env via reward_overrides)
        "step": 0.0,                  # per-step cost (relational: time pressure)
        "defeat": 0.0,                # paid on any defender win (relational)
    },
    "defender": {
        "successful_defense": 100.0, "rate_limit_ip": -8.0, "rate_limit_port": -12.0,
        "close_port": -40.0, "trap_set": -4.0, "block_request": -8.0,
        "block_false_positive": -8.0, "flood_detected": 25.0,
        "false_flood_alarm": -15.0, "missed_flood": -30.0, "trap_triggered": 60.0,
        "evict": 40.0,                # rolled back a real foothold (detect + interdict)
        "noop": 0.0,
    },
}

_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs", "reward_tables.yaml",
)


def load_rewards(path: str | None = None) -> dict:
    path = path or _CONFIG
    try:
        import yaml  # optional
        with open(path) as f:
            data = yaml.safe_load(f)
        # merge over defaults so a partial file still works
        out = {k: dict(v) for k, v in _DEFAULTS.items()}
        for side, table in (data or {}).items():
            out.setdefault(side, {}).update(table or {})
        return out
    except Exception:
        return {k: dict(v) for k, v in _DEFAULTS.items()}


class Rewards:
    """Attribute-ish access: rewards.attacker['port_scan']."""

    def __init__(self, path: str | None = None):
        d = load_rewards(path)
        self.attacker = d["attacker"]
        self.defender = d["defender"]

    def apply_overrides(self, overrides):
        """overrides: iterable of (side, key, value), e.g. EnvConfig.reward_overrides."""
        for side, key, value in overrides:
            getattr(self, side)[key] = float(value)
        return self
