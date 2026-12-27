"""Shared pieces for frozen-policy evaluation (eval/crossplay.py, eval/generalize.py):
greedy policies rebuilt from checkpoints, size-independent reference opponents,
an episode loop that feeds the per-episode adjacency, and a bootstrap CI."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

RANDOM = "random"
EVAL_SEED = 20_000_000    # disjoint from training (seed+k) and in-training eval maps


class QPolicy:
    """Greedy policy from a frozen Q-network (the defender's detector, if any, is
    attached to it by load_checkpoint and runs inside its forward)."""

    def __init__(self, qnet, device="cpu"):
        self.q = qnet
        self.device = device

    def act(self, x, mask, adj=None):
        import torch
        with torch.no_grad():
            xt = torch.as_tensor(x[None], dtype=torch.float32, device=self.device)
            at = None if adj is None else torch.as_tensor(adj[None], dtype=torch.float32,
                                                          device=self.device)
            q = self.q(xt, at)[0].cpu().numpy()
        return int(np.argmax(np.where(mask, q, -1e9)))


def checkpoint_meta(path):
    """(attacker_encoder, defender_encoder, condition, seed, env dict) without torch
    model rebuilding."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {k: ck.get(k) for k in ("attacker_encoder", "defender_encoder", "condition",
                                   "seed", "env")}


def load_policy(path, role, topo, device="cpu"):
    """(encoder kind, QPolicy) for one side of a checkpoint, rebuilt on `topo`."""
    from ..training.self_play import load_checkpoint
    meta, aq, dq, _ = load_checkpoint(path, topo, device)
    if role == "attacker":
        return meta["attacker_encoder"], QPolicy(aq, device)
    return meta["defender_encoder"], QPolicy(dq, device)


def make_env(env_cfg):
    from ..env.cyberbattle_env import CyberBattleEnv
    return CyberBattleEnv(cfg=env_cfg)


def play(env, atk, dfn, episodes, seed0=EVAL_SEED):
    """Per-episode attacker wins (0/1) on the fixed map seeds seed0 .. seed0+episodes-1."""
    wins = np.zeros(episodes)
    for e in range(episodes):
        obs = env.reset(seed0 + e)
        done = False
        while not done:
            adj = obs["adj"] if env.procedural else None
            a = atk.act(obs["attacker"]["node_x"], obs["attacker_mask"], adj)
            d = dfn.act(obs["defender"]["node_x"], obs["defender_mask"], adj)
            obs, _, done, info = env.step({"attacker": a, "defender": d})
        wins[e] = info["winner"] == "attacker"
    return wins


def boot_ci(x, n=10_000, seed=0):
    """(mean, lo, hi): 95% bootstrap CI of the mean of x."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        m = float(x.mean()) if len(x) else float("nan")
        return m, m, m
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def find_checkpoints(log_dir):
    return sorted(glob.glob(os.path.join(log_dir, "ckpt_*.pt")))


def shared_env(metas):
    """The EnvConfig every checkpoint trained on; refuses a mix (results across
    envs are not comparable)."""
    from ..env.env_config import EnvConfig
    envs = {json.dumps(m["env"], sort_keys=True) for m in metas}
    if len(envs) != 1:
        raise SystemExit(f"checkpoints come from {len(envs)} different envs; "
                         f"point --log-dir at one env's runs")
    return EnvConfig.from_dict(metas[0]["env"])


def set_threads(n):
    import torch
    torch.set_num_threads(max(1, n))
