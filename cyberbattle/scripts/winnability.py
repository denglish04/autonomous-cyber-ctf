"""Can the attacker win, and do the rewards point at winning? (nothing trained)

Plays fixed attacker policies against fixed defender policies under two versions
of an env (by default: relational with the winnability changes switched off =
"old", and the relational preset = "new") and reports, per pairing, the attacker's
win rate and mean episode RETURN (the sum of its rewards, shaping included).

Attackers
  scripted   graph-aware scripted attacker (eval/heuristics.RelationalAttacker)
  flood      floods every host it can reach once, scans to find more, else NOOP
  noop       always NOOP
  random     uniform over valid actions
Defenders
  passive    always NOOP
  random     uniform over valid actions
  trapspam   arms a trap on the next untrapped host every step
  evict      blocks any compromised host (a perfect detector; ground truth)
  trapkey    traps the key holder that shares the crown's core switch (the
             relational counter to the scripted attacker; beats it 100%)

The reward ordering is right when, vs passive, scripted's return is far above
flood's and noop's (otherwise DQN has reason to farm instead of attack); the env
is winnable when scripted wins clearly against every defender.

  python -m cyberbattle.scripts.winnability --episodes 200
Writes logs/winnability.json.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace

import numpy as np

from ..env.cyberbattle_env import CyberBattleEnv
from ..env.env_config import get_env_config
from ..eval.heuristics import Passive, RandomPolicy, RelationalAttacker
from ..graph_state.feature_schema import (AttackerAction as AA, DefenderAction as DA,
                                          NODE_FEATURE_INDEX as NI,
                                          N_ATTACKER_ACTION_TYPES, N_DEFENDER_ACTION_TYPES)

LOG_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")
SEED0 = 40_000_000


def old_rules(cfg):
    """The same env with the winnability changes off (the env the first runs used)."""
    return replace(cfg, name=cfg.name + "-old", trap_budget=None, attacker_first=False,
                   crown_shaping=0.0, reward_overrides=(), useful_actions_only=False)


class Flood:
    """Flood each reachable host once (flood_success is one-shot per host)."""

    def __init__(self, T):
        self.T = T
        self.flooded = set()

    def reset(self):
        self.flooded = set()

    def act(self, x, mask, adj=None):
        T = self.T
        for t in np.flatnonzero(mask[AA.FLOOD * T:(AA.FLOOD + 1) * T]):
            if t not in self.flooded:
                self.flooded.add(t)
                return int(AA.FLOOD * T + t)
        scan = np.flatnonzero(mask[AA.SCAN * T:(AA.SCAN + 1) * T])
        if scan.size:
            return int(AA.SCAN * T + scan[0])
        return int(AA.NOOP * T)


class TrapSpam:
    def __init__(self, T):
        self.T = T

    def act(self, x, mask, adj=None):
        T = self.T
        ok = np.flatnonzero(mask[DA.TRAP_SET * T:(DA.TRAP_SET + 1) * T])
        return int(DA.TRAP_SET * T + ok[0]) if ok.size else int(DA.NOOP * T)


class Evict:
    """Blocks a compromised host every step it can (reads the simulator's ground truth)."""

    def __init__(self, env):
        self.env = env
        self.T = env.n_targets

    def act(self, x, mask, adj=None):
        b, T = self.env.backend, self.T
        for name, hs in b.hosts.items():
            ti = b.topo.attackable_index[name]
            if hs.compromised and mask[DA.BLOCK_REQUEST * T + ti]:
                return int(DA.BLOCK_REQUEST * T + ti)
        return int(DA.NOOP * T)


class TrapKey:
    """Arms a trap on the key holder(s) in the crown's subnet (reads ground truth)."""

    def __init__(self, env):
        self.env = env
        self.T = env.n_targets

    def act(self, x, mask, adj=None):
        b, T = self.env.backend, self.T
        cs = b.topo.subnet[b.crown]
        for name, hs in b.hosts.items():
            ti = b.topo.attackable_index[name]
            if hs.key_holder and b.topo.subnet[name] == cs and mask[DA.TRAP_SET * T + ti]:
                return int(DA.TRAP_SET * T + ti)
        return int(DA.NOOP * T)


def attackers(env):
    T = env.n_targets
    tid = [env.topo.index[n] for n in env.topo.attackable]
    return {"scripted": lambda: RelationalAttacker(tid, seed=1),
            "flood": lambda: Flood(T),
            "noop": lambda: Passive(N_ATTACKER_ACTION_TYPES, T),
            "random": lambda: RandomPolicy(seed=1)}


def defenders(env):
    T = env.n_targets
    return {"passive": lambda: Passive(N_DEFENDER_ACTION_TYPES, T),
            "random": lambda: RandomPolicy(seed=2),
            "trapspam": lambda: TrapSpam(T),
            "evict": lambda: Evict(env),
            "trapkey": lambda: TrapKey(env)}


def play(env, atk, dfn, episodes):
    wins, rets = [], []
    for e in range(episodes):
        if hasattr(atk, "reset"):
            atk.reset()
        obs = env.reset(SEED0 + e)
        done, ret = False, 0.0
        while not done:
            adj = obs["adj"]
            a = atk.act(obs["attacker"]["node_x"], obs["attacker_mask"], adj)
            d = dfn.act(obs["defender"]["node_x"], obs["defender_mask"], adj)
            obs, r, done, info = env.step({"attacker": a, "defender": d})
            ret += r["attacker"]
        wins.append(info["winner"] == "attacker")
        rets.append(ret)
    return float(np.mean(wins)), float(np.mean(rets))


def run(cfg, episodes):
    env = CyberBattleEnv(cfg=cfg)
    out = {}
    for an, mk_a in attackers(env).items():
        for dn, mk_d in defenders(env).items():
            w, r = play(env, mk_a(), mk_d(), episodes)
            out[f"{an}|{dn}"] = {"win": w, "return": r}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="relational")
    p.add_argument("--env-set", default="")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", default=os.path.join(LOG_ROOT, "winnability.json"))
    args = p.parse_args()

    new = get_env_config(args.env, args.env_set or None)
    res = {"old": run(old_rules(new), args.episodes), "new": run(new, args.episodes)}
    A, D = list(attackers(CyberBattleEnv(cfg=new))), list(defenders(CyberBattleEnv(cfg=new)))
    for key in ("win", "return"):
        print(f"\n=== attacker {key} ({args.episodes} episodes each): old rules -> new rules ===")
        print(f"{'attacker':10s}" + "".join(f"{d:>20s}" for d in D))
        for a in A:
            cells = []
            for d in D:
                o, n = res["old"][f"{a}|{d}"][key], res["new"][f"{a}|{d}"][key]
                cells.append(f"{o:7.2f} -> {n:7.2f}" if key == "win" else f"{o:7.1f} -> {n:7.1f}")
            print(f"{a:10s}" + "".join(f"{c:>20s}" for c in cells))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"env": new.to_dict(), "episodes": args.episodes, **res}, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
