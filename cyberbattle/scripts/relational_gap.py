"""Env design check: does this env reward relational reasoning?

Plays the scripted LOCAL (own-row only) and RELATIONAL (uses the graph) policies
from eval/heuristics.py on the same episode seeds and reports the gap, with a 95%
bootstrap CI over episodes. Nothing is trained.

  attacker check   local vs relational attacker, against a passive defender
  defender check   local vs relational defender, against a random attacker
                   (interdiction precision = evictions / blocks, and return), plus
                   the raw detection signal: P(compromised | own suspicion) vs
                   P(compromised | own suspicion AND lateral flow on an uplink).
                   The second beating the first is information only a neighbour has.

Rule of thumb from the plan: the env is worth a long training run only if the
attacker win-rate gap is large (>= 0.30) — otherwise a GNN has nothing to win.

  python -m cyberbattle.scripts.relational_gap --env relational --episodes 1000
  python -m cyberbattle.scripts.relational_gap --env procedural --env-set crown_intel=1
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..env.cyberbattle_env import CyberBattleEnv
from ..env.env_config import get_env_config
from ..eval.heuristics import (LocalAttacker, RelationalAttacker, LocalDefender,
                               RelationalDefender, Passive, RandomPolicy)
from ..graph_state.feature_schema import N_DEFENDER_ACTION_TYPES

SEED0 = 30_000_000


def play(env, atk, dfn, episodes):
    """Per-episode stats: attacker win, defender return, evictions, false-positive blocks."""
    out = {"win": [], "def_return": [], "evict": [], "fp": [], "blocks": [], "len": []}
    for e in range(episodes):
        obs = env.reset(SEED0 + e)
        done, ret, steps = False, 0.0, 0
        ev = fp = blk = 0
        while not done:
            adj = obs["adj"]
            a = atk.act(obs["attacker"]["node_x"], obs["attacker_mask"], adj)
            d = dfn.act(obs["defender"]["node_x"], obs["defender_mask"], adj)
            obs, r, done, info = env.step({"attacker": a, "defender": d})
            ret += r["defender"]; steps += 1
            for x in info["events"]:
                k = x.split(":")[0]
                ev += k == "evict"
                fp += k == "block_false_positive"
                blk += k in ("block_request", "block_false_positive")
        out["win"].append(float(info["winner"] == "attacker"))
        out["def_return"].append(ret); out["evict"].append(ev)
        out["fp"].append(fp); out["blocks"].append(blk); out["len"].append(steps)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def boot_diff(a, b, n=5000, seed=0):
    """Paired bootstrap CI of mean(b - a) over episodes."""
    rng = np.random.default_rng(seed)
    d = b - a
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def detection_signal(env, tid, episodes, attacker, susp_t=0.3):
    """Per host-step counts under `attacker` vs a passive defender: how much does a
    neighbour's lateral flow add to a host's own suspicion as evidence of compromise?"""
    from ..graph_state.feature_schema import NODE_FEATURE_INDEX as NI
    noop = (N_DEFENDER_ACTION_TYPES - 1) * env.n_targets
    n_sus = c_sus = n_both = c_both = 0
    for e in range(episodes):
        obs = env.reset(SEED0 + e)
        done = False
        while not done:
            x, y, adj = obs["defender"]["node_x"], obs["defender"]["compromise_label"], obs["adj"]
            if x.shape[1] > NI["lateral_flow"]:
                flow = x[:, NI["lateral_flow"]]
                for i in tid:
                    if x[i, NI["suspicion"]] < susp_t:
                        continue
                    n_sus += 1; c_sus += int(y[i])
                    nb = np.flatnonzero(adj[i])
                    if any(flow[j] > 0 for j in nb if j != i):
                        n_both += 1; c_both += int(y[i])
            a = attacker.act(obs["attacker"]["node_x"], obs["attacker_mask"], adj)
            obs, _, done, _ = env.step({"attacker": a, "defender": noop})
    return {"p_comp_given_suspicion": c_sus / n_sus if n_sus else 0.0,
            "p_comp_given_suspicion_and_uplink_flow": c_both / n_both if n_both else 0.0,
            "n_suspicious": n_sus, "n_with_flow": n_both}


def precision(s):
    blocks = s["blocks"].sum()
    return float(s["evict"].sum() / blocks) if blocks else 0.0


def run(env_cfg, episodes):
    env = CyberBattleEnv(cfg=env_cfg)
    T = env.n_targets
    tid = [env.topo.index[n] for n in env.topo.attackable]
    res = {"env": env_cfg.to_dict(), "episodes": episodes}

    la = play(env, LocalAttacker(tid, seed=1), Passive(N_DEFENDER_ACTION_TYPES, T), episodes)
    ra = play(env, RelationalAttacker(tid, seed=1), Passive(N_DEFENDER_ACTION_TYPES, T), episodes)
    m, lo, hi = boot_diff(la["win"], ra["win"])
    res["attacker"] = {"local_win": float(la["win"].mean()),
                       "relational_win": float(ra["win"].mean()),
                       "local_len": float(la["len"].mean()),
                       "relational_len": float(ra["len"].mean()),
                       "gap": m, "gap_ci": [lo, hi]}

    ld = play(env, RandomPolicy(seed=2), LocalDefender(tid, seed=1), episodes)
    rd = play(env, RandomPolicy(seed=2), RelationalDefender(tid, seed=1), episodes)
    m, lo, hi = boot_diff(ld["def_return"], rd["def_return"])
    res["defender"] = {"local_precision": precision(ld),
                       "relational_precision": precision(rd),
                       "local_evictions": float(ld["evict"].sum()),
                       "relational_evictions": float(rd["evict"].sum()),
                       "local_return": float(ld["def_return"].mean()),
                       "relational_return": float(rd["def_return"].mean()),
                       "return_gap": m, "return_gap_ci": [lo, hi]}
    res["detection_signal"] = detection_signal(env, tid, max(50, episodes // 5),
                                               RandomPolicy(seed=3))
    return res


def report(res):
    a, d = res["attacker"], res["defender"]
    print(f"env: {res['env']['name']}  ({res['episodes']} episodes per policy, paired seeds)")
    print(f"  ATTACKER vs passive defender   win rate  local {a['local_win']:.3f}  "
          f"relational {a['relational_win']:.3f}   gap {a['gap']:+.3f} "
          f"[{a['gap_ci'][0]:+.3f}, {a['gap_ci'][1]:+.3f}]")
    print(f"                                 ep. length local {a['local_len']:.1f}  "
          f"relational {a['relational_len']:.1f}")
    print(f"  DEFENDER vs random attacker    block precision  local {d['local_precision']:.3f}  "
          f"relational {d['relational_precision']:.3f}")
    print(f"                                 evictions        local {d['local_evictions']:.0f}  "
          f"relational {d['relational_evictions']:.0f}")
    print(f"                                 return           local {d['local_return']:.1f}  "
          f"relational {d['relational_return']:.1f}   gap {d['return_gap']:+.1f} "
          f"[{d['return_gap_ci'][0]:+.1f}, {d['return_gap_ci'][1]:+.1f}]")
    sig = res["detection_signal"]
    print(f"  DETECTION SIGNAL (random atk)  P(compromised | suspicious) "
          f"{sig['p_comp_given_suspicion']:.3f}   + uplink flow "
          f"{sig['p_comp_given_suspicion_and_uplink_flow']:.3f}")
    ok = a["gap_ci"][0] >= 0.30
    print(f"  verdict: attacker gap {'>= 0.30 (env rewards relational reasoning)' if ok else 'below 0.30 — tune the env before a long run'}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="relational", help="legacy | procedural | relational")
    p.add_argument("--env-set", default="", help="overrides, e.g. background_noise=0.1,max_steps=50")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--json", default=None, help="also write the result here")
    args = p.parse_args()
    res = run(get_env_config(args.env, args.env_set or None), args.episodes)
    report(res)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
