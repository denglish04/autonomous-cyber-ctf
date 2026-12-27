"""Frozen cross-play tournament.

Independent-DQN self-play cycles, so a run's end-of-training win rate depends
partly on where in its cycle it stopped, and on the one opponent it co-trained
with. This takes the FINAL policies of every run (<log-dir>/ckpt_*.pt), freezes
them, and plays every trained attacker against every trained defender from OTHER
runs, plus a uniform-random agent on each side, greedy, no learning, on a fixed
set of maps (the same maps for every matchup).

Results, aggregated by encoder kind (ladder kinds and 'random'):
  matrix      attacker win rate per (attacker kind, defender kind); the unit is the
              attacker checkpoint (its mean over defenders of that kind), with a
              95% bootstrap CI over attacker checkpoints
  attackers   each attacker kind vs ALL trained defenders  (higher = stronger)
  defenders   attacker win rate against each defender kind (lower = stronger)

Writes <log-dir>/crossplay.json and <log-dir>/figures/crossplay_matrix.png.

  python -m cyberbattle.eval.crossplay --log-dir logs/relational --episodes 10 --jobs 8
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .play import (RANDOM, EVAL_SEED, boot_ci, checkpoint_meta, find_checkpoints,
                   load_policy, make_env, play, set_threads, shared_env)

LOG_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")


def _side(pid, role, topo, device, seed):
    if pid == RANDOM:
        from .heuristics import RandomPolicy
        return RANDOM, RandomPolicy(seed=seed)
    return load_policy(pid, role, topo, device)


def _attacker_worker(args):
    """One attacker (checkpoint path or RANDOM) vs every defender."""
    atk_id, def_ids, env_dict, episodes, device, n_threads = args
    set_threads(n_threads)
    from ..env.env_config import EnvConfig
    env = make_env(EnvConfig.from_dict(env_dict))
    atk_kind, atk = _side(atk_id, "attacker", env.topo, device, seed=1)
    rows = []
    for def_id in def_ids:
        if def_id == atk_id and def_id != RANDOM:   # skip the run's own co-trained opponent
            continue
        def_kind, dfn = _side(def_id, "defender", env.topo, device, seed=2)
        if hasattr(atk, "rng"):                     # random agents: same draws per matchup
            atk.rng = np.random.default_rng(1)
        wins = play(env, atk, dfn, episodes, EVAL_SEED)
        rows.append({"attacker": os.path.basename(atk_id), "defender": os.path.basename(def_id),
                     "attacker_kind": atk_kind, "defender_kind": def_kind,
                     "attacker_winrate": float(wins.mean())})
    print(f"  done attacker {os.path.basename(atk_id)} ({len(rows)} matchups)", flush=True)
    return rows


def aggregate(rows):
    """matrix[atk_kind][def_kind], plus per-kind strength, each with a bootstrap
    CI over attacker (or defender) checkpoints."""
    cell = defaultdict(lambda: defaultdict(list))      # (a,d) kind -> atk ckpt -> [wr]
    atk_all = defaultdict(lambda: defaultdict(list))   # a kind -> atk ckpt -> [wr vs trained]
    def_all = defaultdict(lambda: defaultdict(list))   # d kind -> def ckpt -> [wr vs trained]
    for r in rows:
        a, d = r["attacker_kind"], r["defender_kind"]
        cell[(a, d)][r["attacker"]].append(r["attacker_winrate"])
        if d != RANDOM:
            atk_all[a][r["attacker"]].append(r["attacker_winrate"])
        if a != RANDOM:
            def_all[d][r["defender"]].append(r["attacker_winrate"])

    def summ(per_unit):
        units = np.array([np.mean(v) for v in per_unit.values()])
        m, lo, hi = boot_ci(units)
        return {"mean": m, "ci95": [lo, hi], "n_units": len(units),
                "n_matchups": int(sum(len(v) for v in per_unit.values()))}

    return {"matrix": {f"{a}|{d}": summ(v) for (a, d), v in sorted(cell.items())},
            "attackers_vs_trained": {a: summ(v) for a, v in sorted(atk_all.items())},
            "defenders_vs_trained": {d: summ(v) for d, v in sorted(def_all.items())}}


def kind_order(kinds):
    from ..gnn.encoder import ENCODER_KINDS
    order = ["mlp", "mlp_id", "mlp_flat", "gnn", "gnn_deep"]
    order += [k for k in ENCODER_KINDS if k not in order]
    return [k for k in order + [RANDOM] if k in kinds]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-dir", default=os.path.join(LOG_ROOT, "relational"))
    p.add_argument("--out-dir", default=None, help="default: <log-dir>/figures")
    p.add_argument("--episodes", type=int, default=10, help="episodes (maps) per matchup")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--device", default="cpu", help="cpu is fastest for batch-1 inference")
    p.add_argument("--no-random", action="store_true", help="omit the random reference agents")
    args = p.parse_args()

    ckpts = find_checkpoints(args.log_dir)
    if not ckpts:
        print(f"no ckpt_*.pt in {args.log_dir}; run training first.")
        return
    env_cfg = shared_env([checkpoint_meta(c) for c in ckpts])
    ids = ckpts + ([] if args.no_random else [RANDOM])
    n_threads = max(1, (os.cpu_count() or 1) // max(1, args.jobs))
    tasks = [(a, ids, env_cfg.to_dict(), args.episodes, args.device, n_threads) for a in ids]
    print(f"{len(ckpts)} checkpoints ({env_cfg.name} env) -> {len(ids)} attackers x "
          f"{len(ids)} defenders, {args.episodes} maps each, jobs={args.jobs}")
    if args.jobs <= 1:
        results = [_attacker_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs,
                                 mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_attacker_worker, tasks))
    rows = [r for rs in results for r in rs]
    agg = aggregate(rows)

    print("\n=== Cross-play: attacker win rate by attacker kind (rows) x defender kind (cols) ===")
    kinds = kind_order({k for key in agg["matrix"] for k in key.split("|")})
    print(f"{'atk \\ def':>10s}" + "".join(f"{k:>12s}" for k in kinds))
    for a in kinds:
        line = f"{a:>10s}"
        for d in kinds:
            v = agg["matrix"].get(f"{a}|{d}")
            line += f"{v['mean']:12.3f}" if v else f"{'-':>12s}"
        print(line)
    print("\n=== Attacker strength vs all trained defenders (higher = stronger) ===")
    for k, v in agg["attackers_vs_trained"].items():
        print(f"  {k:10s} {v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  "
              f"(checkpoints={v['n_units']})")
    print("=== Attacker win rate vs each defender kind (lower = stronger defender) ===")
    for k, v in agg["defenders_vs_trained"].items():
        print(f"  {k:10s} {v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  "
              f"(checkpoints={v['n_units']})")

    out_json = os.path.join(args.log_dir, "crossplay.json")
    with open(out_json, "w") as f:
        json.dump({"env": env_cfg.to_dict(), "episodes": args.episodes, **agg,
                   "matchups": rows}, f, indent=2)
    print(f"wrote {out_json}")

    from .metrics import plot_matrix
    plot_matrix({k: v["mean"] for k, v in agg["matrix"].items()},
                args.out_dir or os.path.join(args.log_dir, "figures"), "crossplay_matrix.png",
                "Cross-play attacker win rate (frozen final policies)",
                cell_ci={k: v["ci95"] for k, v in agg["matrix"].items()},
                rows=kinds, cols=kinds)


if __name__ == "__main__":
    main()
