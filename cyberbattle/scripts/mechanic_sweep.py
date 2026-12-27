"""Mechanic-by-mechanic env design check (dose-response, nothing trained).

Runs the scripted local-vs-relational check of `relational_gap.py` on:
  legacy              mrk_3's fixed network
  procedural          random networks only
  procedural+<m>      random networks + ONE mechanic m (each of env_config.MECHANICS)
  relational          random networks + every mechanic
  relational-<m>      every mechanic EXCEPT m (leave-one-out: mechanics interact, so
                      one-at-a-time alone understates what each contributes)
and tabulates, per env, how much a graph-aware scripted policy beats a node-only
one: the attacker win-rate gap (vs a passive defender) with its 95% paired
bootstrap CI, the defender's block precision local vs relational, and the
detection signal P(compromised | suspicious) without / with uplink flow.

  python -m cyberbattle.scripts.mechanic_sweep --episodes 1000 --jobs 8
Writes logs/mechanic_sweep.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

from ..env.env_config import MECHANICS, get_env_config

LOG_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")

# a mechanic switched on alone needs a value; background_noise is a probability
ON_VALUE = {"background_noise": "0.08"}


def env_list():
    envs = [("legacy", "legacy", None), ("procedural", "procedural", None)]
    for m in MECHANICS:
        envs.append((f"procedural+{m}", "procedural", f"{m}={ON_VALUE.get(m, '1')}"))
    envs.append(("relational", "relational", None))
    for m in MECHANICS:
        envs.append((f"relational-{m}", "relational", f"{m}=0"))
    return envs


def _one(args):
    name, preset, overrides, episodes = args
    from .relational_gap import run
    res = run(get_env_config(preset, overrides), episodes)
    res["label"] = name
    print(f"  done {name}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", default=os.path.join(LOG_ROOT, "mechanic_sweep.json"))
    args = p.parse_args()

    tasks = [(n, pr, ov, args.episodes) for n, pr, ov in env_list()]
    print(f"{len(tasks)} envs x {args.episodes} episodes per scripted policy, jobs={args.jobs}")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as ex:
        results = list(ex.map(_one, tasks))

    print(f"\n{'env':32s} {'atk local':>9s} {'atk rel':>8s} {'gap [95% CI]':>24s}  "
          f"{'blk-P loc':>9s} {'blk-P rel':>9s}  {'P(c|s)':>6s} {'+flow':>6s}")
    for r in results:
        a, d, s = r["attacker"], r["defender"], r["detection_signal"]
        lo, hi = a["gap_ci"]
        print(f"{r['label']:32s} {a['local_win']:9.3f} {a['relational_win']:8.3f} "
              f"{a['gap']:+8.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"{d['local_precision']:9.3f} {d['relational_precision']:9.3f}  "
              f"{s['p_comp_given_suspicion']:6.3f} "
              f"{s['p_comp_given_suspicion_and_uplink_flow']:6.3f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"episodes": args.episodes, "results": results}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
