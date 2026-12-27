"""Static-opponent check (the aside before the 2x2): does each encoder, in each
role, learn to beat a FIXED opponent?

  <env>_static_defender/   learning attacker vs a defender that always NOOPs
  <env>_static_attacker/   learning defender vs the scripted graph-aware attacker

Per role and encoder (the LEARNING side's encoder), across seeds:
  last-K win rate of the learning side (mean, 95% bootstrap CI over seeds),
  final eval win rate, and the first eval step it reached the target (0.95).
The 2x2 is worth running once every row passes.

  python -m cyberbattle.scripts.static_report --env relational
Writes logs/<env>_static_report.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from ..eval.metrics import mean_ci

LOG_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")
MODES = {"static_defender": ("attacker", "attacker_encoder"),
         "static_attacker": ("defender", "defender_encoder")}


def load(log_dir, mode):
    """encoder -> list of (steps, learning-side win rate per eval) across seeds."""
    role, enc_key = MODES[mode]
    out = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(log_dir, "history_*.json"))):
        with open(path) as f:
            d = json.load(f)
        h = d["history"]
        atk_win = np.array(h["attacker_winrate_eval"], dtype=float)
        win = atk_win if role == "attacker" else 1.0 - atk_win
        out[d[enc_key]].append((np.array(h["step"]), win))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="relational")
    p.add_argument("--last-k", type=int, default=5)
    p.add_argument("--target", type=float, default=0.95)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    report, ok_all = {}, True
    print(f"learning side's win rate vs a static opponent (target {args.target:.2f})")
    print(f"{'role':9s} {'encoder':9s} {'n':>2s}  {'last-K [95% CI]':>22s}  {'final':>6s}  "
          f"{'first step >= target (per seed)':s}")
    for mode, (role, _) in MODES.items():
        log_dir = os.path.join(LOG_ROOT, f"{args.env}_{mode}")
        runs = load(log_dir, mode) if os.path.isdir(log_dir) else {}
        if not runs:
            print(f"{role:9s} (no runs in {log_dir})")
            ok_all = False
            continue
        for enc, seeds in sorted(runs.items()):
            lastk = np.array([w[-args.last_k:].mean() for _, w in seeds])
            final = np.array([w[-1] for _, w in seeds])
            first = [int(s[np.argmax(w >= args.target)]) if (w >= args.target).any() else None
                     for s, w in seeds]
            lo, hi = mean_ci(lastk, rng)
            ok = bool(lastk.mean() >= args.target)
            ok_all &= ok
            report[f"{role}|{enc}"] = {"n_seeds": len(seeds), "last_k_mean": float(lastk.mean()),
                                       "last_k_ci95": [lo, hi], "final_mean": float(final.mean()),
                                       "first_step_at_target": first, "pass": ok}
            print(f"{role:9s} {enc:9s} {len(seeds):2d}  {lastk.mean():.3f} [{lo:.3f}, {hi:.3f}]  "
                  f"{final.mean():6.3f}  {first}{'' if ok else '   <- below target'}")
    print("\nall roles/encoders at target: " + ("YES - ready for the 2x2" if ok_all else "no"))
    out = os.path.join(LOG_ROOT, f"{args.env}_static_report.json")
    with open(out, "w") as f:
        json.dump({"target": args.target, "last_k": args.last_k, "rows": report,
                   "all_pass": ok_all}, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
