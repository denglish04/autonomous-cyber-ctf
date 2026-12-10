"""Aggregate run histories (logs/history_*.json) into the poster figures and a
summary table: attacker win-rate learning curves and defender detection
precision/recall per attacker-defender encoder matchup, mean +/- spread across seeds.

Only complete matchups are plotted: a matchup with fewer seeds than the most-seeded
one is dropped (a run cut short), and `--exclude gnn-mlp,...` drops matchups by name.

matplotlib only (no torch needed), so this runs after training to make figures.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def _norm(label):
    """Same-encoder runs are labelled 'gnn'/'mlp'; key everything as '<atk>-<def>'."""
    return label if "-" in label else f"{label}-{label}"


def display_name(label):
    atk, dfn = _norm(label).split("-")
    return f"{atk.upper()} atk vs {dfn.upper()} def"


def load_histories(log_dir, exclude=(), complete_only=True):
    runs = defaultdict(list)   # '<atk>-<def>' -> list of history dicts
    for path in sorted(glob.glob(os.path.join(log_dir, "history_*.json"))):
        with open(path) as f:
            d = json.load(f)
        runs[_norm(d["encoder"])].append(d["history"])
    for name in exclude:
        if runs.pop(_norm(name), None) is not None:
            print(f"excluded {name}")
    if complete_only and runs:
        full = max(len(hs) for hs in runs.values())
        for name in [k for k, hs in runs.items() if len(hs) < full]:
            print(f"dropped incomplete {name} ({len(runs[name])}/{full} seeds)")
            del runs[name]
    return dict(runs)


def _stack(histories, key):
    """Stack a metric across seeds on the common step grid -> (steps, [S, T])."""
    steps = histories[0]["step"]
    T = len(steps)
    rows = [h[key][:T] for h in histories if len(h[key]) >= T]
    return np.array(steps), np.array(rows, dtype=float)


def summarize(runs):
    out = {}
    for enc, hs in runs.items():
        if not hs:
            continue
        s = {}
        for key in ("attacker_winrate_eval", "det_precision", "det_recall",
                    "episode_len_eval"):
            steps, mat = _stack(hs, key)
            s[key] = {"steps": steps.tolist(),
                      "mean": mat.mean(0).tolist(),
                      "std": mat.std(0).tolist(),
                      "final_mean": float(mat[:, -1].mean()),
                      "final_std": float(mat[:, -1].std())}
        out[enc] = s
    return out


def print_matchup_table(summ):
    """2x2 final attacker win rate: rows = attacker encoder, cols = defender.
    Matchups that were not run (or were excluded) show as '--'."""
    encs = ("gnn", "mlp")
    print("\n=== Final attacker win rate (rows: attacker, cols: defender) ===")
    print("atk\\def " + "".join(f"{d:>16s}" for d in encs))
    for a in encs:
        cells = []
        for d in encs:
            s = summ.get(f"{a}-{d}")
            if s is None:
                cells.append("--".rjust(16))
                continue
            w = s["attacker_winrate_eval"]
            cells.append(f"{w['final_mean']:.3f}+/-{w['final_std']:.3f}".rjust(16))
        print(f"{a:8s} " + "".join(cells))


def plot(runs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # matchup labels are <attacker>-<defender>; gnn/mlp = same encoder on both
    colors = {"gnn-gnn": "#2b6cb0", "mlp-mlp": "#dd6b20",
              "gnn-mlp": "#38a169", "mlp-gnn": "#805ad5"}
    panels = [("attacker_winrate_eval", "Attacker win rate"),
              ("det_precision", "Defender detection precision"),
              ("det_recall", "Defender detection recall")]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (key, title) in zip(axes, panels):
        for enc, hs in runs.items():
            if not hs:
                continue
            steps, mat = _stack(hs, key)
            m, sd = mat.mean(0), mat.std(0)
            c = colors.get(enc, None)
            ax.plot(steps, m, label=f"{display_name(enc)} (n={mat.shape[0]})", color=c, lw=2)
            ax.fill_between(steps, m - sd, m + sd, color=c, alpha=0.2)
        ax.set_title(title); ax.set_xlabel("environment steps"); ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "learning_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    log_default = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")
    p.add_argument("--log-dir", default=log_default)
    p.add_argument("--out-dir", default=None, help="default: <log-dir>/figures")
    p.add_argument("--exclude", default="", help="comma list of matchups to leave out, e.g. gnn-mlp")
    p.add_argument("--keep-incomplete", action="store_true",
                   help="also plot matchups with fewer seeds than the rest")
    args = p.parse_args()
    args.out_dir = args.out_dir or os.path.join(args.log_dir, "figures")

    exclude = [e.strip() for e in args.exclude.split(",") if e.strip()]
    runs = load_histories(args.log_dir, exclude, complete_only=not args.keep_incomplete)
    if not any(runs.values()):
        print(f"no history_*.json found in {args.log_dir}; run training first.")
        return
    summ = summarize(runs)
    print("\n=== Final-step summary (mean +/- std across seeds) ===")
    for enc, s in summ.items():
        w = s["attacker_winrate_eval"]; pr = s["det_precision"]; rc = s["det_recall"]
        print(f"{display_name(enc):22s}  attacker-win {w['final_mean']:.3f}+/-{w['final_std']:.3f}  "
              f"det-P {pr['final_mean']:.3f}  det-R {rc['final_mean']:.3f}")
    print_matchup_table(summ)
    with open(os.path.join(args.log_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    plot(runs, args.out_dir)


if __name__ == "__main__":
    main()
