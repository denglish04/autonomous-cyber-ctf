"""Aggregate run histories (logs/history_*.json) into the poster figures and a
summary table: attacker win-rate learning curves and defender detection
precision/recall, GNN vs MLP, with mean +/- spread across the 5 seeds.

matplotlib only (no torch needed), so this runs after training to make figures.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load_histories(log_dir):
    runs = defaultdict(list)   # encoder -> list of history dicts
    for path in sorted(glob.glob(os.path.join(log_dir, "history_*.json"))):
        with open(path) as f:
            d = json.load(f)
        runs[d["encoder"]].append(d["history"])
    return runs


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


def plot(runs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"gnn": "#2b6cb0", "mlp": "#dd6b20"}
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
            ax.plot(steps, m, label=f"{enc} (n={mat.shape[0]})", color=c, lw=2)
            ax.fill_between(steps, m - sd, m + sd, color=c, alpha=0.2)
        ax.set_title(title); ax.set_xlabel("environment steps"); ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3); ax.legend()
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
    p.add_argument("--out-dir", default=os.path.join(log_default, "figures"))
    args = p.parse_args()

    runs = load_histories(args.log_dir)
    if not any(runs.values()):
        print(f"no history_*.json found in {args.log_dir}; run training first.")
        return
    summ = summarize(runs)
    print("\n=== Final-step summary (mean +/- std across seeds) ===")
    for enc, s in summ.items():
        w = s["attacker_winrate_eval"]; pr = s["det_precision"]; rc = s["det_recall"]
        print(f"{enc:4s}  attacker-win {w['final_mean']:.3f}+/-{w['final_std']:.3f}  "
              f"det-P {pr['final_mean']:.3f}  det-R {rc['final_mean']:.3f}")
    with open(os.path.join(args.log_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    plot(runs, args.out_dir)


if __name__ == "__main__":
    main()
