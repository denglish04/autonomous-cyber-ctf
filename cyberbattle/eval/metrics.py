"""Aggregate run histories (<log-dir>/history_*.json) into the summary tables and
figures for the two mrk_4 designs:

  2x2     attacker encoder x defender encoder (config.CONDITIONS: gnn_deep vs mlp)
  ladder  same encoder on both sides (config.LADDER: mlp, mlp_id, mlp_flat, gnn, gnn_deep)

Per condition, across seeds:
  * final-step value (mean +/- std): noisy, kept for reference
  * last-K value: each seed's mean over its last K evals, then mean and a 95%
    bootstrap CI across seeds. Self-play win rates cycle, so this is the number
    to quote.

Factorial effects on the last-K attacker win rate W (G = gnn_deep, M = mlp):
  attacker_gnn_effect = mean(W[G-*]) - mean(W[M-*])   (>0: graph helps the attacker)
  defender_gnn_effect = mean(W[*-M]) - mean(W[*-G])   (>0: graph helps the defender)
  interaction         = (W[G-G] - W[G-M]) - (W[M-G] - W[M-M])
with CIs from resampling seeds independently within each cell.

matplotlib only (no torch), so this runs any time training has written histories.

  python -m cyberbattle.eval.metrics --log-dir logs/relational
Writes <log-dir>/summary.json and <log-dir>/figures/*.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from ..training.config import CONDITIONS, LADDER

METRICS = ("attacker_winrate_eval", "attacker_winrate_vs_passive", "det_precision",
           "det_recall", "episode_len_eval")
N_BOOT = 10_000
LOG_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")


def norm(label):
    """'gnn' -> 'gnn-gnn' (same-encoder runs are saved under the bare name)."""
    return label if "-" in label else f"{label}-{label}"


def factorial_encoders():
    """(G, M): the two encoders crossed in the 2x2 (from config.CONDITIONS)."""
    encs = sorted({e for c in CONDITIONS for e in norm(c).split("-")})
    assert len(encs) == 2, CONDITIONS
    g = next(e for e in encs if e.startswith("gnn"))
    return g, next(e for e in encs if e != g)


def load_histories(log_dir):
    runs = defaultdict(list)   # '<atk>-<def>' -> list of history dicts (one per seed)
    for path in sorted(glob.glob(os.path.join(log_dir, "history_*.json"))):
        with open(path) as f:
            d = json.load(f)
        runs[norm(d["encoder"])].append(d["history"])
    return dict(runs)


def _stack(histories, key):
    """Stack a metric across seeds on the common step grid -> (steps, [S, T])."""
    T = min(len(h["step"]) for h in histories)
    return (np.array(histories[0]["step"][:T]),
            np.array([h[key][:T] for h in histories], dtype=float))


def mean_ci(x, rng, n_boot=N_BOOT):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(runs, k=5, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for cond, hs in sorted(runs.items()):
        s = {"n_seeds": len(hs)}
        for key in METRICS:
            if not all(key in h for h in hs):   # older histories lack newer metrics
                continue
            steps, mat = _stack(hs, key)
            lk = mat[:, -k:].mean(axis=1)
            lo, hi = mean_ci(lk, rng)
            s[key] = {"steps": steps.tolist(), "mean": mat.mean(0).tolist(),
                      "std": mat.std(0).tolist(),
                      "final_mean": float(mat[:, -1].mean()),
                      "final_std": float(mat[:, -1].std()),
                      "last_k": k, "last_k_per_seed": lk.tolist(),
                      "last_k_mean": float(lk.mean()), "last_k_std": float(lk.std()),
                      "last_k_ci95": [lo, hi]}
        out[cond] = s
    return out


def factorial_effects(summary, key="attacker_winrate_eval", seed=0):
    """Main effects + interaction with bootstrap CIs; None if a 2x2 cell is missing."""
    G, M = factorial_encoders()
    cells = {"gg": f"{G}-{G}", "gm": f"{G}-{M}", "mg": f"{M}-{G}", "mm": f"{M}-{M}"}
    if not all(c in summary for c in cells.values()):
        return None
    vals = {n: np.array(summary[c][key]["last_k_per_seed"]) for n, c in cells.items()}

    def effects(m):
        return {"attacker_gnn_effect": (m["gg"] + m["gm"]) / 2 - (m["mg"] + m["mm"]) / 2,
                "defender_gnn_effect": (m["gm"] + m["mm"]) / 2 - (m["gg"] + m["mg"]) / 2,
                "interaction": (m["gg"] - m["gm"]) - (m["mg"] - m["mm"])}

    point = effects({n: v.mean() for n, v in vals.items()})
    rng = np.random.default_rng(seed)
    boots = defaultdict(list)
    for _ in range(N_BOOT):
        m = {n: v[rng.integers(0, len(v), size=len(v))].mean() for n, v in vals.items()}
        for name, val in effects(m).items():
            boots[name].append(val)
    return {name: {"estimate": float(point[name]),
                   "ci95": [float(np.percentile(boots[name], 2.5)),
                            float(np.percentile(boots[name], 97.5))]}
            for name in point}


def detection_by_defender(summary):
    """Last-K detection P/R pooled over the 2x2 by defender encoder (G minus M)."""
    G, M = factorial_encoders()
    conds = [norm(c) for c in CONDITIONS]
    out = {}
    for key in ("det_precision", "det_recall"):
        by = {}
        for d in (G, M):
            v = [x for c in conds if c in summary and c.endswith(f"-{d}")
                 for x in summary[c][key]["last_k_per_seed"]]
            if v:
                by[d] = float(np.mean(v))
        if len(by) == 2:
            out[key] = {**by, "gnn_minus_mlp": by[G] - by[M]}
    return out


def ladder_table(summary):
    """Per ladder encoder: last-K win rate, detection P/R (mean + CI)."""
    out = {}
    for enc in LADDER:
        s = summary.get(norm(enc))
        if s is None:
            continue
        out[enc] = {k: {"mean": s[k]["last_k_mean"], "ci95": s[k]["last_k_ci95"]}
                    for k in ("attacker_winrate_eval", "det_precision", "det_recall")}
        out[enc]["n_seeds"] = s["n_seeds"]
    return out


# ---- figures ---------------------------------------------------------------- #
# Reference palette (dataviz skill, references/palette.md): categorical slots in
# fixed order, one per encoder so an encoder keeps its colour in every figure;
# line dash = defender encoder in the 2x2; marker = encoder (identity is never
# colour alone); sequential blue ramp for heatmaps.
ENC_ORDER = ("mlp", "mlp_id", "mlp_flat", "gnn", "gnn_deep")
ENC_COLOR = dict(zip(ENC_ORDER, ("#f47230", "#f2a600", "#ee7fac", "#00b894", "#257de0")))
ENC_MARK = dict(zip(ENC_ORDER, ("o", "s", "D", "^", "v")))
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def display(cond):
    a, d = norm(cond).split("-")
    return a if a == d else f"{a} atk vs {d} def"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"wrote {path}")
    return path


def plot_curves(runs, conds, out_dir, filename, title, dashed_defender=None):
    """dashed_defender: draw runs whose defender is this encoder dashed (2x2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [norm(c) for c in conds if norm(c) in runs]
    if not conds:
        return None
    panels = [("attacker_winrate_eval", "Attacker win rate (eval)"),
              ("det_precision", "Detection precision"),
              ("det_recall", "Detection recall")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (key, sub) in zip(axes, panels):
        for c in conds:
            a, d = c.split("-")
            steps, mat = _stack(runs[c], key)
            m, sd = mat.mean(0), mat.std(0)
            dash = (0, (4, 2)) if d == dashed_defender else "-"
            ax.plot(steps, m, color=ENC_COLOR.get(a, INK2), ls=dash, lw=2,
                    marker=ENC_MARK.get(a, "o"), ms=5, markevery=max(1, len(steps) // 6),
                    label=f"{display(c)} (n={mat.shape[0]})")
            ax.fill_between(steps, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1),
                            color=ENC_COLOR.get(a, INK2), alpha=0.10, lw=0)
        ax.set_title(sub, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("environment steps", color=INK2)
        ax.set_ylim(-0.02, 1.02)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    path = _save(fig, out_dir, filename)
    plt.close(fig)
    return path


def plot_defender_gap(runs, conds, out_dir, filename="defender_gap_2x2.png"):
    """One panel per 2x2 cell: attacker win rate vs the trained defender (solid) and
    vs a passive defender (dashed), per seed (thin) and mean (thick). The shaded gap
    is what the trained defender takes away; a low dashed line means the attacker
    itself never learned to attack."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    G, M = factorial_encoders()
    order = [f"{G}-{G}", f"{G}-{M}", f"{M}-{G}", f"{M}-{M}"]
    cells = [c for c in order if c in runs]
    if not cells:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, order):
        if c not in runs:
            ax.set_visible(False)
            continue
        a, d = c.split("-")
        col = ENC_COLOR.get(a, INK2)
        steps, win = _stack(runs[c], "attacker_winrate_eval")
        _, pas = _stack(runs[c], "attacker_winrate_vs_passive")
        for i in range(win.shape[0]):
            ax.plot(steps, win[i], color=col, lw=0.8, alpha=0.35)
            ax.plot(steps, pas[i], color=INK2, lw=0.8, alpha=0.35, ls=(0, (4, 2)))
        mw, mp = win.mean(0), pas.mean(0)
        ax.fill_between(steps, mw, mp, where=mp >= mw, color=col, alpha=0.12, lw=0)
        ax.plot(steps, mp, color=INK2, lw=2, ls=(0, (4, 2)), label="vs passive defender")
        ax.plot(steps, mw, color=col, lw=2.2, marker=ENC_MARK.get(a, "o"), ms=4,
                label="vs trained defender")
        ax.set_title(f"attacker {a}  /  defender {d}   (n={win.shape[0]})",
                     color=INK, fontsize=10, loc="left")
        ax.set_ylim(-0.02, 1.02)
        _style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("environment steps", color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("attacker win rate (eval)", color=INK2)
    fig.suptitle("Attacker win rate: vs its trained opponent (solid) and vs a passive "
                 "defender (dashed); shaded = what the defender prevents",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path = _save(fig, out_dir, filename)
    plt.close(fig)
    return path


def plot_ladder(table, out_dir, filename="ladder.png"):
    """Last-K attacker win rate per ladder encoder, mean with 95% CI whiskers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    encs = [e for e in ENC_ORDER if e in table]
    if not encs:
        return None
    fig, ax = plt.subplots(figsize=(1.3 * len(encs) + 2, 3.8))
    for i, e in enumerate(encs):
        v = table[e]["attacker_winrate_eval"]
        lo, hi = v["ci95"]
        ax.bar(i, v["mean"], width=0.6, color=ENC_COLOR[e], edgecolor="white", lw=2)
        ax.errorbar(i, v["mean"], yerr=[[v["mean"] - lo], [hi - v["mean"]]],
                    color=INK, capsize=4, lw=1.2)
        ax.text(i, hi + 0.03, f"{v['mean']:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(encs)), encs)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("attacker win rate (last-K evals)", color=INK2)
    ax.set_title("Encoder ladder: same encoder on both agents (mean, 95% CI over seeds)",
                 color=INK, fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    path = _save(fig, out_dir, filename)
    plt.close(fig)
    return path


def plot_matrix(cell_values, out_dir, filename, title, cell_ci=None, rows=None, cols=None,
                row_label="attacker", col_label="defender"):
    """Heatmap of values in [0,1]; keys 'row|col'. rows/cols fix the order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    keys = [k.split("|") for k in cell_values]
    rows = [r for r in (rows or sorted({r for r, _ in keys})) if any(r == a for a, _ in keys)]
    cols = [c for c in (cols or sorted({c for _, c in keys})) if any(c == d for _, d in keys)]
    M = np.full((len(rows), len(cols)), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            M[i, j] = cell_values.get(f"{r}|{c}", np.nan)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 2, 1.2 * len(rows) + 1.4))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = M[i, j]
            if np.isnan(v):
                continue
            txt = f"{v:.2f}"
            if cell_ci and f"{r}|{c}" in cell_ci:
                lo, hi = cell_ci[f"{r}|{c}"]
                txt += f"\n[{lo:.2f}, {hi:.2f}]"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 else INK)
    for j in range(len(cols) - 1):
        ax.axvline(j + 0.5, color="white", lw=2)
    for i in range(len(rows) - 1):
        ax.axhline(i + 0.5, color="white", lw=2)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(f"{col_label} encoder", color=INK2)
    ax.set_ylabel(f"{row_label} encoder", color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    path = _save(fig, out_dir, filename)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-dir", default=os.path.join(LOG_ROOT, "relational"))
    p.add_argument("--out-dir", default=None, help="default: <log-dir>/figures")
    p.add_argument("--last-k", type=int, default=5,
                   help="average each seed's last K evals (default 5)")
    args = p.parse_args()
    out_dir = args.out_dir or os.path.join(args.log_dir, "figures")
    runs = load_histories(args.log_dir)
    if not runs:
        print(f"no history_*.json in {args.log_dir}; run training first.")
        return
    K = args.last_k
    summ = summarize(runs, k=K)

    print(f"\n=== Per condition, across seeds; last-{K} = mean of each seed's last {K} evals ===")
    print(f"{'condition':28s} {'n':>2s}  {'atk-win final':>13s}  {'atk-win last-K [95% CI]':>25s}"
          f"  {'vs passive':>10s}  {'det-P':>6s}  {'det-R':>6s}")
    for cond, s in summ.items():
        w = s["attacker_winrate_eval"]
        lo, hi = w["last_k_ci95"]
        vp = s.get("attacker_winrate_vs_passive")
        vps = f"{vp['last_k_mean']:10.3f}" if vp else f"{'-':>10s}"
        print(f"{display(cond):28s} {s['n_seeds']:2d}  "
              f"{w['final_mean']:.3f}+/-{w['final_std']:.3f}  "
              f"{w['last_k_mean']:.3f} [{lo:.3f}, {hi:.3f}]     {vps}  "
              f"{s['det_precision']['last_k_mean']:6.3f}  {s['det_recall']['last_k_mean']:6.3f}")
    seeds = {s["n_seeds"] for s in summ.values()}
    if len(seeds) > 1:
        print(f"  note: conditions have different seed counts {sorted(seeds)} (runs still going?)")

    eff = factorial_effects(summ)
    det = detection_by_defender(summ)
    G, M = factorial_encoders()
    if eff:
        print(f"\n=== 2x2 factorial effects on last-{K} attacker win rate "
              f"(G={G}, M={M}; 95% bootstrap CI) ===")
        notes = {"attacker_gnn_effect": "G attacker minus M attacker (>0: graph helps attacker)",
                 "defender_gnn_effect": "M defender minus G defender (>0: graph helps defender)",
                 "interaction": "(GG - GM) - (MG - MM)"}
        for name, e in eff.items():
            lo, hi = e["ci95"]
            flag = "" if lo <= 0 <= hi else "  *CI excludes 0*"
            print(f"  {name:20s} {e['estimate']:+.3f} [{lo:+.3f}, {hi:+.3f}]  {notes[name]}{flag}")
    else:
        print("\n(factorial effects need all 4 conditions of the 2x2)")
    if det:
        print(f"\n=== Detection by defender encoder, pooled over the 2x2 (last-{K}) ===")
        for key, v in det.items():
            print(f"  {key:14s} {G} {v[G]:.3f}  {M} {v[M]:.3f}  diff {v['gnn_minus_mlp']:+.3f}")
    lad = ladder_table(summ)
    if lad:
        print(f"\n=== Encoder ladder (same encoder both sides; last-{K}, 95% CI) ===")
        for enc, v in lad.items():
            w, dp, dr = (v[k] for k in ("attacker_winrate_eval", "det_precision", "det_recall"))
            print(f"  {enc:10s} n={v['n_seeds']}  atk-win {w['mean']:.3f} "
                  f"[{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}]  det-P {dp['mean']:.3f}  "
                  f"det-R {dr['mean']:.3f}")

    with open(os.path.join(args.log_dir, "summary.json"), "w") as f:
        json.dump({"conditions": summ, "factorial_effects": eff,
                   "factorial_encoders": [G, M], "detection_by_defender": det,
                   "ladder": lad, "last_k": K}, f, indent=2)
    print(f"wrote {os.path.join(args.log_dir, 'summary.json')}")
    plot_curves(runs, CONDITIONS, out_dir, "curves_2x2.png",
                f"2x2: attacker x defender encoder ({G} vs {M}); dashed = {M} defender",
                dashed_defender=M)
    plot_curves(runs, LADDER, out_dir, "curves_ladder.png", "Encoder ladder")
    plot_defender_gap(runs, CONDITIONS, out_dir)
    plot_ladder(lad, out_dir)
    two = {f"{norm(c).split('-')[0]}|{norm(c).split('-')[1]}": summ[norm(c)]
           for c in CONDITIONS if norm(c) in summ}
    if two:
        plot_matrix({k: s["attacker_winrate_eval"]["last_k_mean"] for k, s in two.items()},
                    out_dir, "winrate_2x2.png",
                    f"Attacker win rate, last {K} evals (mean [95% CI])",
                    cell_ci={k: s["attacker_winrate_eval"]["last_k_ci95"] for k, s in two.items()},
                    rows=[G, M], cols=[G, M])


if __name__ == "__main__":
    main()
