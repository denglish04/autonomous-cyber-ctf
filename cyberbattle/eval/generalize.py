"""Graph-size transfer: do the trained policies still work on BIGGER networks than
any they trained on?

Only size-agnostic encoders (gnn, gnn_deep, mlp: same weights on any number of
nodes) can be rebuilt on a bigger layout; mlp_id / mlp_flat have weights tied to
the training node count, so their sides are skipped (reported, not hidden).

Each policy is evaluated at the TRAINING size and on each bigger size, against
fixed, size-independent opponents on the same held-out maps:
  attacker side   vs random defender, vs scripted graph-aware defender
  defender side   vs random attacker, vs scripted graph-aware attacker
                  (reported as attacker win rate: lower = better defence)
  co-trained pair the run's own attacker vs its own defender
Per encoder kind: mean over checkpoints with a 95% bootstrap CI, and the change
from training size (big minus train).

Bigger sizes scale the number of core switches (training: n_core 3-5), e.g.
  python -m cyberbattle.eval.generalize --log-dir logs/relational --sizes 6-8,9-12
Writes <log-dir>/generalize.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from .play import (EVAL_SEED, boot_ci, checkpoint_meta, find_checkpoints, load_policy,
                   make_env, play, set_threads, shared_env)

LOG_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")

MATCHUPS = ("atk_vs_random", "atk_vs_scripted", "random_vs_def", "scripted_vs_def", "pair")


def size_configs(train_cfg, sizes):
    """[(label, EnvConfig)], training size first. Bigger sizes change n_core only;
    the padded layout grows with it (n_max / t_max re-derived)."""
    out = [(f"train n_core {train_cfg.n_core[0]}-{train_cfg.n_core[1]}", train_cfg)]
    for s in sizes:
        lo, _, hi = s.partition("-")
        nc = (int(lo), int(hi or lo))
        out.append((f"n_core {nc[0]}-{nc[1]}",
                    replace(train_cfg, n_core=nc, n_max=None, t_max=None)))
    return out


def _worker(args):
    path, cfgs, episodes, n_threads = args
    set_threads(n_threads)
    from ..env.env_config import EnvConfig
    from ..gnn.encoder import SIZE_AGNOSTIC
    from ..graph_state.feature_schema import N_DEFENDER_ACTION_TYPES  # noqa: F401
    from .heuristics import RandomPolicy, RelationalAttacker, RelationalDefender

    meta = checkpoint_meta(path)
    a_ok = meta["attacker_encoder"] in SIZE_AGNOSTIC
    d_ok = meta["defender_encoder"] in SIZE_AGNOSTIC
    res = {"checkpoint": os.path.basename(path), "attacker_kind": meta["attacker_encoder"],
           "defender_kind": meta["defender_encoder"], "sizes": {}}
    for label, cd in cfgs:
        env = make_env(EnvConfig.from_dict(cd))
        tid = [env.topo.index[n] for n in env.topo.attackable]
        r = {"n_nodes": env.topo.n_nodes}
        atk = load_policy(path, "attacker", env.topo)[1] if a_ok else None
        dfn = load_policy(path, "defender", env.topo)[1] if d_ok else None
        if atk is not None:
            r["atk_vs_random"] = play(env, atk, RandomPolicy(seed=2), episodes).mean()
            r["atk_vs_scripted"] = play(env, atk, RelationalDefender(tid, seed=1),
                                        episodes).mean()
        if dfn is not None:
            r["random_vs_def"] = play(env, RandomPolicy(seed=1), dfn, episodes).mean()
            r["scripted_vs_def"] = play(env, RelationalAttacker(tid, seed=1), dfn,
                                        episodes).mean()
        if atk is not None and dfn is not None:
            r["pair"] = play(env, atk, dfn, episodes).mean()
        res["sizes"][label] = {k: float(v) for k, v in r.items()}
    print(f"  done {res['checkpoint']}", flush=True)
    return res


def aggregate(results, size_labels):
    """kind -> matchup -> size -> {mean, ci95, n}, plus 'delta' (size minus train)
    with a CI over checkpoints. Attacker-side matchups group by attacker kind,
    defender-side by defender kind, the pair by '<atk>-<def>'."""
    side = {"atk_vs_random": "attacker_kind", "atk_vs_scripted": "attacker_kind",
            "random_vs_def": "defender_kind", "scripted_vs_def": "defender_kind"}
    vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    train = size_labels[0]
    for r in results:
        for m in MATCHUPS:
            if m not in r["sizes"][train]:
                continue
            kind = (f"{r['attacker_kind']}-{r['defender_kind']}" if m == "pair"
                    else r[side[m]])
            for s in size_labels:
                vals[kind][m][s].append(r["sizes"][s][m])
    out = {}
    for kind, per_m in sorted(vals.items()):
        out[kind] = {}
        for m, per_s in per_m.items():
            base = np.array(per_s[train])
            out[kind][m] = {}
            for s in size_labels:
                v = np.array(per_s[s])
                mean, lo, hi = boot_ci(v)
                entry = {"mean": mean, "ci95": [lo, hi], "n": len(v)}
                if s != train:
                    dm, dlo, dhi = boot_ci(v - base)
                    entry["delta_vs_train"] = {"mean": dm, "ci95": [dlo, dhi]}
                out[kind][m][s] = entry
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-dir", default=os.path.join(LOG_ROOT, "relational"))
    p.add_argument("--sizes", default="6-8,9-12", help="comma list of n_core ranges")
    p.add_argument("--episodes", type=int, default=50, help="held-out maps per matchup")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    from ..gnn.encoder import SIZE_AGNOSTIC
    ckpts = find_checkpoints(args.log_dir)
    if not ckpts:
        print(f"no ckpt_*.pt in {args.log_dir}; run training first.")
        return
    metas = [checkpoint_meta(c) for c in ckpts]
    train_cfg = shared_env(metas)
    if not train_cfg.procedural:
        raise SystemExit("graph-size transfer needs a procedural env (legacy is one fixed graph)")
    use = [c for c, m in zip(ckpts, metas)
           if m["attacker_encoder"] in SIZE_AGNOSTIC or m["defender_encoder"] in SIZE_AGNOSTIC]
    skipped = sorted({m["condition"] for c, m in zip(ckpts, metas) if c not in use})
    if skipped:
        print(f"skipping (not size-agnostic: weights tied to the training node count): "
              f"{', '.join(skipped)}")
    cfgs = size_configs(train_cfg, [s for s in args.sizes.split(",") if s.strip()])
    labels = [l for l, _ in cfgs]
    for l, c in cfgs:
        e = make_env(c)
        print(f"  size '{l}': padded layout {e.topo.n_nodes} nodes / {e.topo.n_targets} targets")
    cfg_dicts = [(l, c.to_dict()) for l, c in cfgs]
    n_threads = max(1, (os.cpu_count() or 1) // max(1, args.jobs))
    tasks = [(c, cfg_dicts, args.episodes, n_threads) for c in use]
    print(f"{len(use)} checkpoints x {len(cfgs)} sizes x {args.episodes} maps, jobs={args.jobs}")
    if args.jobs <= 1:
        results = [_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs,
                                 mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_worker, tasks))
    agg = aggregate(results, labels)

    names = {"atk_vs_random": "attacker vs random defender (atk win, higher=better)",
             "atk_vs_scripted": "attacker vs scripted defender (atk win, higher=better)",
             "random_vs_def": "random attacker vs defender (atk win, LOWER=better)",
             "scripted_vs_def": "scripted attacker vs defender (atk win, LOWER=better)",
             "pair": "co-trained attacker vs defender (atk win)"}
    for m in MATCHUPS:
        rows = [(k, v[m]) for k, v in agg.items() if m in v]
        if not rows:
            continue
        print(f"\n=== {names[m]} ===")
        print(f"{'kind':22s}" + "".join(f"{l:>30s}" for l in labels))
        for k, per_s in rows:
            line = f"{k:22s}"
            for l in labels:
                e = per_s[l]
                cell = f"{e['mean']:.3f}"
                if "delta_vs_train" in e:
                    cell += f" ({e['delta_vs_train']['mean']:+.3f})"
                line += f"{cell:>30s}"
            print(line)
    out = os.path.join(args.log_dir, "generalize.json")
    with open(out, "w") as f:
        json.dump({"train_env": train_cfg.to_dict(), "sizes": labels,
                   "size_envs": {l: c for l, c in cfg_dicts}, "episodes": args.episodes,
                   "eval_seed": EVAL_SEED, "skipped_conditions": skipped,
                   "aggregate": agg, "per_checkpoint": results}, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
