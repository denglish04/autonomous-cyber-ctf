"""Run the experiment matrix (encoder conditions x seeds) and save each run's
learning-curve history as JSON under logs/.

A condition is either `gnn` / `mlp` (same encoder on both agents) or an
`<attacker>-<defender>` matchup such as `gnn-mlp` (the defender's detector uses
the defender's encoder)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

from .config import RunConfig, CONDITIONS, SEEDS
from .self_play import run_selfplay

DEFAULT_OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")


def parse_condition(cond):
    """'gnn' -> ('gnn','gnn'); 'gnn-mlp' -> ('gnn','mlp')  (attacker, defender)."""
    parts = cond.split("-")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or any(p not in ("gnn", "mlp") for p in parts):
        raise ValueError(f"bad condition {cond!r}: use gnn, mlp, or <atk>-<def>")
    return parts[0], parts[1]


def run_one(encoder, seed, total_steps, out_dir, max_steps=200, eval_every=2500,
            eval_episodes=30, aux_detection=True, buffer_size=None, device="cpu",
            eps_decay_frac=0.8):
    atk_enc, def_enc = parse_condition(encoder)
    cfg = RunConfig(encoder=atk_enc, attacker_encoder=atk_enc, defender_encoder=def_enc,
                    seed=seed, total_steps=total_steps,
                    max_steps=max_steps, eval_every=eval_every,
                    eval_episodes=eval_episodes, aux_detection=aux_detection,
                    device=device)
    # epsilon reaches its floor at a fixed fraction of the run (0.8: 50k->40k, 100k->80k)
    cfg.dqn.eps_decay_steps = max(1, int(eps_decay_frac * total_steps))
    # keep the ring buffer from preallocating more than the run can fill
    cfg.dqn.buffer_size = buffer_size or min(cfg.dqn.buffer_size, total_steps + 1_000)
    t0 = time.time()
    result = run_selfplay(cfg)
    dur = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"history_{cfg.label}_seed{seed}.json")
    payload = {"encoder": cfg.label, "attacker_encoder": cfg.atk_enc,
               "defender_encoder": cfg.def_enc, "seed": seed, "total_steps": total_steps,
               "duration_s": dur, "history": result["history"],
               "det_restores": result["det_restores"],
               "dqn": asdict(cfg.dqn)}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  saved {path}  ({dur:.0f}s)")
    return path


def _worker(enc, seed, total_steps, out_dir, kw):
    import torch
    torch.set_num_threads(1)   # one core per run; parallelism comes from processes
    print(f"=== condition={enc} seed={seed} steps={total_steps} ===", flush=True)
    return run_one(enc, seed, total_steps, out_dir, **kw)


def run_matrix(conditions, seeds, total_steps, out_dir, jobs=1, **kw):
    pairs = [(enc, seed) for enc in conditions for seed in seeds]
    if jobs <= 1:
        paths = []
        for enc, seed in pairs:
            print(f"=== condition={enc} seed={seed} steps={total_steps} ===")
            paths.append(run_one(enc, seed, total_steps, out_dir, **kw))
        return paths
    # spawn (not fork) so each worker gets a clean CUDA context
    paths = []
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_worker, enc, seed, total_steps, out_dir, kw): (enc, seed)
                for enc, seed in pairs}
        for f in as_completed(futs):
            paths.append(f.result())   # re-raises a worker's exception here
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="comma list of gnn, mlp, or <atk>-<def> matchups e.g. "
                        "mlp-mlp,gnn-gnn,mlp-gnn,gnn-mlp")
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--eps-decay-frac", type=float, default=0.8,
                   help="fraction of the run over which epsilon decays 1.0->0.1")
    p.add_argument("--no-aux", action="store_true", help="disable detection head")
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--device", default="cpu", help="cpu | cuda (RTX available ~3x faster)")
    p.add_argument("--jobs", type=int, default=1,
                   help="runs to execute in parallel (each ~2GB RAM, 1 CPU core)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny run (2k steps, 1 seed each) to validate the pipeline")
    args = p.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        parse_condition(c)   # fail fast on typos, before spawning workers
    if args.smoke:
        run_matrix(conditions, [0], 2_000, args.out_dir,
                   eval_every=500, eval_episodes=15, aux_detection=not args.no_aux,
                   device=args.device, jobs=args.jobs, eps_decay_frac=args.eps_decay_frac)
        return
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_matrix(conditions, seeds, args.steps, args.out_dir,
               eval_every=args.eval_every, eval_episodes=args.eval_episodes,
               aux_detection=not args.no_aux, device=args.device, jobs=args.jobs,
               eps_decay_frac=args.eps_decay_frac)


if __name__ == "__main__":
    main()
