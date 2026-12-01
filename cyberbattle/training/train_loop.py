"""Run the poster experiment matrix (2 encoder conditions x 5 seeds) and save
each run's learning-curve history as JSON under logs/."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

from .config import RunConfig, CONDITIONS, SEEDS
from .self_play import run_selfplay

DEFAULT_OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")


def run_one(encoder, seed, total_steps, out_dir, max_steps=200, eval_every=2500,
            eval_episodes=30, aux_detection=True, buffer_size=None, device="cpu"):
    cfg = RunConfig(encoder=encoder, seed=seed, total_steps=total_steps,
                    max_steps=max_steps, eval_every=eval_every,
                    eval_episodes=eval_episodes, aux_detection=aux_detection,
                    device=device)
    # keep the ring buffer from preallocating more than the run can fill
    cfg.dqn.buffer_size = buffer_size or min(cfg.dqn.buffer_size, total_steps + 1_000)
    t0 = time.time()
    result = run_selfplay(cfg)
    dur = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"history_{encoder}_seed{seed}.json")
    payload = {"encoder": encoder, "seed": seed, "total_steps": total_steps,
               "duration_s": dur, "history": result["history"],
               "dqn": asdict(cfg.dqn)}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  saved {path}  ({dur:.0f}s)")
    return path


def run_matrix(conditions, seeds, total_steps, out_dir, **kw):
    paths = []
    for enc in conditions:
        for seed in seeds:
            print(f"=== condition={enc} seed={seed} steps={total_steps} ===")
            paths.append(run_one(enc, seed, total_steps, out_dir, **kw))
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="comma list of gnn/mlp")
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--no-aux", action="store_true", help="disable detection head")
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--device", default="cpu", help="cpu | cuda (RTX available ~3x faster)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny run (2k steps, 1 seed each) to validate the pipeline")
    args = p.parse_args()

    if args.smoke:
        run_matrix(["gnn", "mlp"], [0], 2_000, args.out_dir,
                   eval_every=500, eval_episodes=15, aux_detection=not args.no_aux,
                   device=args.device)
        return
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_matrix(conditions, seeds, args.steps, args.out_dir,
               eval_every=args.eval_every, eval_episodes=args.eval_episodes,
               aux_detection=not args.no_aux, device=args.device)


if __name__ == "__main__":
    main()
