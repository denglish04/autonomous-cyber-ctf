"""Run the experiment matrix (encoder conditions x seeds) on one env and save each
run's learning-curve history (JSON) and final checkpoint under the out dir.

  history_<cond>_seed<n>.json   learning curves (+ the env config it ran on)
  ckpt_<cond>_seed<n>.pt        final weights, for eval/crossplay.py and eval/generalize.py

A condition is an encoder name (same encoder on both agents, e.g. `gnn_deep`) or an
`<attacker>-<defender>` matchup such as `gnn_deep-mlp` (the defender's detector uses
the defender's encoder). Encoders: mlp, mlp_id, mlp_flat, gnn, gnn_deep.

Env: --env legacy|procedural|relational, plus --env-set key=value,... overrides
(e.g. the dose-response study: --env procedural --env-set credentials=1).
Default out dir: logs/<env>/ (legacy: logs/legacy/).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

from ..env.env_config import EnvConfig, get_env_config
from ..gnn.encoder import ENCODER_KINDS
from .config import RunConfig, CONDITIONS, LADDER, SEEDS

LOG_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")


def parse_condition(cond):
    """'gnn' -> ('gnn','gnn'); 'gnn_deep-mlp' -> ('gnn_deep','mlp')  (attacker, defender)."""
    parts = cond.split("-")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or any(p not in ENCODER_KINDS for p in parts):
        raise ValueError(f"bad condition {cond!r}: use one of {ENCODER_KINDS} "
                         f"or <atk>-<def>")
    return parts[0], parts[1]


def resolve_device(device: str) -> str:
    if device == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def run_paths(out_dir, label, seed):
    return (os.path.join(out_dir, f"history_{label}_seed{seed}.json"),
            os.path.join(out_dir, f"ckpt_{label}_seed{seed}.pt"))


def _label(atk, dfn):
    return atk if atk == dfn else f"{atk}-{dfn}"


def run_one(encoder, seed, total_steps, out_dir, max_steps=200, eval_every=2500,
            eval_episodes=30, aux_detection=True, buffer_size=None, device="cpu",
            eps_decay_frac=0.8, env=None, train_freq=2, det_every=4, opponent="learn",
            lr=None):
    from .self_play import run_selfplay, save_checkpoint

    atk_enc, def_enc = parse_condition(encoder)
    env_cfg = env if isinstance(env, EnvConfig) else EnvConfig.from_dict(env)
    cfg = RunConfig(encoder=atk_enc, attacker_encoder=atk_enc, defender_encoder=def_enc,
                    seed=seed, total_steps=total_steps,
                    max_steps=max_steps, eval_every=eval_every,
                    eval_episodes=eval_episodes, aux_detection=aux_detection,
                    device=resolve_device(device), env=env_cfg, det_every=det_every,
                    opponent=opponent)
    cfg.dqn.train_freq = train_freq
    if lr is not None:
        cfg.dqn.lr = lr
    # epsilon reaches its floor at a fixed fraction of the run (0.8: 50k->40k, 100k->80k)
    cfg.dqn.eps_decay_steps = max(1, int(eps_decay_frac * total_steps))
    # keep the ring buffer from preallocating more than the run can fill
    cfg.dqn.buffer_size = buffer_size or min(cfg.dqn.buffer_size, total_steps + 1_000)
    t0 = time.time()
    # flush every line: workers write to a log file, which is block-buffered
    result = run_selfplay(cfg, log=lambda *m: print(*m, flush=True))
    dur = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    path, ckpt = run_paths(out_dir, cfg.label, seed)
    a = result["agents"]
    save_checkpoint(ckpt, cfg, a["attacker"], a["defender"], a["detection"])
    payload = {"encoder": cfg.label, "attacker_encoder": cfg.atk_enc,
               "defender_encoder": cfg.def_enc, "seed": seed, "total_steps": total_steps,
               "env": env_cfg.to_dict(), "device": cfg.device,
               "duration_s": dur, "history": result["history"],
               "det_restores": result["det_restores"],
               "det_every": cfg.det_every,
               "opponent": cfg.opponent,
               "dqn": asdict(cfg.dqn)}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  saved {path}  ({dur:.0f}s)", flush=True)
    return path


def _worker(enc, seed, total_steps, out_dir, kw):
    import torch
    torch.set_num_threads(1)   # one core per run; parallelism comes from processes
    print(f"=== condition={enc} seed={seed} steps={total_steps} ===", flush=True)
    return run_one(enc, seed, total_steps, out_dir, **kw)


def run_matrix(conditions, seeds, total_steps, out_dir, jobs=1, skip_existing=False, **kw):
    pairs = []
    for enc in conditions:
        for seed in seeds:
            hist, _ = run_paths(out_dir, _label(*parse_condition(enc)), seed)
            if skip_existing and os.path.exists(hist):
                print(f"skip {hist} (exists)")
                continue
            pairs.append((enc, seed))
    print(f"{len(pairs)} runs to do ({total_steps} steps each, jobs={jobs}) -> {out_dir}")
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
            enc, seed = futs[f]
            try:
                paths.append(f.result())
            except Exception as e:   # keep the sweep going; --skip-existing retries
                print(f"!!! FAILED {enc} seed{seed}: {e!r}", flush=True)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="relational", help="legacy | procedural | relational")
    p.add_argument("--env-set", default="",
                   help="env overrides, e.g. credentials=0,background_noise=0.1,n_core=3-4")
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="comma list of encoders or <atk>-<def> matchups; "
                        "'ladder' = " + ",".join(LADDER) + "; '2x2' = " + ",".join(CONDITIONS)
                        + " (e.g. --conditions 2x2,ladder runs the 7 unique ones)")
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--max-steps", type=int, default=200,
                   help="episode step budget (the env preset's max_steps wins if set)")
    p.add_argument("--eps-decay-frac", type=float, default=0.8,
                   help="fraction of the run over which epsilon decays 1.0->0.1")
    p.add_argument("--no-aux", action="store_true", help="disable detection head")
    p.add_argument("--out-dir", default=None, help="default: logs/<env name>")
    p.add_argument("--device", default="auto",
                   help="cpu | cuda | auto (cuda if available; CPU is ~30x slower)")
    p.add_argument("--lr", type=float, default=None,
                   help="Q-network learning rate (default: DQNConfig.lr = 1e-3)")
    p.add_argument("--train-freq", type=int, default=2,
                   help="env steps per DQN update (target sync stays every 1k env steps)")
    p.add_argument("--det-every", type=int, default=4,
                   help="env steps per detector update")
    p.add_argument("--opponent", default="learn",
                   choices=("learn", "static_defender", "static_attacker", "passive"),
                   help="learn = self-play. static_defender (alias: passive): the defender "
                        "always NOOPs, the attacker learns. static_attacker: the scripted "
                        "graph-aware attacker plays, the defender learns. Output dir gets "
                        "the mode as a suffix, e.g. logs/relational_static_attacker")
    p.add_argument("--jobs", type=int, default=1,
                   help="runs to execute in parallel (each ~1-2GB RAM, 1 CPU core)")
    p.add_argument("--skip-existing", action="store_true",
                   help="skip runs whose history file already exists (resume a sweep)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny run (2k steps, seed 0) to validate the pipeline")
    args = p.parse_args()

    env_cfg = get_env_config(args.env, args.env_set or None)
    tag = args.env + (("__" + args.env_set.replace("=", "").replace(",", "_"))
                      if args.env_set else "")
    if args.opponent != "learn":
        tag += "_" + {"passive": "static_defender"}.get(args.opponent, args.opponent)
    out_dir = args.out_dir or os.path.join(LOG_ROOT, tag)
    # 'ladder' / '2x2' expand to their condition lists; duplicates (the 2x2 diagonal
    # is mlp-mlp = mlp, gnn_deep-gnn_deep = gnn_deep) are run once
    conditions = []
    for c in (c.strip() for c in args.conditions.split(",")):
        group = LADDER if c == "ladder" else CONDITIONS if c == "2x2" else [c] if c else []
        for g in group:
            if _label(*parse_condition(g)) not in {_label(*parse_condition(x)) for x in conditions}:
                conditions.append(g)
    for c in conditions:
        parse_condition(c)   # fail fast on typos, before spawning workers
    common = dict(aux_detection=not args.no_aux, device=args.device,
                  eps_decay_frac=args.eps_decay_frac, max_steps=args.max_steps,
                  env=env_cfg.to_dict(), train_freq=args.train_freq,
                  det_every=args.det_every, opponent=args.opponent, lr=args.lr)
    if args.smoke:
        run_matrix(conditions, [0], 2_000, out_dir, jobs=args.jobs,
                   skip_existing=args.skip_existing, eval_every=500, eval_episodes=15,
                   **common)
        return
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_matrix(conditions, seeds, args.steps, out_dir, jobs=args.jobs,
               skip_existing=args.skip_existing, eval_every=args.eval_every,
               eval_episodes=args.eval_episodes, **common)


if __name__ == "__main__":
    main()
