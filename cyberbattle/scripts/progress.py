"""Progress bar for a running train_loop matrix, read from its log file.

Usage (from the repo root):
    python -m cyberbattle.scripts.progress logs_2x2_50k.log            # one snapshot
    python -m cyberbattle.scripts.progress logs_2x2_50k.log --watch 30  # refresh every 30s

Progress comes from the per-eval lines each run prints (every --eval-every steps,
default 5k), so it moves in 10% ticks per 50k run. Run the trainer with
PYTHONUNBUFFERED=1 or those lines sit in the workers' stdout buffer. If
`<log>.start` holds a unix timestamp (written at launch) an ETA is shown.
"""
from __future__ import annotations

import argparse
import os
import re
import time

STARTED = re.compile(r"=== condition=(\S+) seed=(\d+) steps=(\d+) ===")
STEP = re.compile(r"\[(\S+) seed(\d+)\] step\s+(\d+)")
SAVED = re.compile(r"history_(\S+)_seed(\d+)\.json")


def _norm(label):
    """Run labels collapse 'gnn-gnn' to 'gnn'; key everything as atk-def."""
    return label if "-" in label else f"{label}-{label}"


def _bar(frac, width):
    n = int(round(frac * width))
    return "#" * n + "-" * (width - n)


def _fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def snapshot(log_path, total_runs, steps):
    runs = {}   # (cond, seed) -> last step
    done = set()
    with open(log_path, errors="replace") as f:
        for line in f:
            if m := STARTED.search(line):
                runs.setdefault((_norm(m[1]), int(m[2])), 0)
                steps = int(m[3])
            elif m := STEP.search(line):
                runs[(_norm(m[1]), int(m[2]))] = int(m[3])
            elif "saved" in line and (m := SAVED.search(line)):
                key = (_norm(m[1]), int(m[2]))
                done.add(key)
                runs[key] = steps
    finished = "attacker-win" in open(log_path, errors="replace").read() and len(done) >= total_runs
    frac = sum(min(s, steps) for s in runs.values()) / (total_runs * steps)

    out = [f"overall [{_bar(frac, 40)}] {frac * 100:5.1f}%   runs done {len(done)}/{total_runs}"]
    start_file = log_path + ".start"
    if os.path.exists(start_file):
        elapsed = time.time() - float(open(start_file).read().strip())
        eta = elapsed * (1 - frac) / frac if frac > 0 else None
        out.append(f"elapsed {_fmt(elapsed)}   ETA {_fmt(eta) if eta is not None else '?'}")
    for (cond, seed), s in sorted(runs.items()):
        tag = "done" if (cond, seed) in done else f"{s // 1000:>3d}k"
        out.append(f"  {cond:8s} seed{seed} [{_bar(min(s, steps) / steps, 20)}] {tag}")
    if finished:
        out.append("matrix finished; metrics written.")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("--total-runs", type=int, default=12, help="conditions x seeds (default 4x3)")
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    a = p.parse_args()
    while True:
        text = snapshot(a.log, a.total_runs, a.steps)
        if a.watch:
            print("\033[2J\033[H", end="")
        print(text, flush=True)
        if not a.watch or "runs done %d/%d" % (a.total_runs, a.total_runs) in text:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
