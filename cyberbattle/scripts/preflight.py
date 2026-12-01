#!/usr/bin/env python3
"""Phase-0 import preflight. Prints what is available on this interpreter so we
know whether to use PettingZoo (optional) and whether the real-Mininet track can
run here. Exit code 0 if the *required* training stack imports."""
from __future__ import annotations

import importlib
import platform


REQUIRED = ["numpy", "torch"]           # training stack
OPTIONAL = ["yaml", "pettingzoo", "gymnasium", "matplotlib",
            "scapy", "mininet", "pymetasploit3"]


def _check(name):
    try:
        m = importlib.import_module(name)
        return True, getattr(m, "__version__", "?")
    except Exception as e:                # noqa: BLE001
        return False, str(e).splitlines()[0][:60]


def main():
    print(f"python {platform.python_version()}  ({platform.platform()})")
    ok_all = True
    print("required:")
    for n in REQUIRED:
        ok, info = _check(n)
        ok_all &= ok
        print(f"  [{'ok' if ok else 'MISSING'}] {n:14s} {info}")
    print("optional:")
    for n in OPTIONAL:
        ok, info = _check(n)
        print(f"  [{'ok' if ok else '--'}] {n:14s} {info}")
    # torch cp314 sanity
    tok, _ = _check("torch")
    if tok:
        import torch
        print(f"torch device: cpu (cuda available: {torch.cuda.is_available()})")
    print("\nRESULT:", "training stack READY" if ok_all else
          "training stack NOT ready — `uv add torch` (and optionally pettingzoo).")
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
