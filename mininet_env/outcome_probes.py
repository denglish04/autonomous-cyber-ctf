#!/usr/bin/env python3
"""Outcome probes: turn real network state into the booleans the environment's
reward logic needs. These replace the abstract sim's RNG draws on the real track.
"""
from __future__ import annotations

import os
import time


def detect_compromise(listener, target_ip) -> bool:
    """Ground truth via reverse-shell callback."""
    return listener.compromised(target_ip)


def trap_hit_check(trap_info, since=0.0):
    """Did a defender trap fire? Reads the trap listener's log of peer IPs."""
    path = trap_info.get("log_path")
    if not path or not os.path.exists(path):
        return {"hit": False, "peers": []}
    peers = [ln.strip() for ln in open(path).read().splitlines() if ln.strip()]
    return {"hit": bool(peers), "peers": peers}


def detect_flood(host, intf=None, window=1.0, pps_threshold=500):
    """Sample packets/sec on an interface over `window` seconds; above the
    threshold we call it a flood. Uses /proc rx counters (cheap, no tcpdump)."""
    intf = intf or host.defaultIntf().name
    def rx():
        out = host.cmd(f"cat /sys/class/net/{intf}/statistics/rx_packets").strip()
        try:
            return int(out.splitlines()[-1])
        except (ValueError, IndexError):
            return 0
    a = rx()
    time.sleep(window)
    b = rx()
    pps = (b - a) / window
    return {"flood": pps >= pps_threshold, "pps": pps}


def latency_probe(host, target_ip, count=3):
    """Round-trip latency to a target (health / disruption signal)."""
    out = host.cmd(f"ping -c {count} -w 3 {target_ip}")
    for ln in out.splitlines():
        if "min/avg/max" in ln:
            try:
                avg = float(ln.split("=")[1].split("/")[1])
                return {"reachable": True, "avg_ms": avg}
            except (IndexError, ValueError):
                break
    return {"reachable": "0% packet loss" in out, "avg_ms": None}
