#!/usr/bin/env python3
"""Real defender action primitives (README Table 4), executed on the host that
owns the defended interface (or the router). Host-namespace iptables/tc is used
by default (controller-independent); an optional os-ken flow-rule path can
replace close_port on the SDN track.

All functions are idempotent-ish and best-effort; callers pair them with
network_reset.hard_reset_network_state() between episodes so rules never leak.
"""
from __future__ import annotations

import time


# --------------------------------------------------------------------------- #
# Rate limiting (tc)
# --------------------------------------------------------------------------- #
def rate_limit_ip(host, src_ip, rate="1mbit", intf=None):
    """Police ingress traffic from a specific source IP (counters change-IP)."""
    intf = intf or host.defaultIntf().name
    host.cmd(f"tc qdisc add dev {intf} handle ffff: ingress 2>/dev/null")
    host.cmd(
        f"tc filter add dev {intf} parent ffff: protocol ip prio 1 u32 "
        f"match ip src {src_ip} police rate {rate} burst 10k drop flowid :1")
    return {"intf": intf, "src_ip": src_ip, "rate": rate}


def rate_limit_port(host, port, rate="1mbit", intf=None):
    """Police traffic to a destination port (counters sustained floods without
    closing the service outright)."""
    intf = intf or host.defaultIntf().name
    host.cmd(f"tc qdisc add dev {intf} handle ffff: ingress 2>/dev/null")
    host.cmd(
        f"tc filter add dev {intf} parent ffff: protocol ip prio 1 u32 "
        f"match ip dport {port} 0xffff police rate {rate} burst 10k drop flowid :1")
    return {"intf": intf, "port": port, "rate": rate}


# --------------------------------------------------------------------------- #
# Hard blocks (iptables)
# --------------------------------------------------------------------------- #
def close_port(host, port, proto="tcp"):
    """Deny a port entirely (heavy: also denies legit traffic)."""
    host.cmd(f"iptables -A INPUT -p {proto} --dport {port} -j DROP")
    return {"port": port, "proto": proto}


def block_request(host, src_ip):
    """Drop all traffic from a source IP (may be a false positive if benign)."""
    host.cmd(f"iptables -A INPUT -s {src_ip} -j DROP")
    return {"src_ip": src_ip}


# --------------------------------------------------------------------------- #
# Deception (honeypot trap)
# --------------------------------------------------------------------------- #
def trap_set(host, port=6200, log_path=None):
    """Arm a honeypot: a fake listener on `port`. Any connection to it is an
    attacker (ground-truth trap hit). Returns the background pid and a probe
    the outcome layer reads to see if the trap fired."""
    log_path = log_path or f"/tmp/trap_{host.name}_{port}.log"
    # python one-liner: accept a connection, record peer, keep listening
    script = (
        "import socket,sys,time\n"
        "s=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)\n"
        f"s.bind(('0.0.0.0',{port}));s.listen(8)\n"
        "while True:\n"
        "  c,a=s.accept()\n"
        f"  open('{log_path}','a').write(a[0]+'\\n')\n"
        "  try:\n    c.sendall(b'login: ')\n    c.close()\n  except OSError:\n    pass\n"
    )
    out = host.cmd(f"python3 -c \"{script}\" >/dev/null 2>&1 & echo $!")
    return {"pid": out.strip().splitlines()[-1] if out.strip() else None,
            "log_path": log_path, "port": port}


# --------------------------------------------------------------------------- #
# Optional SDN (os-ken) flow-rule variant of close_port
# --------------------------------------------------------------------------- #
def close_port_sdn(switch_name, port, proto=6):
    """Install an OVS drop flow for a port (OpenFlow). Used on the --ctrl remote
    track instead of iptables; requires the switch datapath name."""
    import subprocess
    subprocess.run(
        ["ovs-ofctl", "add-flow", switch_name,
         f"priority=200,tcp,tp_dst={port},actions=drop"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"switch": switch_name, "port": port}
