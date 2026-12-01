#!/usr/bin/env python3
"""Hard reset of kernel/OVS network state between episodes.

The single most important correctness guard for the real-Mininet track (and the
gap neither mrk_1 nor mrk_2 implemented): tc qdiscs, iptables rules and OVS flow
tables all persist across Mininet's own ``net.stop()``. If episode 1's rate
limits / blocks / flows are not flushed, episode 2 silently inherits them and
the training data is corrupted in a way that is very hard to debug later.

``hard_reset_network_state(net)`` flushes, per host and per switch:
  * iptables  (filter + nat + mangle, all chains)
  * tc qdiscs (root qdisc on every interface)
  * conntrack table
  * OVS flow tables (del-flows on every switch)

Everything is best-effort: a missing tool or an empty table is not an error.
"""
from __future__ import annotations

import subprocess


def _host_cmd(host, cmd):
    try:
        host.cmd(cmd)
    except Exception:
        pass


def reset_host(host):
    """Flush iptables, tc, and conntrack inside one Mininet host namespace."""
    for table in ("filter", "nat", "mangle"):
        _host_cmd(host, f"iptables -t {table} -F")
        _host_cmd(host, f"iptables -t {table} -X")
    # remove root qdisc on each interface the host owns
    for intf in host.intfList():
        if intf.name == "lo":
            continue
        _host_cmd(host, f"tc qdisc del dev {intf.name} root")
        _host_cmd(host, f"tc qdisc del dev {intf.name} ingress")
    _host_cmd(host, "conntrack -F")   # no-op if conntrack tools absent


def reset_switch(sw):
    """Clear the OVS flow table on one switch (keep it connected)."""
    name = sw.name
    _run(["ovs-ofctl", "del-flows", name])
    # also clear any explicitly added normal-action leftovers
    _run(["ovs-ofctl", "--may-create", "add-flow", name, "priority=0,actions=NORMAL"])


def _run(argv):
    try:
        subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def hard_reset_network_state(net):
    """Flush all persistent network state across a Mininet net.

    Call this at the *start* of every episode (before deploying services), so
    each episode begins from a clean slate regardless of what the previous one
    left behind.
    """
    for host in net.hosts:
        reset_host(host)
    for sw in getattr(net, "switches", []):
        reset_switch(sw)
    # global conntrack flush on the root namespace too
    _run(["conntrack", "-F"])


def verify_clean(net) -> dict:
    """Return a small report used by tests: counts of lingering rules/qdiscs.
    All values should be ~0 right after hard_reset_network_state()."""
    report = {"iptables_rules": 0, "tc_qdiscs": 0, "ovs_flows": 0}
    for host in net.hosts:
        out = host.cmd("iptables -S") or ""
        # default policy lines start with -P; actual rules start with -A
        report["iptables_rules"] += sum(1 for ln in out.splitlines()
                                        if ln.startswith("-A"))
        for intf in host.intfList():
            if intf.name == "lo":
                continue
            q = host.cmd(f"tc qdisc show dev {intf.name}") or ""
            # a cleared interface shows the default pfifo_fast / noqueue only
            if "htb" in q or "tbf" in q or "police" in q or "netem" in q:
                report["tc_qdiscs"] += 1
    for sw in getattr(net, "switches", []):
        try:
            out = subprocess.run(["ovs-ofctl", "dump-flows", sw.name],
                                 capture_output=True, text=True).stdout
            report["ovs_flows"] += sum(1 for ln in out.splitlines()
                                       if "cookie=" in ln and "priority=0" not in ln)
        except Exception:
            pass
    return report
