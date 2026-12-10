#!/usr/bin/env python3
"""Build the real Mininet topology and deploy services + traps.

Wraps the working poster topology (``poster_top/topology_iot_sdn.py``) so the
real-track backend and the abstract sim share one node/edge definition. Adds:
  * deploy_services_and_traps(): start a vulnerable service on edge servers
    (default: a vsftpd-2.3.4-style backdoor service via a lightweight emulator
    if real vsftpd is unavailable) and honeypot listeners on honeypot hosts.

Run as root. See scripts/sanity_check_actions.py to validate the primitives.
"""
from __future__ import annotations

import importlib.util
import os

_POSTER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "poster_top", "topology_iot_sdn.py")


def _poster_module():
    spec = importlib.util.spec_from_file_location("_poster_topo", _POSTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_topology(entry="ap", ctrl_mode="ovs", ctrl_ip="127.0.0.1", ctrl_port=6653):
    """Build + start the Mininet net. Returns (net, poster_module).

    ctrl_mode 'ovs' (built-in test controller) is the simplest for the RL track;
    'remote' expects an os-ken controller for the SDN flow-rule defender path.
    """
    m = _poster_module()
    net = m.build_net(entry, ctrl_mode, ctrl_ip, ctrl_port)
    net.start()
    if ctrl_mode == "remote":
        net.waitConnected(timeout=15)
    return net, m


# --------------------------------------------------------------------------- #
# Service / trap deployment
# --------------------------------------------------------------------------- #
VSFTPD_EMULATOR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "exploit", "vuln_service.py")


def deploy_services_and_traps(net, edge_names, honeypot_names, ftp_port=21,
                              backdoor_port=6200):
    """Start the vulnerable backdoor service on each edge server and a honeypot
    listener on each honeypot host. Returns a dict of launched pids."""
    pids = {"services": {}, "honeypots": {}}
    for name in edge_names:
        h = net.get(name)
        if os.path.exists(VSFTPD_EMULATOR):
            out = h.cmd(f"python3 {VSFTPD_EMULATOR} --ftp-port {ftp_port} "
                        f"--backdoor-port {backdoor_port} "
                        f">/tmp/vuln_{name}.log 2>&1 & echo $!")
        else:
            # try a real vsftpd if present on the image
            out = h.cmd("vsftpd /etc/vsftpd.conf >/tmp/vsftpd.log 2>&1 & echo $!")
        pids["services"][name] = out.strip().splitlines()[-1] if out.strip() else None
    for name in honeypot_names:
        h = net.get(name)
        out = h.cmd(f"python3 -c \"import socket;s=socket.socket();"
                    f"s.setsockopt(1,2,1);s.bind(('0.0.0.0',{backdoor_port}));"
                    f"s.listen(8)\n"
                    f"\nwhile 1:\n c,a=s.accept();open('/tmp/hp_{name}.log','a')."
                    f"write(a[0]+chr(10));c.close()\" >/dev/null 2>&1 & echo $!")
        pids["honeypots"][name] = out.strip().splitlines()[-1] if out.strip() else None
    return pids


def teardown(net):
    import subprocess
    for pat in ("vuln_service.py", "hping3", "tcpdump", "nc ", "msfconsole"):
        subprocess.run(["pkill", "-f", pat], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    try:
        net.stop()
    except Exception as e:
        print(f"[teardown] warning: {e}")
