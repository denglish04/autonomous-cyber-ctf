#!/usr/bin/env python3
"""Ground-truth gate for the real track: stand up a tiny 2-host Mininet, deploy
the vulnerable service, and assert each attacker/defender primitive works OUTSIDE
the RL loop. Run as root:  sudo python3 -m cyberbattle.scripts.sanity_check_actions

Checks:
  1. nmap scan sees the FTP port open on the target.
  2. vsftpd-backdoor exploit returns a root uid (ground-truth compromise).
  3. iptables close_port actually blocks the port afterwards.
  4. hping3 flood raises the target's packet rate (detect_flood fires).
  5. a defender trap records the attacker's IP when touched.
  6. network_reset leaves no lingering iptables/tc rules.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def build_mini():
    from mininet.net import Mininet
    from mininet.node import OVSSwitch
    from mininet.link import TCLink
    net = Mininet(switch=OVSSwitch, controller=None, link=TCLink, autoSetMacs=True)
    s = net.addSwitch("s1", failMode="standalone")
    atk = net.addHost("atk", ip="10.0.0.9/24")
    tgt = net.addHost("tgt", ip="10.0.0.2/24")
    net.addLink(atk, s)
    net.addLink(tgt, s)
    net.build(); net.start()
    return net, atk, tgt


def main():
    if os.geteuid() != 0:
        print("must run as root (sudo)"); raise SystemExit(2)
    import mininet_env.attacker_actions as aa
    import mininet_env.defender_actions as da
    from mininet_env.outcome_probes import detect_flood, trap_hit_check
    from mininet_env.network_reset import hard_reset_network_state, verify_clean
    from mininet_env.topology import VSFTPD_EMULATOR

    net, atk, tgt = build_mini()
    tip = "10.0.0.2"
    results = {}
    try:
        tgt.cmd(f"python3 {VSFTPD_EMULATOR} --ftp-port 21 --backdoor-port 6200 "
                f">/tmp/vuln.log 2>&1 &")
        time.sleep(1.5)

        scan = aa.scan(atk, tip, ports="21,22,6200")
        results["1_scan_sees_ftp"] = 21 in scan["open_ports"]

        ex = aa.exploit_vsftpd_backdoor(atk, tip)
        results["2_exploit_root"] = ex["success"]

        da.close_port(tgt, 21)
        time.sleep(0.3)
        scan2 = aa.scan(atk, tip, ports="21")
        results["3_close_port_blocks"] = 21 not in scan2["open_ports"]

        aa.flood_attempt(atk, tip, port=80, duration=2.0)
        fl = detect_flood(tgt, window=1.0, pps_threshold=200)
        results["4_flood_raises_pps"] = fl["flood"]

        trap = da.trap_set(tgt, port=7000)
        time.sleep(0.5)
        atk.cmd(f"echo hi | nc -w 2 {tip} 7000")
        time.sleep(0.5)
        results["5_trap_records_peer"] = trap_hit_check(trap)["hit"]

        hard_reset_network_state(net)
        rep = verify_clean(net)
        results["6_reset_clean"] = (rep["iptables_rules"] == 0 and rep["tc_qdiscs"] == 0)
    finally:
        from mininet_env.topology import teardown
        teardown(net)

    print("\n=== sanity check results ===")
    ok = True
    for k, v in results.items():
        ok &= bool(v)
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
