"""Real-Mininet backend: same contract as SimBackend, but outcomes come from
real tools and probes instead of RNG draws.

It subclasses SimBackend to reuse ALL of the discovery / reward / terminal
bookkeeping, overriding only the five outcome hooks so that:
  * scans run real nmap,
  * exploits trigger the real vulnerable service (vsftpd-2.3.4-style backdoor)
    or a Metasploit module, judged by the backdoor probe / CallbackListener,
  * floods run real hping3 and detection reads real packet rates,
  * defender actions install real tc / iptables / honeypot rules.

Runs as ROOT on a machine with Mininet + nmap + hping3 (+ optional msfrpcd).
It is validated on hardware via scripts/sanity_check_actions.py, not in CI.

Usage:
    from mininet_env.topology import build_topology, deploy_services_and_traps, teardown
    from mininet_env.exploit.listener import CallbackListener
    net, m = build_topology(ctrl_mode="ovs")
    lis = CallbackListener(port=4444).start()
    backend = MininetBackend(net, listener=lis, max_steps=200)
    env = CyberBattleEnv(backend=backend, max_steps=200)
    ...  # drive with the SAME trained agents as the sim
"""
from __future__ import annotations

import sys
import os

from .sim_backend import SimBackend
from ..graph_state.feature_schema import DefenderAction as DA

# make the sibling mininet_env package importable (mrk_3/ on path)
_MRK3 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _MRK3 not in sys.path:
    sys.path.insert(0, _MRK3)


class MininetBackend(SimBackend):
    name = "mininet"

    def __init__(self, net, listener=None, msf=None, max_steps=200,
                 topo=None, rewards=None, backdoor_port=6200, ftp_port=21):
        self.net = net
        self.listener = listener
        self.msf = msf
        self.backdoor_port = backdoor_port
        self.ftp_port = ftp_port
        super().__init__(topo=topo, max_steps=max_steps, rewards=rewards)
        self._traps = {}       # host name -> trap_info from defender_actions.trap_set

    # -- net lookups -------------------------------------------------------- #
    def _host(self, name):
        try:
            return self.net.get(name)
        except Exception:
            return None

    def _attacker_host(self):
        return self._host(self.topo.attacker_name)

    # -- lifecycle ---------------------------------------------------------- #
    def reset(self, seed=None):
        from mininet_env.network_reset import hard_reset_network_state
        from mininet_env.topology import deploy_services_and_traps
        hard_reset_network_state(self.net)
        obs = super().reset(seed)            # builds host bookkeeping + discovery + crown
        if self.listener is not None:
            self.listener.reset()
        self._traps = {}
        edge = [n for n in self.topo.attackable if self.topo.kind[n] == "edge_server"]
        hps = [n for n in self.topo.attackable if self.topo.kind[n] == "honeypot"]
        deploy_services_and_traps(self.net, edge, hps,
                                  ftp_port=self.ftp_port, backdoor_port=self.backdoor_port)
        return obs

    # -- outcome hooks (override the RNG defaults) -------------------------- #
    def _on_defender(self, dtype, hs):
        import mininet_env.defender_actions as da
        h = self._host(hs.name)
        if h is None:
            return
        if dtype == DA.RATE_LIMIT_IP:
            da.rate_limit_ip(h, self.attacker_ip)
        elif dtype == DA.RATE_LIMIT_PORT:
            da.rate_limit_port(h, hs.vuln_port or self.ftp_port)
        elif dtype == DA.CLOSE_PORT:
            da.close_port(h, hs.vuln_port or self.ftp_port)
        elif dtype == DA.TRAP_SET:
            self._traps[hs.name] = da.trap_set(h, port=self.backdoor_port)
        elif dtype == DA.BLOCK_REQUEST:
            da.block_request(h, self.attacker_ip)

    def _on_flood(self, hs):
        import mininet_env.attacker_actions as aa
        atk = self._attacker_host()
        tip = self.topo.ip.get(hs.name)
        if atk is not None and tip:
            aa.flood_attempt(atk, tip, port=hs.vuln_port or 80, duration=2.0)

    def _on_change_ip(self, new_ip):
        import mininet_env.attacker_actions as aa
        atk = self._attacker_host()
        if atk is not None:
            aa.change_ip(atk, new_ip)

    def _scan_result(self, hs):
        import mininet_env.attacker_actions as aa
        atk = self._attacker_host()
        tip = self.topo.ip.get(hs.name)
        if atk is None or not tip:
            return hs.open_ports, False
        res = aa.scan(atk, tip)
        ports = set(res["open_ports"])
        vuln_known = (self.ftp_port in ports or self.backdoor_port in ports) \
            and not hs.port_closed
        return ports, vuln_known

    def _exploit_success(self, hs, throttled):
        import mininet_env.attacker_actions as aa
        atk = self._attacker_host()
        tip = self.topo.ip.get(hs.name)
        if atk is None or not tip:
            return False
        if self.msf is not None:
            res = aa.exploit_metasploit(self.msf, tip, self.ftp_port, self.listener,
                                        module="unix/ftp/vsftpd_234_backdoor")
        else:
            res = aa.exploit_vsftpd_backdoor(atk, tip, ftp_port=self.ftp_port,
                                             shell_port=self.backdoor_port)
        return bool(res.get("success"))

    def _flood_detected(self, hs):
        from mininet_env.outcome_probes import detect_flood
        h = self._host(hs.name)
        if h is None:
            return False
        mitigated = hs.rate_limited_port or hs.blocked
        probe = detect_flood(h, window=0.5)
        # a flood is "detected" when the defender had a mitigation up AND the
        # real packet-rate probe fires.
        return bool(mitigated and probe["flood"])
