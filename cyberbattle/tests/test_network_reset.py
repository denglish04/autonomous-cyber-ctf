"""Episode 2 must not inherit episode 1's rate-limits / blocks / flows — the
silent-corruption guard from the README. Builds a tiny Mininet net, sets
mitigations, hard-resets, and asserts a clean slate. Requires root + Mininet;
skips otherwise."""
import os


def _have_mininet():
    try:
        import mininet  # noqa: F401
        return True
    except Exception:
        return False


def _run():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    from mininet.net import Mininet
    from mininet.node import OVSSwitch
    from mininet_env import defender_actions as da
    from mininet_env.network_reset import hard_reset_network_state, verify_clean

    net = Mininet(switch=OVSSwitch, controller=None, autoSetMacs=True)
    s = net.addSwitch("s1", failMode="standalone")
    h = net.addHost("h1", ip="10.0.0.2/24")
    net.addLink(h, s)
    net.build(); net.start()
    try:
        # episode 1: install mitigations
        da.close_port(h, 21)
        da.block_request(h, "10.0.0.9")
        da.rate_limit_port(h, 80)
        dirty = verify_clean(net)
        assert dirty["iptables_rules"] >= 2, f"mitigations not installed: {dirty}"
        # reset for episode 2
        hard_reset_network_state(net)
        clean = verify_clean(net)
        assert clean["iptables_rules"] == 0 and clean["tc_qdiscs"] == 0, \
            f"state leaked into episode 2: {clean}"
        print("PASS test_network_reset")
    finally:
        net.stop()


def test_network_reset():
    if not _have_mininet() or os.geteuid() != 0:
        print("SKIP test_network_reset (needs root + Mininet)"); return
    _run()


if __name__ == "__main__":
    test_network_reset()
