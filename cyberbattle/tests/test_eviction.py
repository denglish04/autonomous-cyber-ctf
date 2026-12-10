"""Eviction gives detection teeth: a port/block defense on a *detectable* (high-
suspicion) compromised host rolls the foothold back and retracts the reachable
frontier it had opened, while a single quiet exploit stays below the threshold.
torch-free — pure SimBackend state machine."""
import numpy as np

from cyberbattle.env.sim_backend import SimBackend, SUSPICION_INTERDICT
from cyberbattle.graph_state.feature_schema import AttackerAction as AA, DefenderAction as DA


def _fresh():
    sim = SimBackend(max_steps=200)
    sim.reset(0)
    return sim


def _first_reachable_scanned_vuln(sim):
    """Scan around until some discovered, reachable edge-server with a known vuln
    exists; return it. Edge servers are always vulnerable."""
    for _ in range(40):
        cand = [h for h in sim.hosts.values()
                if h.k_discovered and h.k_scanned and h.k_vuln_known
                and not h.k_owned and h.node_id in sim.reachable]
        if cand:
            return cand[0]
        # scan a discovered unowned host to expand knowledge
        du = [h for h in sim.hosts.values() if h.k_discovered and not h.k_owned]
        if not du:
            return None
        ti = sim.topo.attackable_index[du[0].name]
        sim.step(int(AA.SCAN), ti, int(DA.NOOP), 0)
    return None


def test_eviction_rolls_back_foothold_and_frontier():
    sim = _fresh()
    hs = _first_reachable_scanned_vuln(sim)
    assert hs is not None, "no reachable vuln host found to exploit"
    ti = sim.topo.attackable_index[hs.name]

    # exploit it (may need a couple of tries against the 0.9 success prob)
    for _ in range(8):
        if hs.compromised:
            break
        sim.step(int(AA.EXPLOIT), ti, int(DA.NOOP), 0)
    assert hs.compromised and hs.k_owned, "failed to establish the foothold"

    reach_before = set(sim.reachable)
    # drive suspicion above the interdiction threshold (re-flood the held host)
    for _ in range(6):
        if hs.suspicion >= SUSPICION_INTERDICT:
            break
        sim.step(int(AA.FLOOD), ti, int(DA.NOOP), 0)
    assert hs.suspicion >= SUSPICION_INTERDICT, "suspicion never crossed threshold"

    # a CLOSE_PORT on this detectable, compromised host must evict it
    r_atk, r_def, done, info = sim.step(int(AA.NOOP), 0, int(DA.CLOSE_PORT), ti)
    assert not hs.compromised and not hs.k_owned, "eviction did not roll back the foothold"
    assert any(e.startswith("evict:") for e in info["events"]), "no evict event emitted"
    assert hs.port_closed
    assert r_atk < 0, "attacker was not penalized for the lost foothold"
    # knowledge is monotonic: the host is still discovered...
    assert hs.k_discovered
    # ...but the frontier it had opened must not have grown past the pre-foothold set
    assert sim.reachable.issubset(reach_before), "frontier did not retract on eviction"


def test_quiet_exploit_is_not_evicted():
    """One clean exploit (peak suspicion ~0.36) stays below the threshold, so a
    stealthy single-pivot attacker is not rolled back."""
    sim = _fresh()
    hs = _first_reachable_scanned_vuln(sim)
    assert hs is not None
    ti = sim.topo.attackable_index[hs.name]
    for _ in range(8):
        if hs.compromised:
            break
        sim.step(int(AA.EXPLOIT), ti, int(DA.NOOP), 0)
    assert hs.compromised
    assert hs.suspicion < SUSPICION_INTERDICT, "a single exploit should stay stealthy"
    sim.step(int(AA.NOOP), 0, int(DA.CLOSE_PORT), ti)
    assert hs.compromised, "a quiet foothold must survive (below detection threshold)"


if __name__ == "__main__":
    test_eviction_rolls_back_foothold_and_frontier()
    test_quiet_exploit_is_not_evicted()
    print("PASS test_eviction")
