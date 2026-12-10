"""The attacker's graph must never leak defender-side ground truth: no suspicion
signal, and no honeypot/trap knowledge until the attacker actually springs it."""
import numpy as np

from cyberbattle.env.cyberbattle_env import CyberBattleEnv
from cyberbattle.graph_state.graph_build import build_attacker_graph, build_defender_graph
from cyberbattle.graph_state.feature_schema import (
    NODE_FEATURE_INDEX as NI, AttackerAction as AA, DefenderAction as DA, make_action,
)


def _play_some(env, n=30):
    obs = env.reset(7)
    sim = env.backend
    rng = np.random.default_rng(1)
    for _ in range(n):
        if env.backend.done:
            break
        amask = obs["attacker_mask"]; dmask = obs["defender_mask"]
        a = int(rng.choice(np.flatnonzero(amask)))
        d = int(rng.choice(np.flatnonzero(dmask)))
        obs, _, done, _ = env.step({"attacker": a, "defender": d})
        if done:
            break
    return sim


def test_suspicion_never_leaks_to_attacker():
    env = CyberBattleEnv(max_steps=200)
    sim = _play_some(env)
    ag = build_attacker_graph(sim)
    col = NI["suspicion"]
    assert np.all(ag["node_x"][:, col] == 0.0), "attacker view leaked suspicion"


def test_unsprung_traps_hidden_from_attacker():
    env = CyberBattleEnv(max_steps=200)
    sim = env.reset(3) and env.backend
    sim = env.backend
    # arm a trap on a discovered host and mark a honeypot discovered
    disc = [h for h in sim.hosts.values() if h.k_discovered]
    assert disc, "need at least one discovered host"
    disc[0].trap_armed = True
    for h in sim.hosts.values():
        if h.is_honeypot:
            h.k_discovered = True
    ag = build_attacker_graph(sim)
    col = NI["is_honeypot_known"]
    for h in sim.hosts.values():
        if (h.is_honeypot or h.trap_armed) and not h.k_trap_known:
            idx = sim.topo.index[h.name]
            assert ag["node_x"][idx, col] == 0.0, \
                f"attacker sees hidden trap/honeypot on {h.name}"


def test_defender_infers_hidden_compromise():
    """Compromise is the defender's LATENT target: it lives in the aux-head
    label (ground truth), never as an input node feature."""
    env = CyberBattleEnv(max_steps=200)
    sim = _play_some(env)
    dg = build_defender_graph(sim)
    assert "compromise_label" in dg
    # the label carries the ground truth...
    for h in sim.hosts.values():
        idx = sim.topo.index[h.name]
        assert dg["compromise_label"][idx] == int(h.compromised)
    # ...but the input feature does NOT (hidden -> stays 0)
    assert np.all(dg["node_x"][:, NI["compromised"]] == 0.0), \
        "compromise ground truth leaked into the defender's input features"


if __name__ == "__main__":
    test_suspicion_never_leaks_to_attacker()
    test_unsprung_traps_hidden_from_attacker()
    test_defender_infers_hidden_compromise()
    print("PASS test_attacker_view_isolation")
