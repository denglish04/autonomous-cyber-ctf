"""Observation shapes, determinism, and mask sanity (torch-free)."""
import numpy as np

from cyberbattle.env.cyberbattle_env import CyberBattleEnv
from cyberbattle.graph_state.feature_schema import NODE_FEATURE_DIM, EDGE_FEATURE_DIM


def test_shapes_and_masks():
    env = CyberBattleEnv(max_steps=200)
    obs = env.reset(0)
    N = env.topo.n_nodes
    for who in ("attacker", "defender"):
        g = obs[who]
        assert g["node_x"].shape == (N, NODE_FEATURE_DIM)
        assert g["edge_attr"].shape[1] == EDGE_FEATURE_DIM
        assert g["edge_index"].shape[0] == 2
        mask = obs[who + "_mask"]
        assert mask.dtype == bool and mask.sum() >= 1  # always >=1 (NOOP)


def test_reset_determinism():
    env = CyberBattleEnv(max_steps=200)
    a = env.reset(42)["defender"]["node_x"].copy()
    b = env.reset(42)["defender"]["node_x"].copy()
    assert np.array_equal(a, b), "reset(seed) not deterministic"
    c = env.reset(43)["defender"]["node_x"]
    assert not np.array_equal(a, c), "different seeds gave identical state"


def test_terminates():
    env = CyberBattleEnv(max_steps=50)
    rng = np.random.default_rng(0)
    obs = env.reset(0)
    done = False
    steps = 0
    while not done and steps < 1000:
        a = int(rng.choice(np.flatnonzero(obs["attacker_mask"])))
        d = int(rng.choice(np.flatnonzero(obs["defender_mask"])))
        obs, _, done, info = env.step({"attacker": a, "defender": d})
        steps += 1
    assert done and info["winner"] in ("attacker", "defender")
    assert steps <= 50


if __name__ == "__main__":
    test_shapes_and_masks(); test_reset_determinism(); test_terminates()
    print("PASS test_feature_extraction")
