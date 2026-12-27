"""Observation shapes, determinism, and mask sanity (torch-free), on the legacy
(mrk_3) env and the procedural/relational env."""
import numpy as np

from cyberbattle.env.cyberbattle_env import CyberBattleEnv
from cyberbattle.env.env_config import get_env_config
from cyberbattle.graph_state.feature_schema import EDGE_FEATURE_DIM

ENVS = ("legacy", "relational")


def _env(name, max_steps=200):
    return CyberBattleEnv(max_steps=max_steps, cfg=get_env_config(name))


def test_shapes_and_masks():
    for name in ENVS:
        env = _env(name)
        obs = env.reset(0)
        N = env.topo.n_nodes
        for who in ("attacker", "defender"):
            g = obs[who]
            assert g["node_x"].shape == (N, env.node_dim), (name, g["node_x"].shape)
            assert g["edge_attr"].shape[1] == EDGE_FEATURE_DIM
            assert g["edge_index"].shape[0] == 2
            mask = obs[who + "_mask"]
            assert mask.dtype == bool and mask.sum() >= 1  # always >=1 (NOOP)
        A = obs["adj"]
        assert A.shape == (N, N) and np.array_equal(A, A.T), name
        assert set(np.unique(A)) <= {0.0, 1.0}, name


def test_reset_determinism():
    for name in ENVS:
        env = _env(name)
        a = env.reset(42)["defender"]["node_x"].copy()
        adj_a = env.reset(42)["adj"].copy()
        b = env.reset(42)["defender"]["node_x"].copy()
        assert np.array_equal(a, b), f"{name}: reset(seed) not deterministic"
        o = env.reset(43)
        assert not np.array_equal(a, o["defender"]["node_x"]), \
            f"{name}: different seeds gave identical state"
        if env.procedural:   # a new network every episode
            assert not np.array_equal(adj_a, o["adj"]), "procedural graph did not change"


def test_terminates():
    for name in ENVS:
        env = _env(name, max_steps=50)
        limit = env.backend.max_steps
        rng = np.random.default_rng(0)
        obs = env.reset(0)
        done = False
        steps = 0
        while not done and steps < 1000:
            a = int(rng.choice(np.flatnonzero(obs["attacker_mask"])))
            d = int(rng.choice(np.flatnonzero(obs["defender_mask"])))
            obs, _, done, info = env.step({"attacker": a, "defender": d})
            steps += 1
        assert done and info["winner"] in ("attacker", "defender"), name
        assert steps <= limit, (name, steps, limit)


if __name__ == "__main__":
    test_shapes_and_masks(); test_reset_determinism(); test_terminates()
    print("PASS test_feature_extraction")
