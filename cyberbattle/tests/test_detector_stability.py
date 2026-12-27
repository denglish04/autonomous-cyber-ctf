"""The defender's compromise detector must not be able to collapse:
  * it owns its encoder, so DQN updates never change its parameters;
  * its training batches always contain positive frames once any have been seen,
    even if every recent frame is negative (passive attacker);
  * the guard restores the best snapshot after sustained zero recall.
Skips if torch is not installed."""
from collections import deque

import numpy as np

try:
    import torch
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def _build(kind="gnn", env_name="legacy"):
    from cyberbattle.env.cyberbattle_env import CyberBattleEnv
    from cyberbattle.env.env_config import get_env_config
    from cyberbattle.gnn.aux_heads import CompromiseHead
    from cyberbattle.gnn.encoder import build_encoder
    from cyberbattle.training.config import RunConfig
    from cyberbattle.training.self_play import _make_agent

    cfg = RunConfig(encoder=kind)
    cfg.dqn.buffer_size = 600
    cfg.dqn.learn_starts = 64
    cfg.dqn.batch_size = 32
    env = CyberBattleEnv(max_steps=50, cfg=get_env_config(env_name))
    topo = env.topo
    node_shape = (topo.n_nodes, env.node_dim)
    dfn = _make_agent(kind, "defender", topo, node_shape, env.action_dims["defender"],
                      cfg, 0, use_detection=True, use_adj=env.procedural)
    det = CompromiseHead(build_encoder(kind, topo, node_dim=env.node_dim))
    dfn.q.set_detection_head(det)
    dfn.target.set_detection_head(det)
    return env, dfn, det


def _check_isolated_from_dqn():
    for env_name, kinds in (("legacy", ("gnn", "mlp")), ("relational", ("gnn_deep", "mlp"))):
        for kind in kinds:
            env, dfn, det = _build(kind, env_name)
            q_ids = {id(p) for p in dfn.q.parameters()}
            assert not any(id(p) in q_ids for p in det.parameters()), \
                f"{kind}: detector shares parameters with the DQN"
            before = [p.detach().clone() for p in det.parameters()]
            rng = np.random.default_rng(0)
            obs = env.reset(0)
            ep = 0
            for _ in range(200):
                mask = obs["defender_mask"]
                d = int(rng.choice(np.flatnonzero(mask)))
                a = int(rng.choice(np.flatnonzero(obs["attacker_mask"])))
                adj = obs["adj"] if env.procedural else None
                nobs, rew, done, _ = env.step({"attacker": a, "defender": d})
                dfn.store(obs["defender"]["node_x"], mask, d, rew["defender"],
                          nobs["defender"]["node_x"], nobs["defender_mask"], done, adj)
                if done:
                    ep += 1
                    obs = env.reset(ep)
                else:
                    obs = nobs
            for _ in range(30):
                dfn.learn()
            assert dfn.learn_steps > 0
            for b, p in zip(before, det.parameters()):
                assert torch.equal(b, p.detach()), \
                    f"{env_name}/{kind}: DQN learning changed the detector"
    print("PASS detector isolated from DQN updates")


def _check_positive_sampling():
    from cyberbattle.training.self_play import sample_detection_batch
    N, F = 5, 3
    neg = (np.zeros((N, F), np.float32), np.zeros(N, np.int64))
    pos = (np.ones((N, F), np.float32), np.array([0, 1, 0, 0, 0]))
    det_buf = deque([neg] * 500)            # every recent frame negative
    det_pos = deque([pos] * 3)              # a few old positive frames
    rng = np.random.default_rng(0)
    xs, ys, _ = sample_detection_batch(det_buf, det_pos, 128, rng)
    assert xs.shape == (128, N, F)
    assert (ys.sum(axis=1) > 0).sum() == 64, "half the batch must be positive frames"
    xs, ys, _ = sample_detection_batch(det_buf, deque(), 128, rng)   # none seen yet
    assert ys.sum() == 0 and xs.shape[0] == 128
    print("PASS positive-frame sampling")


def _check_guard_restores():
    from cyberbattle.training.self_play import DetectorGuard
    head = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(head.parameters())
    g = DetectorGuard(patience=2)
    assert not g.update({"precision": 0.8, "recall": 0.6, "positives": 10}, head, opt)
    good = [p.detach().clone() for p in head.parameters()]
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
    assert not g.update({"precision": 0.0, "recall": 0.0, "positives": 0}, head, opt)
    assert not g.update({"precision": 0.0, "recall": 0.0, "positives": 7}, head, opt)
    assert g.update({"precision": 0.0, "recall": 0.0, "positives": 7}, head, opt)
    for b, p in zip(good, head.parameters()):
        assert torch.equal(b, p.detach())
    assert g.n_restores == 1
    print("PASS guard restores best detector")


def test_detector_stability():
    if not HAVE_TORCH:
        print("SKIP test_detector_stability (torch not installed)"); return
    _check_isolated_from_dqn()
    _check_positive_sampling()
    _check_guard_restores()


if __name__ == "__main__":
    test_detector_stability()
