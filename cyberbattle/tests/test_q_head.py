"""The Q-head's speed refactor must not change its output:
  * a precomputed detector probability (det_prob) gives the same Q as computing
    it inside the forward (DQNAgent.learn runs the detector once per batch);
  * the one-gather Q assembly equals the per-action-type loop it replaced.
Skips if torch is not installed."""
import numpy as np

try:
    import torch
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def _loop_assembly(q, h_t, g):
    """Reference: mrk_3's per-type slice-assignment loop."""
    B = h_t.shape[0]
    out = h_t.new_zeros((B, q.n_types, q.n_targets))
    tgt = q.targeted_head(h_t)
    for t in q.targeted_types:
        out[:, t, :] = tgt[:, :, q.targeted_pos[t]]
    if q.global_types:
        glob = q.global_head(g)
        for t in q.global_types:
            out[:, t, :] = glob[:, q.global_pos[t]].unsqueeze(1)
    return out.reshape(B, -1)


def _run():
    from cyberbattle.env.cyberbattle_env import CyberBattleEnv
    from cyberbattle.env.env_config import get_env_config
    from cyberbattle.gnn.aux_heads import CompromiseHead
    from cyberbattle.gnn.encoder import build_encoder
    from cyberbattle.gnn.q_heads import build_attacker_q, build_defender_q

    torch.manual_seed(0)
    for env_name in ("legacy", "relational"):
        env = CyberBattleEnv(cfg=get_env_config(env_name))
        topo, F = env.topo, env.node_dim
        obs = [env.reset(s) for s in range(4)]
        x = torch.as_tensor(np.stack([o["defender"]["node_x"] for o in obs]))
        adj = torch.as_tensor(np.stack([o["adj"] for o in obs])) if env.procedural else None
        for kind in ("mlp", "gnn_deep"):
            dq = build_defender_q(build_encoder(kind, topo, node_dim=F), topo,
                                  use_detection=True)
            dq.set_detection_head(CompromiseHead(build_encoder(kind, topo, node_dim=F)))
            with torch.no_grad():
                inside = dq(x, adj)
                pre = dq(x, adj, det_prob=dq.detection_prob(x, adj))
            assert torch.equal(inside, pre), f"{env_name}/{kind}: det_prob changed Q"

            aq = build_attacker_q(build_encoder(kind, topo, node_dim=F), topo)
            with torch.no_grad():
                h = aq.encoder(x, adj)
                h_t = h[:, aq.attackable_ids, :]
                if adj is None:
                    g = h.mean(dim=1)
                else:
                    valid = torch.diagonal(adj, dim1=-2, dim2=-1).unsqueeze(-1)
                    g = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
                assert torch.equal(aq(x, adj), _loop_assembly(aq, h_t, g)), \
                    f"{env_name}/{kind}: gather assembly != loop"
    print("PASS test_q_head")


def test_q_head():
    if not HAVE_TORCH:
        print("SKIP test_q_head (torch not installed)"); return
    _run()


if __name__ == "__main__":
    test_q_head()
