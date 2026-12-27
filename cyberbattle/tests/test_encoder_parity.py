"""GNN and MLP encoders must sit at ~400k params (poster spec) and within 10%
of each other, so the comparison is fair. Also checks forward-pass shapes and
that the full Q-network produces the right action dimension. Skips if torch is
not installed."""
import numpy as np

try:
    import torch
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def _run():
    from cyberbattle.graph_state.topology_spec import Topology
    from cyberbattle.graph_state.feature_schema import NODE_FEATURE_DIM
    from cyberbattle.gnn.encoder import build_encoder, count_params
    from cyberbattle.gnn.q_heads import build_attacker_q, build_defender_q

    topo = Topology()
    gnn = build_encoder("gnn", topo)
    mlp = build_encoder("mlp", topo)
    pg, pm = count_params(gnn), count_params(mlp)
    print(f"GNN params={pg:,}  MLP params={pm:,}")
    assert 300_000 <= pg <= 500_000, f"GNN not ~400k: {pg}"
    assert 300_000 <= pm <= 500_000, f"MLP not ~400k: {pm}"
    assert abs(pg - pm) / max(pg, pm) < 0.10, f"encoders not within 10%: {pg} vs {pm}"

    x = torch.zeros((4, topo.n_nodes, NODE_FEATURE_DIM))
    assert gnn(x).shape == (4, topo.n_nodes, gnn.out_dim)
    assert mlp(x).shape == (4, topo.n_nodes, mlp.out_dim)

    for build_q, dim in ((build_attacker_q, 6 * topo.n_targets),
                         (build_defender_q, 6 * topo.n_targets)):
        q = build_q(build_encoder("gnn", topo), topo)
        out = q(x)
        assert out.shape == (4, dim), (out.shape, dim)
    _ladder_relational()
    print("PASS test_encoder_parity")


def _ladder_relational():
    """mrk_4 ladder on the padded relational layout: every encoder ~400k (within
    5% of each other), per-sample adjacency accepted, Q dims right."""
    from cyberbattle.env.cyberbattle_env import CyberBattleEnv
    from cyberbattle.env.env_config import get_env_config
    from cyberbattle.gnn.encoder import build_encoder, count_params, ENCODER_KINDS
    from cyberbattle.gnn.q_heads import build_attacker_q, build_defender_q

    env = CyberBattleEnv(cfg=get_env_config("relational"))
    topo, F = env.topo, env.node_dim
    obs = [env.reset(s) for s in range(3)]
    x = torch.as_tensor(np.stack([o["defender"]["node_x"] for o in obs]))
    adj = torch.as_tensor(np.stack([o["adj"] for o in obs]))
    counts = {}
    for kind in ENCODER_KINDS:
        enc = build_encoder(kind, topo, node_dim=F)
        counts[kind] = count_params(enc)
        assert enc(x, adj).shape == (3, topo.n_nodes, enc.out_dim), kind
        for build_q, n_act in ((build_attacker_q, env.action_dims["attacker"]),
                               (build_defender_q, env.action_dims["defender"])):
            assert build_q(build_encoder(kind, topo, node_dim=F), topo)(x, adj).shape \
                == (3, n_act), kind
    print("ladder params", counts)
    lo, hi = min(counts.values()), max(counts.values())
    assert 380_000 <= lo and hi <= 420_000, counts
    assert (hi - lo) / hi < 0.05, f"ladder encoders not within 5%: {counts}"


def test_encoder_parity():
    if not HAVE_TORCH:
        print("SKIP test_encoder_parity (torch not installed)"); return
    _run()


if __name__ == "__main__":
    test_encoder_parity()
