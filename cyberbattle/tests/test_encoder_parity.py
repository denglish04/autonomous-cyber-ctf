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
    print("PASS test_encoder_parity")


def test_encoder_parity():
    if not HAVE_TORCH:
        print("SKIP test_encoder_parity (torch not installed)"); return
    _run()


if __name__ == "__main__":
    test_encoder_parity()
