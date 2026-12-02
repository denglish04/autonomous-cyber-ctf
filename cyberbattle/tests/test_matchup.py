"""Mixed attacker/defender encoder matchups: the attacker gets its own encoder
kind, the defender AND its detector get the defender's kind, and the run's
epsilon decay scales with the run length (eps_decay_frac)."""
import json
import os
import tempfile

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def test_parse_condition():
    from cyberbattle.training.train_loop import parse_condition
    assert parse_condition("gnn") == ("gnn", "gnn")
    assert parse_condition("gnn-mlp") == ("gnn", "mlp")
    assert parse_condition("mlp-gnn") == ("mlp", "gnn")
    for bad in ("cnn", "gnn-cnn", "gnn-mlp-gnn"):
        try:
            parse_condition(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should be rejected")


def test_label():
    from cyberbattle.training.config import RunConfig
    assert RunConfig(encoder="gnn").label == "gnn"
    assert RunConfig(attacker_encoder="mlp", defender_encoder="mlp").label == "mlp"
    assert RunConfig(attacker_encoder="gnn", defender_encoder="mlp").label == "gnn-mlp"


def test_mixed_matchup_encoders():
    if not HAVE_TORCH:
        print("SKIP test_mixed_matchup_encoders (torch not installed)"); return
    from cyberbattle.training.config import RunConfig
    from cyberbattle.training.self_play import run_selfplay

    cfg = RunConfig(attacker_encoder="gnn", defender_encoder="mlp", seed=0,
                    total_steps=200, max_steps=60, eval_every=200, eval_episodes=2)
    cfg.dqn.learn_starts = 100
    cfg.dqn.batch_size = 32
    cfg.dqn.buffer_size = 500
    out = run_selfplay(cfg, log=lambda *a, **k: None)
    ag = out["agents"]
    assert ag["attacker"].q.encoder.kind == "gnn"
    assert ag["defender"].q.encoder.kind == "mlp"
    assert ag["detection"].encoder.kind == "mlp"


def test_run_one_eps_and_payload():
    if not HAVE_TORCH:
        print("SKIP test_run_one_eps_and_payload (torch not installed)"); return
    from cyberbattle.training.train_loop import run_one

    with tempfile.TemporaryDirectory() as d:
        path = run_one("mlp-gnn", 0, 250, d, max_steps=60, eval_every=250,
                       eval_episodes=2, eps_decay_frac=0.8)
        assert os.path.basename(path) == "history_mlp-gnn_seed0.json"
        with open(path) as f:
            p = json.load(f)
    assert p["encoder"] == "mlp-gnn"
    assert p["attacker_encoder"] == "mlp" and p["defender_encoder"] == "gnn"
    assert p["dqn"]["eps_decay_steps"] == 200   # 0.8 * 250


if __name__ == "__main__":
    test_parse_condition(); test_label()
    test_mixed_matchup_encoders(); test_run_one_eps_and_payload()
    print("PASS test_matchup")
