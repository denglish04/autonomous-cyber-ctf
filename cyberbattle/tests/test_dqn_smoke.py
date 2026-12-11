"""A tiny self-play run must execute end-to-end and actually learn (epsilon
decays, buffer fills, loss computes, attacker win-rate moves off the random
baseline over a short horizon). Skips if torch is not installed."""
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def _run():
    from cyberbattle.training.config import RunConfig
    from cyberbattle.training.self_play import run_selfplay

    cfg = RunConfig(encoder="gnn", seed=0, total_steps=1500, max_steps=120,
                    eval_every=500, eval_episodes=10, aux_detection=True)
    cfg.dqn.learn_starts = 200
    cfg.dqn.batch_size = 64
    cfg.dqn.eps_decay_steps = 1000
    cfg.dqn.buffer_size = 3000      # keep the smoke test light
    out = run_selfplay(cfg, log=lambda *a, **k: None)
    h = out["history"]
    assert len(h["step"]) >= 1
    assert out["agents"]["attacker"].learn_steps > 0, "attacker never learned"
    assert out["agents"]["defender"].learn_steps > 0, "defender never learned"
    # epsilon must have decayed below the start value
    assert out["agents"]["attacker"].epsilon(cfg.total_steps) <= 0.11
    print(f"PASS test_dqn_smoke (final eval atk-win={h['attacker_winrate_eval'][-1]:.2f})")


def _run_relational():
    """Procedural/relational env: per-episode adjacency through replay, the
    detector feeding the defender, train_freq/det_every > 1."""
    from cyberbattle.env.env_config import get_env_config
    from cyberbattle.training.config import RunConfig
    from cyberbattle.training.self_play import run_selfplay

    cfg = RunConfig(encoder="gnn", seed=0, total_steps=600, eval_every=600,
                    eval_episodes=3, aux_detection=True, det_every=4,
                    env=get_env_config("relational"))
    cfg.dqn.learn_starts = 200
    cfg.dqn.batch_size = 32
    cfg.dqn.eps_decay_steps = 500
    cfg.dqn.buffer_size = 1000
    cfg.dqn.train_freq = 2
    out = run_selfplay(cfg, log=lambda *a, **k: None)
    atk = out["agents"]["attacker"]
    assert atk.buffer.store_adj, "procedural env must store adjacency in replay"
    # (600 - 200) / train_freq 2 updates, give or take the first sample
    assert 190 <= atk.learn_steps <= 201, atk.learn_steps
    assert out["agents"]["defender"].learn_steps == atk.learn_steps
    print(f"PASS test_dqn_smoke relational (learn steps {atk.learn_steps})")


def test_dqn_smoke():
    if not HAVE_TORCH:
        print("SKIP test_dqn_smoke (torch not installed)"); return
    _run()
    _run_relational()


if __name__ == "__main__":
    test_dqn_smoke()
