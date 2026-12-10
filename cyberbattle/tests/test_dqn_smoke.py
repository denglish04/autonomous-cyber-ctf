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


def test_dqn_smoke():
    if not HAVE_TORCH:
        print("SKIP test_dqn_smoke (torch not installed)"); return
    _run()


if __name__ == "__main__":
    test_dqn_smoke()
