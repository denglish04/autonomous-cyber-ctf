"""The relational env's winnability changes (torch-free):
  * reward overrides apply per env (legacy keeps the YAML table) and parse from
    --env-set reward.<side>.<key>=v, surviving to_dict/from_dict;
  * trap_budget stops the defender arming more than that many traps;
  * attacker_first: a key foothold held at the start of a step opens the crown even
    if the defender blocks that foothold in the same step (defender-first: locked);
  * crown_shaping telescopes: the episode's shaping sums to k * (phi_T - phi_0);
  * stalling and losing cost the same (-80); useful_actions_only blocks loop actions;
  * the static-opponent modes train only the learning side (needs torch)."""
import numpy as np
from dataclasses import replace

from cyberbattle.env.cyberbattle_env import CyberBattleEnv
from cyberbattle.env.env_config import EnvConfig, get_env_config
from cyberbattle.graph_state.feature_schema import AttackerAction as AA, DefenderAction as DA


def test_reward_overrides():
    leg = CyberBattleEnv(cfg=get_env_config("legacy")).backend.R
    rel = CyberBattleEnv(cfg=get_env_config("relational")).backend.R
    assert leg.attacker["flood_success"] == 8.0 and leg.attacker["key_bonus"] == 0.0
    assert rel.attacker["flood_success"] == 0.0 and rel.attacker["successful_exploit"] == 200.0
    # the only defender change: a sprung trap pays the same as surviving (any win = 100)
    assert rel.defender["trap_triggered"] == rel.defender["successful_defense"] == 100.0
    assert {k: v for k, v in rel.defender.items() if k != "trap_triggered"} == \
        {k: v for k, v in leg.defender.items() if k != "trap_triggered"}
    cfg = get_env_config("relational", "reward.attacker.trap_hit=-10,trap_budget=3")
    t = cfg.reward_table()
    assert t[("attacker", "trap_hit")] == -10.0 and t[("attacker", "key_bonus")] == 20.0
    assert cfg.trap_budget == 3
    assert EnvConfig.from_dict(cfg.to_dict()) == cfg, "round trip lost overrides"


def test_trap_budget():
    env = CyberBattleEnv(cfg=get_env_config("relational"))
    T = env.n_targets
    obs = env.reset(0)
    noop = AA.NOOP * T
    for _ in range(env.backend.cfg.trap_budget):
        ok = np.flatnonzero(obs["defender_mask"][DA.TRAP_SET * T:(DA.TRAP_SET + 1) * T])
        assert ok.size, "budget not reached but no trap allowed"
        obs, _, done, _ = env.step({"attacker": noop, "defender": DA.TRAP_SET * T + ok[0]})
        assert not done
    assert not obs["defender_mask"][DA.TRAP_SET * T:(DA.TRAP_SET + 1) * T].any(), \
        "trap_budget did not stop further traps"


def _key_scenario(attacker_first):
    """Attacker holds the crown's key foothold; this step it exploits the crown
    while the defender blocks that key holder."""
    cfg = replace(get_env_config("relational"), attacker_first=attacker_first)
    env = CyberBattleEnv(cfg=cfg)
    for seed in range(50):
        env.reset(seed)
        b = env.backend
        crown = b.hosts[b.crown]
        keys = [h for h in b.hosts.values() if h.key_holder
                and b.topo.subnet[h.name] == b.topo.subnet[b.crown]]
        if keys:
            break
    key = keys[0]
    key.compromised = key.k_owned = True
    crown.k_discovered = crown.k_scanned = True
    b._recompute_reachable()
    b._exploit_success = lambda hs, throttled: True        # deterministic
    T = env.n_targets
    a = AA.EXPLOIT * T + b.topo.attackable_index[b.crown]
    d = DA.BLOCK_REQUEST * T + b.topo.attackable_index[key.name]
    _, _, done, info = env.step({"attacker": a, "defender": d})
    return done, info


def test_attacker_first():
    done, info = _key_scenario(attacker_first=True)
    assert done and info["winner"] == "attacker", info["events"]
    done, info = _key_scenario(attacker_first=False)
    assert not done and any(e.startswith("exploit_locked") for e in info["events"]), \
        "defender-first should evict the key before the crown exploit"


def test_shaping_telescopes():
    env = CyberBattleEnv(cfg=get_env_config("relational"))
    k = env.backend.cfg.crown_shaping
    for seed in range(5):
        rng = np.random.default_rng(seed)
        obs = env.reset(seed)
        phi0 = env.backend._phi()
        total, done = 0.0, False
        while not done:
            a = int(rng.choice(np.flatnonzero(obs["attacker_mask"])))
            d = int(rng.choice(np.flatnonzero(obs["defender_mask"])))
            obs, _, done, info = env.step({"attacker": a, "defender": d})
            total += info.get("shaping", 0.0)
        assert abs(total - k * (env.backend._phi() - phi0)) < 1e-6, (total, phi0)


def test_stall_costs_like_a_loss():
    """A NOOP attacker vs a passive defender: 60 x step + defeat = -80, the same as a
    sprung trap (trap_hit + defeat), so neither stalling nor suicide pays."""
    env = CyberBattleEnv(cfg=get_env_config("relational"))
    R = env.backend.R.attacker
    T = env.n_targets
    env.reset(0)
    total, done = 0.0, False
    while not done:
        _, r, done, info = env.step({"attacker": AA.NOOP * T, "defender": DA.NOOP * T})
        total += r["attacker"]
    stall = env.backend.max_steps * R["step"] + R["defeat"]
    assert abs(total - stall) < 1e-9, (total, stall)
    assert abs(stall - (R["trap_hit"] + R["defeat"])) < 1e-9, "stall != trap cost"


def test_useful_actions_only():
    env = CyberBattleEnv(cfg=get_env_config("relational"))
    T = env.n_targets
    obs = env.reset(0)
    b = env.backend
    scan = np.flatnonzero(obs["attacker_mask"][AA.SCAN * T:(AA.SCAN + 1) * T])
    obs, _, _, _ = env.step({"attacker": AA.SCAN * T + scan[0], "defender": DA.NOOP * T})
    assert not obs["attacker_mask"][AA.SCAN * T + scan[0]], "rescan still allowed"
    m = obs["attacker_mask"]
    for name, hs in b.hosts.items():
        ti = b.topo.attackable_index[name]
        if m[AA.EXPLOIT * T + ti]:
            assert hs.k_vuln_known, f"blind exploit allowed on {name}"
        if hs.flood_disrupted:
            assert not m[AA.FLOOD * T + ti], f"re-flood allowed on {name}"


def test_static_modes():
    try:
        import torch  # noqa: F401
    except Exception:
        print("SKIP test_static_modes (torch not installed)"); return
    from cyberbattle.training.config import RunConfig
    from cyberbattle.training.self_play import run_selfplay
    for opp, atk_learns, def_learns in (("static_attacker", False, True),
                                        ("static_defender", True, False)):
        cfg = RunConfig(encoder="mlp", seed=0, total_steps=400, eval_every=400,
                        eval_episodes=2, env=get_env_config("relational"), opponent=opp)
        cfg.dqn.learn_starts = 100
        cfg.dqn.batch_size = 16
        cfg.dqn.buffer_size = 500
        out = run_selfplay(cfg, log=lambda *a, **k: None)
        a, d = out["agents"]["attacker"], out["agents"]["defender"]
        assert (a.learn_steps > 0) == atk_learns, (opp, a.learn_steps)
        assert (d.learn_steps > 0) == def_learns, (opp, d.learn_steps)
        assert ("attacker_winrate_vs_passive" in out["history"]) == atk_learns


if __name__ == "__main__":
    test_reward_overrides(); test_trap_budget(); test_attacker_first(); test_shaping_telescopes()
    test_stall_costs_like_a_loss(); test_useful_actions_only(); test_static_modes()
    print("PASS test_winnability")
