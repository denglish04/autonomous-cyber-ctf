"""Independent-DQN self-play: attacker and defender learn simultaneously, each
with its own replay buffer and target network. The MLP/GNN encoder is swapped on
BOTH agents together (one `encoder` string per run), so a run is one cell of the
2-conditions x 5-seeds matrix.

Also (optionally) trains the defender's compromise-detection head jointly on the
defender encoder and reports its precision/recall over training — the detection
side of the research question.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

from ..env.cyberbattle_env import CyberBattleEnv
from ..env.sim_backend import SimBackend
from ..gnn.encoder import build_encoder
from ..gnn.q_heads import build_attacker_q, build_defender_q
from ..gnn.aux_heads import CompromiseHead
from ..graph_state.graph_build import build_defender_graph
from .config import RunConfig
from .dqn import DQNAgent


def _make_agent(kind, role, topo, node_shape, action_dim, cfg: RunConfig, seed,
                use_detection=False):
    enc = build_encoder(kind, topo)
    tenc = build_encoder(kind, topo)
    if role == "attacker":
        q, tq = build_attacker_q(enc, topo), build_attacker_q(tenc, topo)
    else:
        q = build_defender_q(enc, topo, use_detection=use_detection)
        tq = build_defender_q(tenc, topo, use_detection=use_detection)
    return DQNAgent(q, tq, action_dim, node_shape, cfg.dqn, seed=seed, device=cfg.device)


def run_selfplay(cfg: RunConfig, log=print):
    torch.manual_seed(cfg.seed)
    env = CyberBattleEnv(backend=SimBackend(max_steps=cfg.max_steps), max_steps=cfg.max_steps)
    topo = env.topo
    from ..graph_state.feature_schema import NODE_FEATURE_DIM
    node_shape = (topo.n_nodes, NODE_FEATURE_DIM)

    atk = _make_agent(cfg.encoder, "attacker", topo, node_shape,
                      env.action_dims["attacker"], cfg, cfg.seed)
    dfn = _make_agent(cfg.encoder, "defender", topo, node_shape,
                      env.action_dims["defender"], cfg, cfg.seed + 10_000,
                      use_detection=cfg.aux_detection)

    # defender detection head shares the defender's online encoder; its detached
    # per-node compromise prediction is fed into the defender policy (both online
    # and target Q-nets) so a better detector interdicts/evicts better.
    det_head = det_opt = None
    det_buf = deque(maxlen=20_000)
    if cfg.aux_detection:
        det_head = CompromiseHead(dfn.q.encoder).to(cfg.device)
        det_opt = torch.optim.Adam(
            [p for p in det_head.parameters() if p.requires_grad], lr=cfg.aux_lr)
        dfn.q.set_detection_head(det_head)
        dfn.target.set_detection_head(det_head)

    history = {"step": [], "attacker_winrate_train": [], "attacker_winrate_eval": [],
               "det_precision": [], "det_recall": [], "episode_len_eval": []}
    recent_wins = deque(maxlen=cfg.winrate_window)

    # a separate env for evaluation so it never mutates the training rollout state
    eval_env = CyberBattleEnv(backend=SimBackend(max_steps=cfg.max_steps),
                              max_steps=cfg.max_steps)

    obs = env.reset(cfg.seed)
    ep_seed = cfg.seed
    rng = np.random.default_rng(cfg.seed)

    for step in range(1, cfg.total_steps + 1):
        a = atk.act(obs["attacker"]["node_x"], obs["attacker_mask"], step)
        d = dfn.act(obs["defender"]["node_x"], obs["defender_mask"], step)
        ax, dx = obs["attacker"]["node_x"], obs["defender"]["node_x"]
        amask, dmask = obs["attacker_mask"], obs["defender_mask"]

        nobs, rew, done, info = env.step({"attacker": a, "defender": d})

        atk.store(ax, amask, a, rew["attacker"], nobs["attacker"]["node_x"],
                  nobs["attacker_mask"], done)
        dfn.store(dx, dmask, d, rew["defender"], nobs["defender"]["node_x"],
                  nobs["defender_mask"], done)

        # detection head training sample (defender vantage, ground-truth labels)
        if cfg.aux_detection:
            dg = nobs["defender"]
            det_buf.append((dg["node_x"], dg["compromise_label"]))

        obs = nobs
        if step % cfg.dqn.train_freq == 0:
            atk.learn(); dfn.learn()
            _train_detection(det_head, det_opt, det_buf, cfg, rng)

        if done:
            recent_wins.append(1 if info["winner"] == "attacker" else 0)
            ep_seed += 1
            obs = env.reset(ep_seed)

        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            ev = evaluate(eval_env, atk, dfn, det_head, cfg, base_seed=100_000 + step)
            history["step"].append(step)
            history["attacker_winrate_train"].append(
                float(np.mean(recent_wins)) if recent_wins else 0.0)
            history["attacker_winrate_eval"].append(ev["attacker_winrate"])
            history["det_precision"].append(ev["precision"])
            history["det_recall"].append(ev["recall"])
            history["episode_len_eval"].append(ev["avg_len"])
            log(f"[{cfg.encoder} seed{cfg.seed}] step {step:6d} "
                f"eval atk-win {ev['attacker_winrate']:.2f} "
                f"det P/R {ev['precision']:.2f}/{ev['recall']:.2f} "
                f"len {ev['avg_len']:.0f} eps {atk.epsilon(step):.2f}")

    return {"config": cfg, "history": history,
            "agents": {"attacker": atk, "defender": dfn, "detection": det_head}}


def _train_detection(det_head, det_opt, det_buf, cfg, rng):
    if det_head is None or len(det_buf) < cfg.aux_batch:
        return
    idx = rng.integers(0, len(det_buf), size=cfg.aux_batch)
    xs = np.stack([det_buf[i][0] for i in idx])
    ys = np.stack([det_buf[i][1] for i in idx])
    xt = torch.as_tensor(xs, dtype=torch.float32, device=cfg.device)
    yt = torch.as_tensor(ys, dtype=torch.long, device=cfg.device)
    logits = det_head(xt)                      # [B, N, 2]
    # class-weight: compromise is rare -> upweight positives (raised to lift recall
    # off the floor; the "defender misses most of it" symptom)
    w = torch.tensor([1.0, 8.0], device=cfg.device)
    loss = nn.functional.cross_entropy(logits.reshape(-1, 2), yt.reshape(-1), weight=w)
    det_opt.zero_grad(); loss.backward(); det_opt.step()


@torch.no_grad()
def evaluate(env, atk, dfn, det_head, cfg: RunConfig, base_seed):
    wins = 0
    lengths = []
    tp = fp = fn = 0
    for e in range(cfg.eval_episodes):
        obs = env.reset(base_seed + e)
        done = False
        steps = 0
        while not done:
            a = atk.act(obs["attacker"]["node_x"], obs["attacker_mask"], 0, greedy=True)
            d = dfn.act(obs["defender"]["node_x"], obs["defender_mask"], 0, greedy=True)
            obs, rew, done, info = env.step({"attacker": a, "defender": d})
            steps += 1
            if det_head is not None:
                dg = obs["defender"]
                xt = torch.as_tensor(dg["node_x"][None], dtype=torch.float32, device=cfg.device)
                pred = det_head.predict(xt)[0].cpu().numpy()
                y = dg["compromise_label"]
                tp += int(((pred == 1) & (y == 1)).sum())
                fp += int(((pred == 1) & (y == 0)).sum())
                fn += int(((pred == 0) & (y == 1)).sum())
        wins += 1 if info["winner"] == "attacker" else 0
        lengths.append(steps)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"attacker_winrate": wins / cfg.eval_episodes,
            "avg_len": float(np.mean(lengths)),
            "precision": precision, "recall": recall}
