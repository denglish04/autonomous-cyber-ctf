"""Independent-DQN self-play: attacker and defender learn simultaneously, each
with its own replay buffer and target network. Each agent's MLP/GNN encoder is set
independently (`cfg.atk_enc` / `cfg.def_enc`; the defender's detector follows the
defender), so a run is one cell of the attacker x defender matchup matrix.

Also (optionally) trains the defender's compromise-detection head jointly on the
defender encoder and reports its precision/recall over training — the detection
side of the research question.
"""
from __future__ import annotations

import copy
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from ..env.cyberbattle_env import CyberBattleEnv
from ..env.sim_backend import SimBackend
from ..gnn.encoder import build_encoder
from ..gnn.q_heads import build_attacker_q, build_defender_q
from ..gnn.aux_heads import CompromiseHead
from ..graph_state.feature_schema import DefenderAction as DA
from ..graph_state.graph_build import build_defender_graph
from .config import RunConfig
from .dqn import DQNAgent


def build_qnet(kind, role, topo, node_dim, use_detection=False):
    enc = build_encoder(kind, topo, node_dim=node_dim)
    if role == "attacker":
        return build_attacker_q(enc, topo)
    return build_defender_q(enc, topo, use_detection=use_detection)


def make_env(cfg: RunConfig):
    env_cfg = cfg.env
    return CyberBattleEnv(backend=SimBackend(max_steps=cfg.max_steps, cfg=env_cfg))


def _make_agent(kind, role, topo, node_shape, action_dim, cfg: RunConfig, seed,
                use_detection=False, use_adj=False):
    node_dim = node_shape[1]
    q = build_qnet(kind, role, topo, node_dim, use_detection)
    tq = build_qnet(kind, role, topo, node_dim, use_detection)
    return DQNAgent(q, tq, action_dim, node_shape, cfg.dqn, seed=seed, device=cfg.device,
                    use_adj=use_adj)


def run_selfplay(cfg: RunConfig, log=print):
    torch.manual_seed(cfg.seed)
    env = make_env(cfg)
    topo = env.topo                      # fixed network shape (padded in procedural envs)
    node_shape = (topo.n_nodes, env.node_dim)
    use_adj = env.procedural             # a new graph every episode -> feed it in

    atk = _make_agent(cfg.atk_enc, "attacker", topo, node_shape,
                      env.action_dims["attacker"], cfg, cfg.seed, use_adj=use_adj)
    dfn = _make_agent(cfg.def_enc, "defender", topo, node_shape,
                      env.action_dims["defender"], cfg, cfg.seed + 10_000,
                      use_detection=cfg.aux_detection, use_adj=use_adj)

    # defender detection head has its OWN encoder (same kind as the condition),
    # trained only by the detection loss — the DQN optimizer never touches it, so
    # policy updates cannot rewrite the features under the classifier (the cause
    # of the observed P/R 0/0 collapses). Its detached per-node compromise
    # prediction is fed into the defender policy (online + target Q-nets) so a
    # better detector interdicts/evicts better.
    det_head = det_opt = None
    det_buf = deque(maxlen=20_000)    # all recent frames
    det_pos = deque(maxlen=20_000)    # frames with >=1 compromised node (never starved)
    det_guard = DetectorGuard()
    if cfg.aux_detection:
        det_head = CompromiseHead(
            build_encoder(cfg.def_enc, topo, node_dim=env.node_dim)).to(cfg.device)
        det_opt = torch.optim.Adam(det_head.parameters(), lr=cfg.aux_lr)
        dfn.q.set_detection_head(det_head)
        dfn.target.set_detection_head(det_head)

    history = {"step": [], "attacker_winrate_train": [], "attacker_winrate_eval": [],
               "det_precision": [], "det_recall": [], "episode_len_eval": [],
               "det_positives": [], "det_restored_at": []}
    opponent = OPPONENT_ALIASES.get(cfg.opponent, cfg.opponent)
    if opponent not in OPPONENTS:
        raise ValueError(f"opponent must be one of {OPPONENTS}, got {cfg.opponent!r}")
    learn_atk = opponent != "static_attacker"
    learn_def = opponent != "static_defender"
    if learn_atk:
        history["attacker_winrate_vs_passive"] = []
    def_noop = (len(DA) - 1) * env.n_targets      # NOOP is the last defender action type
    # the policy that ACTS for the attacker; `atk` stays the DQN agent (checkpoint)
    atk_play = atk
    if not learn_atk:
        # static attacker: the scripted graph-aware attacker (wins 100% vs a passive
        # defender); only the defender and its detector learn
        atk_play = ScriptedAttacker([topo.index[n] for n in topo.attackable], seed=cfg.seed)
    learner = atk if learn_atk else dfn           # for epsilon in the log
    recent_wins = deque(maxlen=cfg.winrate_window)

    # a separate env for evaluation so it never mutates the training rollout state
    eval_env = make_env(cfg)

    obs = env.reset(cfg.seed)
    ep_seed = cfg.seed
    rng = np.random.default_rng(cfg.seed)

    for step in range(1, cfg.total_steps + 1):
        adj = obs["adj"] if use_adj else None
        a = atk_play.act(obs["attacker"]["node_x"], obs["attacker_mask"], step, adj=adj)
        d = dfn.act(obs["defender"]["node_x"], obs["defender_mask"], step, adj=adj) \
            if learn_def else def_noop
        ax, dx = obs["attacker"]["node_x"], obs["defender"]["node_x"]
        amask, dmask = obs["attacker_mask"], obs["defender_mask"]

        nobs, rew, done, info = env.step({"attacker": a, "defender": d})

        # the graph is static within an episode, so x and nx share `adj`
        if learn_atk:
            atk.store(ax, amask, a, rew["attacker"], nobs["attacker"]["node_x"],
                      nobs["attacker_mask"], done, adj)
        if learn_def:
            dfn.store(dx, dmask, d, rew["defender"], nobs["defender"]["node_x"],
                      nobs["defender_mask"], done, adj)

        # detection head training sample (defender vantage, ground-truth labels)
        if cfg.aux_detection:
            dg = nobs["defender"]
            sample = (dg["node_x"], dg["compromise_label"], adj)
            det_buf.append(sample)
            if sample[1].any():
                det_pos.append(sample)

        obs = nobs
        if step % cfg.dqn.train_freq == 0:
            if learn_atk:
                atk.learn()
            if learn_def:
                dfn.learn()
        if step % cfg.det_every == 0:
            _train_detection(det_head, det_opt, det_buf, det_pos, cfg, rng)

        if done:
            recent_wins.append(1 if info["winner"] == "attacker" else 0)
            ep_seed += 1
            obs = env.reset(ep_seed)

        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            ev = evaluate(eval_env, atk_play, dfn if opponent != "static_defender" else None,
                          det_head, cfg, base_seed=cfg.eval_seed)
            ev_p = evaluate(eval_env, atk, None, None, cfg, base_seed=cfg.eval_seed) \
                if learn_atk else None
            history["step"].append(step)
            history["attacker_winrate_train"].append(
                float(np.mean(recent_wins)) if recent_wins else 0.0)
            history["attacker_winrate_eval"].append(ev["attacker_winrate"])
            if ev_p is not None:
                history["attacker_winrate_vs_passive"].append(ev_p["attacker_winrate"])
            history["det_precision"].append(ev["precision"])
            history["det_recall"].append(ev["recall"])
            history["det_positives"].append(ev["positives"])
            history["episode_len_eval"].append(ev["avg_len"])
            if det_head is not None and det_guard.update(ev, det_head, det_opt):
                history["det_restored_at"].append(step)
                log(f"[{cfg.label} seed{cfg.seed}] step {step:6d} [detector restored "
                    f"to best snapshot, F1 {det_guard.best_f1:.2f}]")
            log(f"[{cfg.label} seed{cfg.seed}] step {step:6d} "
                f"eval atk-win {ev['attacker_winrate']:.2f}"
                + (f" (vs passive {ev_p['attacker_winrate']:.2f}) " if ev_p else " ") +
                f"det P/R {ev['precision']:.2f}/{ev['recall']:.2f} (pos {ev['positives']}) "
                f"len {ev['avg_len']:.0f} eps {learner.epsilon(step):.2f}")

    return {"config": cfg, "history": history,
            "agents": {"attacker": atk, "defender": dfn, "detection": det_head},
            "det_restores": det_guard.n_restores}


OPPONENTS = ("learn", "static_defender", "static_attacker")
OPPONENT_ALIASES = {"passive": "static_defender"}


class ScriptedAttacker:
    """The scripted graph-aware attacker behind the DQNAgent.act interface, used as
    the fixed opponent a learning defender trains against (--opponent static_attacker)."""

    def __init__(self, target_ids, seed=0):
        from ..eval.heuristics import RelationalAttacker
        self.policy = RelationalAttacker(target_ids, seed=seed)
        self.q = None

    def act(self, x, mask, global_step=0, greedy=False, adj=None):
        return self.policy.act(x, mask, adj)


def save_checkpoint(path, cfg: RunConfig, atk, dfn, det_head):
    """Final policy weights for cross-play and the graph-size transfer test."""
    torch.save({
        "attacker_encoder": cfg.atk_enc,
        "defender_encoder": cfg.def_enc,
        "condition": cfg.label,
        "seed": cfg.seed,
        "aux_detection": cfg.aux_detection,
        "env": cfg.env.to_dict(),
        "attacker_q": atk.q.state_dict(),
        "defender_q": dfn.q.state_dict(),
        "det_head": det_head.state_dict() if det_head is not None else None,
    }, path)


def load_checkpoint(path, topo, device="cpu", node_dim=None):
    """Rebuild the online attacker/defender Q-nets (+ detector) from a checkpoint
    onto layout `topo` (may be a BIGGER layout than training for size-agnostic
    encoders). Returns (meta, attacker_q, defender_q, det_head_or_None)."""
    from ..env.env_config import EnvConfig
    from ..graph_state.feature_schema import NODE_FEATURE_DIM, LEGACY_NODE_FEATURE_DIM
    ck = torch.load(path, map_location=device, weights_only=False)
    env_cfg = EnvConfig.from_dict(ck.get("env"))
    if node_dim is None:
        node_dim = NODE_FEATURE_DIM if env_cfg.procedural else LEGACY_NODE_FEATURE_DIM
    use_det = bool(ck["aux_detection"])
    aq = build_qnet(ck["attacker_encoder"], "attacker", topo, node_dim).to(device)
    dq = build_qnet(ck["defender_encoder"], "defender", topo, node_dim, use_det).to(device)
    aq.load_state_dict(ck["attacker_q"])
    dq.load_state_dict(ck["defender_q"])
    det = None
    if use_det and ck["det_head"] is not None:
        det = CompromiseHead(build_encoder(ck["defender_encoder"], topo,
                                           node_dim=node_dim)).to(device)
        det.load_state_dict(ck["det_head"])
        dq.set_detection_head(det)
    aq.eval(); dq.eval()
    meta = {k: ck[k] for k in ("attacker_encoder", "defender_encoder", "condition", "seed")}
    meta["env"] = env_cfg
    return meta, aq, dq, det


class DetectorGuard:
    """Safety net: snapshot the best detector (by eval F1 over evals that contain
    compromised nodes) and restore it if recall sits at 0 for `patience`
    consecutive evals that had positives."""

    def __init__(self, patience=2):
        self.patience = patience
        self.best_f1 = -1.0
        self.best_state = None
        self.zero_streak = 0
        self.n_restores = 0

    def update(self, ev, det_head, det_opt):
        if ev.get("positives", 0) == 0:
            return False                      # nothing to detect: no evidence either way
        p, r = ev["precision"], ev["recall"]
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        if f1 > self.best_f1:
            self.best_f1 = f1
            self.best_state = copy.deepcopy(det_head.state_dict())
        self.zero_streak = self.zero_streak + 1 if r == 0 else 0
        if self.zero_streak >= self.patience and self.best_state is not None \
                and self.best_f1 > 0:
            det_head.load_state_dict(self.best_state)
            det_opt.state.clear()             # drop Adam moments from the collapsed run
            self.zero_streak = 0
            self.n_restores += 1
            return True
        return False


def sample_detection_batch(det_buf, det_pos, batch, rng):
    """Half the batch from positive frames (once any exist), half from all recent
    frames, so the positive class never disappears from training."""
    n_pos = batch // 2 if len(det_pos) else 0
    pi = rng.integers(0, len(det_pos), size=n_pos) if n_pos else []
    ai = rng.integers(0, len(det_buf), size=batch - n_pos)
    items = [det_pos[i] for i in pi] + [det_buf[i] for i in ai]
    xs = np.stack([it[0] for it in items])
    ys = np.stack([it[1] for it in items])
    adjs = None
    if len(items[0]) > 2 and items[0][2] is not None:
        adjs = np.stack([it[2] for it in items])
    return xs, ys, adjs


def _train_detection(det_head, det_opt, det_buf, det_pos, cfg, rng):
    if det_head is None or len(det_buf) < cfg.aux_batch:
        return
    xs, ys, adjs = sample_detection_batch(det_buf, det_pos, cfg.aux_batch, rng)
    xt = torch.as_tensor(xs, dtype=torch.float32, device=cfg.device)
    yt = torch.as_tensor(ys, dtype=torch.long, device=cfg.device)
    at = None if adjs is None else torch.as_tensor(adjs, dtype=torch.float32, device=cfg.device)
    logits = det_head(xt, at)                  # [B, N, 2]
    # class-weight: compromise is rare -> upweight positives (raised to lift recall
    # off the floor; the "defender misses most of it" symptom)
    w = torch.tensor([1.0, 8.0], device=cfg.device)
    loss = nn.functional.cross_entropy(logits.reshape(-1, 2), yt.reshape(-1), weight=w)
    det_opt.zero_grad(); loss.backward(); det_opt.step()


@torch.no_grad()
def evaluate(env, atk, dfn, det_head, cfg: RunConfig, base_seed):
    """Greedy eval on the fixed map set. dfn=None: a passive (always-NOOP) defender."""
    def_noop = (len(DA) - 1) * env.n_targets
    wins = 0
    lengths = []
    tp = fp = fn = 0
    for e in range(cfg.eval_episodes):
        obs = env.reset(base_seed + e)
        done = False
        steps = 0
        while not done:
            adj = obs["adj"] if env.procedural else None
            a = atk.act(obs["attacker"]["node_x"], obs["attacker_mask"], 0, greedy=True, adj=adj)
            d = def_noop if dfn is None else \
                dfn.act(obs["defender"]["node_x"], obs["defender_mask"], 0, greedy=True, adj=adj)
            obs, rew, done, info = env.step({"attacker": a, "defender": d})
            steps += 1
            if det_head is not None:
                dg = obs["defender"]
                xt = torch.as_tensor(dg["node_x"][None], dtype=torch.float32, device=cfg.device)
                at = None if adj is None else torch.as_tensor(adj[None], dtype=torch.float32,
                                                              device=cfg.device)
                pred = det_head.predict(xt, at)[0].cpu().numpy()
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
            "precision": precision, "recall": recall, "positives": tp + fn}
