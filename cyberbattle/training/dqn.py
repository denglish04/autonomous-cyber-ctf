"""Hand-rolled DQN agent (poster hyperparameters).

One agent = one encoder (GNN or MLP) + Q-head + target network + replay buffer.
Transitions are stored as fixed-shape numpy arrays (the topology is fixed, so
every node-feature matrix is [N, F]); the buffer is a preallocated ring.

Config: replay 100k · γ 0.99 · lr 1e-3 · ε linear 1.0→0.1 over 40k steps (50k run; train_loop scales it to 0.8 x run length).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DQNConfig:
    buffer_size: int = 100_000
    gamma: float = 0.99
    lr: float = 1e-3
    eps_start: float = 1.0
    eps_end: float = 0.1
    eps_decay_steps: int = 40_000    # ε 1.0→0.1 over 80% of the 50k run (poster spec)
    batch_size: int = 128
    learn_starts: int = 1_000
    train_freq: int = 1                # env steps per gradient update (--train-freq)
    target_update_freq: int = 1_000    # in env steps, whatever train_freq is
    grad_clip: float = 10.0
    double_dqn: bool = True


class ReplayBuffer:
    """Ring buffer. With `store_adj` (procedural env: a new graph every episode)
    each transition also keeps its adjacency, bit-packed (N*N/8 bytes), and node
    features are stored as float16 (small ints / [0,3] floats: exact enough) so a
    49-node buffer costs about what mrk_3's 25-node one did. The adjacency is static
    within an episode, so x and nx share it."""

    def __init__(self, capacity, node_shape, action_dim, device="cpu", store_adj=False):
        N, F = node_shape
        self.capacity = capacity
        self.device = device
        self.N = N
        self.store_adj = store_adj
        xdt = np.float16 if store_adj else np.float32
        self.x = np.zeros((capacity, N, F), dtype=xdt)
        self.nx = np.zeros((capacity, N, F), dtype=xdt)
        self.adj = np.zeros((capacity, (N * N + 7) // 8), dtype=np.uint8) if store_adj else None
        self.mask = np.zeros((capacity, action_dim), dtype=bool)
        self.nmask = np.zeros((capacity, action_dim), dtype=bool)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.pos

    def add(self, x, mask, a, r, nx, nmask, done, adj=None):
        i = self.pos
        self.x[i] = x; self.mask[i] = mask; self.a[i] = a; self.r[i] = r
        self.nx[i] = nx; self.nmask[i] = nmask; self.done[i] = float(done)
        if self.store_adj:
            self.adj[i] = np.packbits(np.asarray(adj).reshape(-1) > 0)
        self.pos += 1
        if self.pos >= self.capacity:
            self.pos = 0
            self.full = True

    def sample(self, batch_size, rng):
        idx = rng.integers(0, len(self), size=batch_size)
        dev = self.device
        t = lambda arr, dt: torch.as_tensor(arr[idx], dtype=dt, device=dev)
        adj = None
        if self.store_adj:
            bits = np.unpackbits(self.adj[idx], axis=1, count=self.N * self.N)
            adj = torch.as_tensor(bits.reshape(-1, self.N, self.N), dtype=torch.float32,
                                  device=dev)
        return (t(self.x, torch.float32), t(self.mask, torch.bool), t(self.a, torch.long),
                t(self.r, torch.float32), t(self.nx, torch.float32),
                t(self.nmask, torch.bool), t(self.done, torch.float32), adj)


class DQNAgent:
    def __init__(self, qnet, target_qnet, action_dim, node_shape, cfg: DQNConfig,
                 seed=0, device="cpu", use_adj=False):
        self.cfg = cfg
        self.device = device
        self.q = qnet.to(device)
        self.target = target_qnet.to(device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.action_dim = action_dim
        self.use_adj = use_adj
        self.buffer = ReplayBuffer(cfg.buffer_size, node_shape, action_dim, device,
                                   store_adj=use_adj)
        self.rng = np.random.default_rng(seed)
        self.learn_steps = 0

    # -- policy -------------------------------------------------------------
    def epsilon(self, global_step):
        c = self.cfg
        frac = min(1.0, global_step / c.eps_decay_steps)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def act(self, x, mask, global_step, greedy=False, adj=None):
        eps = 0.0 if greedy else self.epsilon(global_step)
        if not greedy and self.rng.random() < eps:
            valid = np.flatnonzero(mask)
            return int(self.rng.choice(valid)) if valid.size else 0
        with torch.no_grad():
            xt = torch.as_tensor(x[None], dtype=torch.float32, device=self.device)
            at = None
            if self.use_adj and adj is not None:
                at = torch.as_tensor(adj[None], dtype=torch.float32, device=self.device)
            q = self.q(xt, at)[0].cpu().numpy()
        q = np.where(mask, q, -1e9)
        return int(np.argmax(q))

    # -- learning -----------------------------------------------------------
    def store(self, *tr):
        self.buffer.add(*tr)

    def learn(self):
        c = self.cfg
        if len(self.buffer) < max(c.batch_size, c.learn_starts):
            return None
        x, mask, a, r, nx, nmask, done, adj = self.buffer.sample(c.batch_size, self.rng)
        # defender: the (frozen-here) detector feeds every Q-net; run it ONCE over
        # [x; nx] instead of inside each of the three forwards below
        dp = dnp = None
        det_prob = getattr(self.q, "detection_prob", None)
        if det_prob is not None and self.q.use_detection:
            both = det_prob(torch.cat([x, nx]),
                            None if adj is None else torch.cat([adj, adj]))
            if both is not None:
                dp, dnp = both.split(x.shape[0])
        q = self.q(x, adj, det_prob=dp).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            nq_online = self.q(nx, adj, det_prob=dnp)
            nq_target = self.target(nx, adj, det_prob=dnp)
            neg = torch.finfo(nq_target.dtype).min
            nq_online = nq_online.masked_fill(~nmask, neg)
            nq_target = nq_target.masked_fill(~nmask, neg)
            if c.double_dqn:
                next_a = nq_online.argmax(dim=1, keepdim=True)
                next_q = nq_target.gather(1, next_a).squeeze(1)
            else:
                next_q = nq_target.max(dim=1).values
            target = r + c.gamma * (1.0 - done) * next_q
        loss = nn.functional.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
        self.opt.step()
        self.learn_steps += 1
        # target_update_freq is in ENV steps: with train_freq k, sync every
        # target_update_freq / k learn steps (train_freq 1 -> unchanged)
        if self.learn_steps % max(1, c.target_update_freq // c.train_freq) == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())
