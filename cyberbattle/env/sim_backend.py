"""Abstract, fast simulator backend for the cyber-battle game.

A pure-python state machine that implements the README reward-table dynamics
without touching Mininet. Exploit/flood/detection outcomes are drawn from a
seeded RNG. The *same* observation/action/reward contract is implemented by
``mininet_backend`` (where the booleans come from real probes instead of draws),
so one agent trains on either.

Discovery is graph-structured: the attacker starts attached to its entry node and
can only act on *reachable* nodes; scanning and compromising hosts expand the
reachable frontier along physical links. That multi-hop structure is exactly
what a GNN encoder can exploit over a flat MLP.

Terminal conditions
  * attacker compromises the crown-jewel edge server      -> attacker wins
  * attacker exploits a honeypot or a defender-armed trap -> defender wins
  * step budget exhausted with the jewel uncompromised    -> defender wins (survival)

Detection has teeth: a port/block defense on a *detectable* compromised host (its
suspicion past SUSPICION_INTERDICT) evicts the foothold — rolling back pivot
progress and hardening the port — so a noisy attacker is pushed toward the survival
loss and stealth gains value. Eviction is not itself terminal; it feeds the clock.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..graph_state.topology_spec import Topology
from ..graph_state.procedural import ProceduralTopology, PaddedLayout
from ..graph_state.feature_schema import AttackerAction as AA, DefenderAction as DA
from .env_config import EnvConfig, LEGACY
from .rewards import Rewards

# ---- tunable outcome probabilities (abstract sim) ------------------------- #
P_EXPLOIT_BASE = 0.90        # vuln open, not rate-limited
P_EXPLOIT_RATELIMITED = 0.40
P_FLOOD_DETECT_MITIGATED = 0.85   # defender has rate-limit-port/block on the node
P_FLOOD_DETECT_PASSIVE = 0.12     # no standing mitigation
VULN_FRACTION = 0.5          # fraction of real (non-honeypot) hosts that are vulnerable
INIT_RADIUS = 2              # hops from entry the attacker can see at episode start
SCAN_RADIUS = 1             # recon reveals the scanned host's immediate neighbourhood
COMPROMISE_RADIUS = 3       # a foothold opens the next switch segment (lateral movement)
SUSPICION_SCAN = 0.05
SUSPICION_EXPLOIT = 0.35
SUSPICION_FLOOD = 0.5
SUSPICION_DECAY = 0.90
SUSPICION_INTERDICT = 0.50   # a port/block defense on a compromised host above this
                             # suspicion detects + rolls back the foothold (eviction).
                             # Tuned so ONE clean exploit per pivot (peak susp ~0.36)
                             # stays below it, but re-exploiting/flooding/noise trips it.

# ---- mrk_4 relational mechanics (only active when their EnvConfig flag is on) ---- #
NOISE_SPIKE = (0.25, 0.55)   # benign suspicion spike size; an exploit adds 0.35, so a
                             # host's own suspicion cannot tell attack from noise
LATERAL_STEP = 1.0           # east-west flow added to each infra node on an attack path
LATERAL_CAP = 3.0
LATERAL_DECAY = 0.7
HONEYPOT_TELL_PORTS = 4      # honeypots expose 4 ports (real hosts 1-3): a scan-only tell


@dataclass
class HostState:
    name: str
    node_id: int
    kind: str
    is_honeypot: bool = False
    vuln_port: int | None = None
    open_ports: set = field(default_factory=set)
    compromised: bool = False
    # defender mitigations (persistent until changed)
    trap_armed: bool = False
    port_closed: bool = False
    rate_limited_port: bool = False
    blocked: bool = False
    # defender inference
    suspicion: float = 0.0
    # transient per-step bookkeeping
    attacker_touched: bool = False
    flooding: bool = False
    flood_disrupted: bool = False   # already disrupted -> re-flooding yields nothing
    # attacker knowledge (what the attacker has learned about this host)
    k_discovered: bool = False
    k_scanned: bool = False
    k_vuln_known: bool = False
    k_owned: bool = False
    k_trap_known: bool = False
    # credentials (EnvConfig.credentials)
    locked: bool = False        # exploit needs a live foothold on a key holder in-subnet
    key_holder: bool = False    # owning this host yields its subnet's credential
    k_locked_known: bool = False
    k_key_known: bool = False


PORT_POOL = [21, 22, 23, 80, 139, 443, 445, 3306, 8080]


class SimBackend:
    name = "sim"

    def __init__(self, topo: Topology | None = None, max_steps: int = 200,
                 rewards: Rewards | None = None, cfg: EnvConfig | None = None):
        self.cfg = cfg or LEGACY
        self.max_steps = self.cfg.max_steps or max_steps
        self.R = rewards or Rewards()
        if self.cfg.reward_overrides:            # per-env reward changes (relational)
            self.R = copy.deepcopy(self.R).apply_overrides(self.cfg.reward_overrides)
        self.rng = np.random.default_rng(0)
        if self.cfg.procedural:
            self.n_max, self.t_max = self.cfg.max_sizes()
            # `layout` = the fixed padded shape the networks are built for; `topo`
            # = this episode's real graph (regenerated on every reset).
            self.layout = PaddedLayout(self.n_max, self.t_max)
            self.topo = ProceduralTopology(np.random.default_rng(0), self.cfg,
                                           self.n_max, self.t_max)
        else:
            self.topo = topo or Topology()
            self.layout = self.topo
        self._reset_state()

    # --------------------------------------------------------------------- #
    def _reset_state(self):
        self.step_i = 0
        self.done = False
        self.winner = None
        self.attacker_ip = self.topo.ip.get(self.topo.attacker_name, "10.0.9.1")
        self.rate_limited_ips: set[str] = set()
        self.hosts: dict[str, HostState] = {}
        self.infra_flow: dict[int, float] = {}   # node id -> east-west flow (lateral_traffic)
        self.key_bonus_paid = False              # key_bonus is paid once per episode
        self._crown_dist = None                  # node id -> hops to the crown (crown_shaping)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.cfg.procedural:
            self.topo = ProceduralTopology(self.rng, self.cfg, self.n_max, self.t_max)
        self._reset_state()
        t = self.topo
        cfg = self.cfg

        # build host states
        real_hosts = []
        for n in t.attackable:
            kind = t.kind[n]
            if kind == "pad":
                continue
            is_hp = kind == "honeypot"
            if is_hp and cfg.hide_honeypot_kind:
                nports = HONEYPOT_TELL_PORTS
            else:
                nports = int(self.rng.integers(1, 4))
            ports = set(self.rng.choice(PORT_POOL, size=nports, replace=False).tolist())
            hs = HostState(name=n, node_id=t.index[n], kind=kind,
                           is_honeypot=is_hp, open_ports=ports)
            self.hosts[n] = hs
            if not is_hp:
                real_hosts.append(hs)

        # Vulnerability model: edge servers run the vulnerable backbone software
        # (always exploitable, so a path to the crown always exists); IoT hosts
        # are vulnerable with probability VULN_FRACTION; honeypots never.
        for hs in real_hosts:
            vuln = (hs.kind == "edge_server") or \
                   (hs.kind == "iot" and self.rng.random() < VULN_FRACTION)
            if vuln:
                hs.vuln_port = int(self.rng.choice(list(hs.open_ports)))

        # crown jewel: legacy = the edge server farthest (hops) from entry;
        # procedural = a random edge server on a far core (chosen by the generator)
        self.crown = t.crown if cfg.procedural else self._pick_crown(real_hosts)

        # credentials: the crown is locked. EVERY subnet (core switch) has one key
        # holder — its credential opens locks in its own subnet only — so "grab a
        # key" is not enough: the useful key is the one that shares the crown's
        # core, a fact that lives in the graph, not on either node.
        if cfg.credentials:
            self.hosts[self.crown].locked = True
            by_subnet = {}
            for h in real_hosts:
                if h.name != self.crown:
                    by_subnet.setdefault(t.subnet[h.name], []).append(h)
            for sub in sorted(by_subnet):
                cands = by_subnet[sub]
                key = cands[int(self.rng.integers(0, len(cands)))]
                key.key_holder = True
                if key.vuln_port is None:
                    key.vuln_port = int(self.rng.choice(sorted(key.open_ports)))

        if cfg.crown_shaping:
            self._crown_dist = self._bfs_dist(t.index[self.crown])

        # initial reachable frontier = everything within INIT_RADIUS of entry
        self.reachable: set[int] = set()
        self.reachable.add(t.index[t.attacker_name])
        self._reveal_within(t.index[t.entry], INIT_RADIUS)
        return self.observation()

    def _pick_crown(self, real_hosts):
        """Vulnerable edge_server with the largest hop distance from entry."""
        t = self.topo
        dist = self._bfs_dist(t.index[t.entry])
        cands = [h for h in real_hosts if h.kind == "edge_server"]
        if not cands:
            cands = real_hosts
        cands.sort(key=lambda h: dist.get(h.node_id, 0), reverse=True)
        return cands[0].name

    def _bfs_dist(self, src):
        t = self.topo
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in t.neighbors(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def _mark_discovered(self):
        """Any attackable node currently in reachable becomes known to attacker."""
        for n, hs in self.hosts.items():
            if hs.node_id in self.reachable:
                hs.k_discovered = True

    def _reveal_within(self, center_id, radius):
        """Add every node within `radius` hops of center to the reachable set."""
        dist = self._bfs_dist(center_id)
        for nid, d in dist.items():
            if d <= radius:
                self.reachable.add(nid)
        self._mark_discovered()

    def _recompute_reachable(self):
        """Rebuild the reachable frontier from scratch = entry + every currently
        held foothold. Called after an eviction so a lost pivot retracts the parts
        of the frontier it had opened. Knowledge (k_discovered) is monotonic and is
        never rolled back — only reachability (what can still be exploited) shrinks."""
        t = self.topo
        self.reachable = {t.index[t.attacker_name]}
        self._reveal_within(t.index[t.entry], INIT_RADIUS)
        for hs in self.hosts.values():
            if hs.compromised:
                self._reveal_within(hs.node_id, COMPROMISE_RADIUS)

    # --------------------------------------------------------------------- #
    # Action validity masks
    # --------------------------------------------------------------------- #
    def attacker_valid(self):
        """bool array [n_action_types, n_targets]."""
        t = self.topo
        n_types = len(AA)
        mask = np.zeros((n_types, t.n_targets), dtype=bool)
        useful = self.cfg.useful_actions_only
        for n, hs in self.hosts.items():
            ti = t.attackable_index[n]
            if hs.k_discovered and not hs.k_owned:
                # useful_actions_only: no rescans (a scan reveals nothing new)
                mask[AA.SCAN, ti] = not (useful and hs.k_scanned)
                # exploiting/flooding a host requires a *currently held* foothold
                # adjacent to it (it must be in the live reachable frontier). Losing
                # the pivot to eviction retracts reachability and closes the path,
                # so detection actually gates whether the attacker can reach the crown.
                if hs.k_scanned and hs.node_id in self.reachable:
                    # useful_actions_only: exploit only a known vulnerability (a locked
                    # crown still counts, so which key opens it stays the attacker's
                    # problem); never re-flood a host that is already disrupted
                    mask[AA.EXPLOIT, ti] = hs.k_vuln_known or not useful
                    mask[AA.FLOOD, ti] = not (useful and hs.flood_disrupted)
        # global (typeless) actions: valid at any target slot but we canonicalise
        # on target 0.
        mask[AA.CANCEL_EXPLOIT, 0] = True
        mask[AA.CHANGE_IP, 0] = True
        mask[AA.NOOP, 0] = True
        return mask

    def defender_valid(self):
        t = self.topo
        n_types = len(DA)
        mask = np.zeros((n_types, t.n_targets), dtype=bool)
        for n, hs in self.hosts.items():
            ti = t.attackable_index[n]
            mask[DA.RATE_LIMIT_IP, ti] = True
            mask[DA.RATE_LIMIT_PORT, ti] = True
            mask[DA.BLOCK_REQUEST, ti] = True
            if not hs.port_closed:
                mask[DA.CLOSE_PORT, ti] = True
            if not hs.trap_armed and not hs.is_honeypot:
                mask[DA.TRAP_SET, ti] = True
        if self.cfg.trap_budget is not None and \
                sum(h.trap_armed for h in self.hosts.values()) >= self.cfg.trap_budget:
            mask[DA.TRAP_SET, :] = False          # budget spent: no more traps
        if self.cfg.protect_crown:
            # the crown is business-critical: it cannot be cut off or trapped, so the
            # defender has to stop the attacker on the path, not at the door
            ci = t.attackable_index[self.crown]
            for a in (DA.RATE_LIMIT_PORT, DA.CLOSE_PORT, DA.TRAP_SET, DA.BLOCK_REQUEST):
                mask[a, ci] = False
        mask[DA.NOOP, 0] = True
        return mask

    # --------------------------------------------------------------------- #
    # Step
    # --------------------------------------------------------------------- #
    def step(self, atk_type, atk_target, def_type, def_target):
        """Apply defender effects, then attacker, then resolve outcomes.
        Returns (r_atk, r_def, done, info)."""
        assert not self.done, "step() after done; call reset()"
        self.step_i += 1
        ra = self.R.attacker
        rd = self.R.defender
        r_atk = 0.0
        r_def = 0.0
        info = {"events": []}

        # clear per-step transients
        for hs in self.hosts.values():
            hs.attacker_touched = False
            hs.flooding = False

        phi0 = self._phi() if self.cfg.crown_shaping else 0.0
        if self.cfg.attacker_first:
            # attacker resolves first: a foothold taken last step can be used now,
            # before this step's eviction lands (both chose from the same observation)
            ra_d, rd_d, terminal = self._apply_attacker(atk_type, atk_target, info)
            r_atk += ra_d
            r_def += rd_d
            if not terminal:
                dd, da = self._apply_defender(def_type, def_target, info)
                r_def += dd
                r_atk += da
        else:
            # ---- defender acts first (so it can catch a same-step flood) ------
            dd, da = self._apply_defender(def_type, def_target, info)
            r_def += dd
            r_atk += da                      # eviction penalty, if any, hits the attacker

            # ---- attacker acts ------------------------------------------------
            ra_d, rd_d, terminal = self._apply_attacker(atk_type, atk_target, info)
            r_atk += ra_d
            r_def += rd_d

        # ---- potential-based shaping toward the crown (crown_shaping) -------
        # k * (phi' - phi): moving a foothold closer pays, losing one costs, and the
        # episode total telescopes to k * (phi_T - phi_0) - no loop to farm
        if self.cfg.crown_shaping:
            shaped = self.cfg.crown_shaping * (self._phi() - phi0)
            r_atk += shaped
            info["shaping"] = shaped

        # ---- flood detection resolution -----------------------------------
        if not terminal:
            da, dd = self._resolve_floods(info)
            r_atk += da
            r_def += dd

        # ---- benign background spikes (background_noise) -------------------
        if self.cfg.background_noise > 0:
            p = self.cfg.background_noise
            for hs in self.hosts.values():
                if self.rng.random() < p:
                    hs.suspicion = min(1.0, hs.suspicion + float(self.rng.uniform(*NOISE_SPIKE)))

        # ---- suspicion decay ----------------------------------------------
        for hs in self.hosts.values():
            hs.suspicion *= SUSPICION_DECAY
        if self.infra_flow:
            self.infra_flow = {k: v * LATERAL_DECAY for k, v in self.infra_flow.items()
                               if v * LATERAL_DECAY > 0.05}

        # ---- terminal checks ----------------------------------------------
        if terminal:
            self.done = True
        elif self.step_i >= self.max_steps:
            self.done = True
            self.winner = "defender"
            r_def += rd["successful_defense"]
            info["events"].append("defender_survives")

        # ---- attacker time pressure + losing cost (0 in the legacy table) --------
        # step: every step costs, so a loop of useless actions is not free;
        # defeat: any defender win (trap or timeout) costs, so losing is not neutral
        r_atk += ra.get("step", 0.0)
        if self.done and self.winner == "defender":
            r_atk += ra.get("defeat", 0.0)

        info["winner"] = self.winner
        return r_atk, r_def, self.done, info

    # ---- defender effects ------------------------------------------------- #
    def _apply_defender(self, dtype, dtarget, info):
        """Apply a defender action. Returns (r_def, r_atk_delta) — the attacker
        delta is non-zero only when the action evicts a live foothold."""
        rd = self.R.defender
        ra = self.R.attacker
        if dtype == DA.NOOP:
            return rd["noop"], 0.0
        name = self._target_name(dtarget)
        hs = self.hosts.get(name)
        if hs is None:
            return rd["noop"], 0.0
        self._on_defender(dtype, hs)          # real backends execute tc/iptables/trap

        r_atk_delta = 0.0
        if dtype == DA.RATE_LIMIT_IP:
            # rate-limit the IP currently used by the attacker if this node is hot
            self.rate_limited_ips.add(self.attacker_ip)
            info["events"].append(f"rate_limit_ip:{name}")
            r_def = rd["rate_limit_ip"]
        elif dtype == DA.RATE_LIMIT_PORT:
            hs.rate_limited_port = True
            info["events"].append(f"rate_limit_port:{name}")
            r_def = rd["rate_limit_port"]
        elif dtype == DA.CLOSE_PORT:
            hs.port_closed = True
            info["events"].append(f"close_port:{name}")
            r_def = rd["close_port"]
        elif dtype == DA.TRAP_SET:
            hs.trap_armed = True
            info["events"].append(f"trap_set:{name}")
            r_def = rd["trap_set"]
        elif dtype == DA.BLOCK_REQUEST:
            hs.blocked = True
            r_def = rd["block_request"]
            # false positive if the node had no recent attacker activity
            # (ground_truth_evict: if it is not actually compromised)
            benign = (not hs.compromised) if self.cfg.ground_truth_evict \
                else hs.suspicion < 0.1
            if benign:
                r_def += rd["block_false_positive"]
                info["events"].append(f"block_false_positive:{name}")
            else:
                info["events"].append(f"block_request:{name}")
        else:
            return rd["noop"], 0.0

        # ---- eviction -----------------------------------------------------
        # A port/block interdiction on a host the defender can *detect* (suspicion
        # above threshold = real attacker activity there) and that is actually
        # compromised rolls the foothold back: the attacker must re-exploit, now
        # against a hardened port. Discovery/knowledge stays monotonic — only the
        # foothold (and its pivot progress) is lost. This is what makes a noisy,
        # aggressive attacker self-defeating and gives stealth its value.
        detectable = self.cfg.ground_truth_evict or hs.suspicion >= SUSPICION_INTERDICT
        if dtype in (DA.CLOSE_PORT, DA.RATE_LIMIT_PORT, DA.BLOCK_REQUEST) \
                and hs.compromised and detectable:
            hs.compromised = False
            hs.k_owned = False
            self._recompute_reachable()       # the lost pivot retracts the frontier
            r_def += rd["evict"]
            r_atk_delta += ra["foothold_lost"]
            info["events"].append(f"evict:{name}")
        return r_def, r_atk_delta

    # ---- attacker effects ------------------------------------------------- #
    def _apply_attacker(self, atype, atarget, info):
        ra = self.R.attacker
        rd = self.R.defender
        throttled = self.attacker_ip in self.rate_limited_ips

        if atype == AA.NOOP:
            return ra["noop"], 0.0, False
        if atype == AA.CANCEL_EXPLOIT:
            return ra["cancel_exploit"], 0.0, False
        if atype == AA.CHANGE_IP:
            self.attacker_ip = f"10.0.9.{int(self.rng.integers(2, 254))}"
            self.rate_limited_ips.discard(self.attacker_ip)
            self._on_change_ip(self.attacker_ip)   # real backend reassigns the IP
            info["events"].append("change_ip")
            return ra["change_ip"], 0.0, False

        name = self._target_name(atarget)
        hs = self.hosts.get(name)
        if hs is None or not hs.k_discovered:
            return ra["noop"], 0.0, False
        hs.attacker_touched = True
        if self.cfg.lateral_traffic:
            self._lateral(hs)

        if atype == AA.SCAN:
            was_scanned = hs.k_scanned
            hs.k_scanned = True
            hs.suspicion = min(1.0, hs.suspicion + SUSPICION_SCAN)
            open_ports, vuln_known = self._scan_result(hs)
            hs.open_ports = set(open_ports)
            r = ra["port_scan"]
            if vuln_known and not hs.k_vuln_known and not was_scanned:
                r += ra.get("discover_bonus", 0.0)   # first-time vuln discovery
            if vuln_known:
                hs.k_vuln_known = True
            hs.k_locked_known = hs.locked
            hs.k_key_known = hs.key_holder
            self._reveal_within(hs.node_id, SCAN_RADIUS)
            info["events"].append(f"scan:{name}")
            return r, 0.0, False

        if atype == AA.FLOOD:
            hs.flooding = True
            hs.suspicion = min(1.0, hs.suspicion + SUSPICION_FLOOD)
            self._on_flood(hs)                 # real backends launch hping3
            return ra["flood_attempt"], 0.0, False   # outcome in _resolve_floods

        if atype == AA.EXPLOIT:
            hs.suspicion = min(1.0, hs.suspicion + SUSPICION_EXPLOIT)
            r = ra["exploit_attempt"]
            # trap / honeypot?
            if hs.is_honeypot or hs.trap_armed:
                hs.k_trap_known = True
                r += ra["trap_hit"]
                self.winner = "defender"
                info["events"].append(f"trap_hit:{name}")
                return r, rd["trap_triggered"], True
            # real exploit attempt
            exploitable = (hs.vuln_port is not None and not hs.port_closed)
            if exploitable and hs.locked and not self._has_key(hs):
                info["events"].append(f"exploit_locked:{name}")
                return r, 0.0, False
            if exploitable:
                if self._exploit_success(hs, throttled):
                    hs.compromised = True
                    hs.k_owned = True
                    self._reveal_within(hs.node_id, COMPROMISE_RADIUS)
                    info["events"].append(f"compromise:{name}")
                    if name == self.crown:
                        r += ra["successful_exploit"]
                        self.winner = "attacker"
                        info["events"].append("attacker_wins")
                        return r, 0.0, True
                    r += ra.get("compromise_progress", 0.0)   # pivot progress
                    if (hs.key_holder and not self.key_bonus_paid
                            and self.topo.subnet[name] == self.topo.subnet[self.crown]):
                        r += ra.get("key_bonus", 0.0)           # the key that opens the crown
                        self.key_bonus_paid = True
                        info["events"].append(f"crown_key:{name}")
                    return r, 0.0, False
            info["events"].append(f"exploit_fail:{name}")
            return r, 0.0, False

        return ra["noop"], 0.0, False

    # ---- flood outcome resolution ---------------------------------------- #
    def _resolve_floods(self, info):
        ra = self.R.attacker
        rd = self.R.defender
        r_atk = 0.0
        r_def = 0.0
        for hs in self.hosts.values():
            if hs.flooding:
                if self._flood_detected(hs):
                    r_atk += ra["flood_detected"]
                    r_def += rd["flood_detected"]
                    info["events"].append(f"flood_detected:{hs.name}")
                elif not hs.flood_disrupted:
                    # first successful disruption of this host only (not farmable:
                    # re-flooding an already-disrupted host yields no extra reward,
                    # just the per-attempt cost already charged)
                    hs.flood_disrupted = True
                    r_atk += ra["flood_success"]
                    r_def += rd["missed_flood"]
                    info["events"].append(f"flood_success:{hs.name}")
            else:
                # false flood alarm: defender mitigated/blocked a benign, quiet node
                if (hs.rate_limited_port or hs.blocked) and hs.suspicion < 0.1 \
                        and not hs.attacker_touched:
                    # charged once at the moment of the quiet mitigation is hard to
                    # scope; we approximate by a small standing penalty handled in
                    # _apply_defender's false-positive branch, so skip here.
                    pass
        return r_atk, r_def

    # --------------------------------------------------------------------- #
    # Outcome hooks — overridden by MininetBackend to use real tools/probes.
    # Defaults implement the abstract sim's probabilistic model.
    # --------------------------------------------------------------------- #
    def _on_defender(self, dtype, hs):
        """Side effects of a defender action (real backend runs tc/iptables)."""
        return None

    def _on_flood(self, hs):
        """Side effect of an attacker flood (real backend launches hping3)."""
        return None

    def _on_change_ip(self, new_ip):
        """Side effect of attacker change-IP (real backend reassigns the addr)."""
        return None

    def _scan_result(self, hs):
        """Return (open_ports, vuln_known) revealed by a scan."""
        return hs.open_ports, (hs.vuln_port is not None and not hs.port_closed)

    def _exploit_success(self, hs, throttled):
        p = P_EXPLOIT_RATELIMITED if throttled else P_EXPLOIT_BASE
        return self.rng.random() < p

    def _flood_detected(self, hs):
        mitigated = hs.rate_limited_port or hs.blocked
        p_det = P_FLOOD_DETECT_MITIGATED if mitigated else P_FLOOD_DETECT_PASSIVE
        return self.rng.random() < p_det

    # ---- relational mechanics -------------------------------------------- #
    def _phi(self):
        """Shaping potential: -(hops from the crown to the nearest live foothold or
        the entry point). 0 once the crown itself is compromised."""
        d = self._crown_dist
        far = max(d.values()) + 1
        best = d.get(self.topo.index[self.topo.entry], far)
        for hs in self.hosts.values():
            if hs.compromised:
                best = min(best, d.get(hs.node_id, far))
        return -float(best)

    def _has_key(self, hs):
        """A locked host opens if the attacker holds a live foothold on a key
        holder in the same subnet (the same core switch)."""
        sub = self.topo.subnet[hs.name]
        return any(h.compromised and h.key_holder and self.topo.subnet[h.name] == sub
                   for h in self.hosts.values())

    def _lateral(self, target):
        """Attack traffic flows from the nearest live foothold (or the attacker's
        own node) to the target; every switch/AP in between sees east-west flow.
        Endpoints are not marked: the evidence sits on the neighbours."""
        t = self.topo
        src = target.node_id
        parent = {src: None}
        q = deque([src])
        footholds = {h.node_id for h in self.hosts.values() if h.compromised and h is not target}
        atk = t.index[t.attacker_name]
        found = None
        while q:
            u = q.popleft()
            if u != src and (u in footholds or u == atk):
                found = u
                break
            for v in t.neighbors(u):
                if v not in parent:
                    parent[v] = u
                    q.append(v)
        if found is None:
            return
        u = parent[found]
        while u is not None and u != src:
            if t.kind[t.nodes[u]] in ("core", "ap"):
                self.infra_flow[u] = min(LATERAL_CAP, self.infra_flow.get(u, 0.0) + LATERAL_STEP)
            u = parent[u]

    # --------------------------------------------------------------------- #
    def _target_name(self, target_index):
        target_index = int(target_index) % self.topo.n_targets
        return self.topo.attackable[target_index]

    # --------------------------------------------------------------------- #
    # Observations are built by graph_state builders; the backend just exposes
    # its hosts/reachable state. observation() returns a light dict used by the
    # env to construct both graph views.
    # --------------------------------------------------------------------- #
    def observation(self):
        return {"step": self.step_i, "hosts": self.hosts, "reachable": self.reachable,
                "attacker_ip": self.attacker_ip, "rate_limited_ips": self.rate_limited_ips,
                "crown": self.crown, "infra_flow": self.infra_flow}
