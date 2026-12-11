"""Environment configuration: which mechanics are on.

mrk_4's question is *does message passing help when the task needs it?* Each
mechanic below makes the right action on a node depend on information stored at
OTHER nodes, and each is a separate switch so its effect can be measured alone
(dose-response). With everything off (`legacy`), the env is mrk_3's fixed poster
topology, bit-for-bit.

Presets
  legacy      mrk_3 env: fixed 25-node poster topology, deterministic crown.
  procedural  new random topology every episode (kills memorisation), nothing else.
  relational  procedural + every relational mechanic.

Mechanics (see sim_backend for the rules)
  crown_intel          attacker knows which host is the crown and sees the network
                       map, so picking the pivot toward it is a graph-distance problem.
  credentials          the crown is locked; the key sits on another host in the
                       crown's subnet. Whether a lock is open depends on a different
                       node's state.
  background_noise     benign hosts randomly spike in suspicion, so a node's own
                       suspicion is ambiguous on its own.
  lateral_traffic      attacker actions leave east-west flow on the switches/APs
                       between foothold and target: the evidence lives on neighbours.
  ground_truth_evict   eviction / false-positive scoring uses real compromise, not
                       the node's own suspicion threshold (else detection is local).
  protect_crown        the crown cannot be port-closed / blocked / trapped (it is
                       business-critical), so the defender must defend the path.
  hide_honeypot_kind   honeypots look like edge servers to the attacker (mrk_3 leaked
                       the kind one-hot); a scan still shows their tell (4 open ports).

Winnability (without these a learned defender can make the crown unreachable, and the
attacker's rewards steer it away from attacking; see STATUS.md "why the attacker never won")
  trap_budget          at most this many defender traps armed at once (None = unlimited).
                       Unlimited cheap invisible traps beat even a perfect attacker 94%.
  attacker_first       resolve the attacker's action before the defender's within a step.
                       Both choose from the previous observation, so this gives a fresh
                       foothold one step of use before an eviction can land (with
                       ground_truth_evict and defender-first, an alert defender always
                       removes the crown's key foothold first: the crown is unwinnable).
  crown_shaping        k in the potential-based shaping k * (phi' - phi), phi = -(hops from
                       the crown to the nearest live foothold or the entry). Telescopes to
                       k * (phi_T - phi_0), so it points the attacker at the crown without a
                       reward loop. A graph-distance signal: free to a GNN, hard for an MLP.
  reward_overrides     ((side, key, value), ...) merged over configs/reward_tables.yaml.
                       CLI: --env-set reward.attacker.flood_success=0
  useful_actions_only  attacker masks: no rescans, exploit only a known vulnerability,
                       no re-flooding a disrupted host. Removes the cheap loops a greedy
                       DQN attacker fell into (95% of steps repeated the last action).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class EnvConfig:
    name: str = "legacy"
    procedural: bool = False
    # ---- procedural topology ranges (inclusive) ----
    n_core: tuple = (3, 5)
    es_per_core: tuple = (1, 2)       # the crown's core always gets 2 (key holder room)
    aps_per_core: tuple = (1, 2)
    iot_per_ap: tuple = (1, 2)
    n_honeypots: tuple = (1, 2)
    min_crown_core_dist: int = 2      # core hops from the entry core to the crown core
    # padded layout size (None = derived from the ranges above)
    n_max: int | None = None
    t_max: int | None = None
    # ---- mechanics ----
    crown_intel: bool = False
    credentials: bool = False
    background_noise: float = 0.0     # per-host, per-step probability of a benign spike
    lateral_traffic: bool = False
    ground_truth_evict: bool = False
    protect_crown: bool = False
    hide_honeypot_kind: bool = False
    # ---- winnability ----
    trap_budget: int | None = None
    attacker_first: bool = False
    crown_shaping: float = 0.0
    reward_overrides: tuple = ()
    useful_actions_only: bool = False
    # episode step budget (None = the run's max_steps)
    max_steps: int | None = None

    # ---- layout ----
    def max_sizes(self):
        """(n_max, t_max) = nodes / attackable targets of the largest topology."""
        c = self.n_core[1]
        es = c * self.es_per_core[1] + 1          # +1: crown core forced to 2
        aps = c * self.aps_per_core[1]
        iot = aps * self.iot_per_ap[1]
        hp = self.n_honeypots[1]
        t = es + iot + hp
        n = t + c + aps + 1                        # + cores + aps + attacker
        return (self.n_max or n), (self.t_max or t)

    def to_dict(self):
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = [list(x) if isinstance(x, tuple) else x for x in v]
        return d

    @classmethod
    def from_dict(cls, d):
        if not d:
            return LEGACY
        names = {f.name for f in fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        if "reward_overrides" in kw:
            kw["reward_overrides"] = tuple(tuple(x) for x in kw["reward_overrides"])
        return cls(**kw)

    def reward_table(self):
        """{(side, key): value} of the reward overrides."""
        return {(sd, k): float(v) for sd, k, v in self.reward_overrides}

    def with_overrides(self, spec: str | None):
        """Apply 'key=value,key=value' overrides, e.g. 'credentials=0,background_noise=0.1'."""
        if not spec:
            return self
        types = {f.name: f.type for f in fields(self)}
        kw = {}
        rew = dict(self.reward_table())
        for item in spec.split(","):
            if not item.strip():
                continue
            k, _, v = item.partition("=")
            k, v = k.strip(), v.strip()
            if k.startswith("reward."):              # reward.<side>.<key>=value
                _, side, key = k.split(".", 2)
                if side not in ("attacker", "defender"):
                    raise ValueError(f"bad reward side in {k!r}: attacker|defender")
                rew[(side, key)] = float(v)
                kw["reward_overrides"] = tuple((sd, kk, vv) for (sd, kk), vv in sorted(rew.items()))
                continue
            if k not in types:
                raise ValueError(f"unknown env setting {k!r}; valid: {sorted(types)}")
            cur = getattr(self, k)
            if isinstance(cur, bool):
                kw[k] = v.lower() in ("1", "true", "yes", "on")
            elif isinstance(cur, tuple):
                lo, _, hi = v.partition("-")
                kw[k] = (int(lo), int(hi or lo))
            elif isinstance(cur, float):
                kw[k] = float(v)
            elif k in ("n_max", "t_max", "max_steps", "trap_budget"):
                kw[k] = None if v.lower() == "none" else int(v)
            elif isinstance(cur, int):
                kw[k] = int(v)
            else:
                kw[k] = v
        return replace(self, **kw)


LEGACY = EnvConfig()

PROCEDURAL = EnvConfig(name="procedural", procedural=True, max_steps=60)

RELATIONAL = EnvConfig(
    name="relational", procedural=True,
    crown_intel=True, credentials=True, background_noise=0.08,
    lateral_traffic=True, ground_truth_evict=True, protect_crown=True,
    hide_honeypot_kind=True, max_steps=60,
    trap_budget=2, attacker_first=True, crown_shaping=5.0, useful_actions_only=True,
    reward_overrides=(
        ("attacker", "flood_success", 0.0),        # was +8 once per host
        ("attacker", "flood_attempt", -0.25),      # was -1  } flooding is off the path to
        ("attacker", "flood_detected", -5.0),      # was -30 } the crown: cheap, not a trap
        ("attacker", "trap_hit", -30.0),           # was -80: exploits looked fatal
        ("attacker", "foothold_lost", -5.0),       # was -12
        ("attacker", "successful_exploit", 200.0), # was +100: the win must dominate shaping
        ("attacker", "compromise_progress", 5.0),  # was +10: crown_shaping gives direction
        ("attacker", "key_bonus", 20.0),           # new: first key in the crown's subnet
        # always-valid actions that do nothing in the sim: under epsilon-exploration
        # they made random play average -70..-156 per episode vs 0 for NOOP, so the
        # attacker learned that doing nothing beats exploring
        ("attacker", "cancel_exploit", -0.25),     # was -4
        ("attacker", "change_ip", -1.0),           # was -8 (still useful vs rate_limit_ip)
        # losing and stalling cost the same (-80 either way: trap -30 + defeat -50, or
        # 60 steps x -0.5 + defeat -50), so neither suicide nor stalling pays
        ("attacker", "step", -0.5),                # new: per-step time pressure
        ("attacker", "defeat", -50.0),             # new: any defender win (trap/timeout)
        # every defender win pays the same: a sprung trap used to pay 60 vs 100 for
        # surviving, so a learning defender preferred costly harassment (58% wins)
        # over trapping the crown's key holder (100% vs the scripted attacker)
        ("defender", "trap_triggered", 100.0),     # was 60
    ),
)

PRESETS = {"legacy": LEGACY, "procedural": PROCEDURAL, "relational": RELATIONAL}

# Mechanics toggled one at a time on top of `procedural` for the dose-response study.
MECHANICS = ("crown_intel", "credentials", "background_noise", "lateral_traffic",
             "ground_truth_evict", "protect_crown", "hide_honeypot_kind")


def get_env_config(preset: str = "legacy", overrides: str | None = None) -> EnvConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown env preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = PRESETS[preset].with_overrides(overrides)
    if overrides:
        cfg = replace(cfg, name=f"{cfg.name}+{overrides}")
    return cfg
