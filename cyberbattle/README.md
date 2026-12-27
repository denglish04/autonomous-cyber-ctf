# cyberbattle (mrk_4): does graph reasoning help when the task needs it?

An **attacker** and a **defender** learn simultaneously (independent DQN self-play)
on an SDN/IoT network, each with a **swappable encoder** (~400k params) feeding a
DQN. mrk_3 asked GNN vs MLP on one fixed 25-node network, where a node's own
features were enough (a node-only scripted attacker won 100%), so the graph had
nothing to add. mrk_4 makes the question fair:

- **Random networks** (`procedural`): a new core-switch tree every episode, node
  slots reshuffled, so nothing can be memorised.
- **Relational mechanics** (`relational` preset; each is a flag, see
  `env/env_config.py`): crown intel + map for the attacker, a locked crown whose key
  sits on another host in its subnet, benign suspicion noise, east-west traffic on
  the switches along an attack path, ground-truth eviction scoring, a protected
  crown, and honeypots that no longer leak their kind.
- **Winnability** (also `relational`): at most 2 traps armed at once, the attacker's
  action resolves first within a step, potential-based shaping toward the crown, and
  attacker rewards that make exploring cheaper than doing nothing (see docs/STATUS.md for
  why the first runs never saw an attacker win).
- **Encoder ladder**: `mlp` (node only), `mlp_id` (+ slot position), `mlp_flat`
  (whole graph, no edges), `gnn` (2-layer GraphSAGE), `gnn_deep` (6-layer residual
  GNN). If the GNNs beat `mlp_id`/`mlp_flat`, the edge comes from relations, not position.
- **2x2**: attacker encoder x defender encoder, `gnn_deep` vs `mlp`.

The legacy mrk_3 env is still there (`--env legacy`), byte-identical to mrk_3.

One `CyberBattleEnv` runs on either of two backends behind an identical
action/observation/reward contract:

| backend          | speed | exploit outcome | use |
|------------------|-------|-----------------|-----|
| `SimBackend`     | fast  | probabilistic   | bulk training (2x2 + ladder) |
| `MininetBackend` | real  | real nmap/hping3/vsftpd-backdoor/msf + probes | validation + demo |

> **mrk_4 results are simulation results; no mrk_4 experiment runs on Mininet.**
> Training (`training/self_play.py`) always builds the env on `SimBackend`, and
> every eval (metrics, crossplay, generalize) reuses it. `MininetBackend` comes from
> mrk_3 and supports only the **legacy** env: its constructor takes no env config,
> so it falls back to the fixed 25-node poster network. It has none of the
> relational mechanics (random topologies, credentials/keys, crown intel, lateral
> traffic). The Mininet testbed (mrk_3, `scripts/sanity_check_actions.py`)
> validated the action primitives the simulator models. Running the trained
> relational agents on real Mininet would need a relational topology builder and
> real versions of the key/credential mechanics.

### Hyperparameters (in `configs/`/`training/config.py`)
DQN · replay 100k · γ 0.99 · lr 1e-3 · ε linear 1.0→0.1 over **40k** steps ·
**50k** env steps · encoders ~400k params. ε decay is always 80% of the run
(`--eps-decay-frac 0.8`). One DQN update every 2 env steps (`--train-freq 2`; the
target net still syncs every 1k env steps), one detector update every 4 (`--det-every 4`).
Relational episodes last at most 60 steps. Conditions are encoder names or
attacker×defender matchups `<atk>-<def>`; by default the 2x2
`mlp-mlp, gnn_deep-gnn_deep, mlp-gnn_deep, gnn_deep-mlp` (the defender's detector uses
the defender's encoder). 5 seeds (0–4).

## Layout
```
graph_state/   topology_spec (poster topology), procedural (random networks), feature_schema, graph_build (2 views)
gnn/           encoder (ladder: mlp, mlp_id, mlp_flat, gnn, gnn_deep), q_heads (DQN), aux_heads (defender detection)
env/           cyberbattle_env, sim_backend (+ outcome hooks), mininet_backend, action_masking, rewards
training/      dqn (buffer/target/ε), self_play (2 independent agents + detection head), train_loop, config
eval/          metrics (CIs, factorial effects, figures), crossplay, generalize, play (shared), heuristics (scripted policies)
scripts/       relational_gap + mechanic_sweep (env design checks), run_training, run_eval, sanity_check_actions (root), preflight, progress
tests/         feature_extraction, attacker_view_isolation, encoder_parity, eviction, dqn_smoke, network_reset
../mininet_env/  real primitives: topology, attacker_actions, defender_actions, outcome_probes,
                 network_reset, msf, exploit/{listener,vuln_service}
```

## Install
From the repo root (uv-managed, Python 3.14):
```bash
uv sync                      # installs torch + pyyaml (added to pyproject)
# real-Mininet track also:
uv sync --extra realtrack    # scapy + pymetasploit3   (plus system: nmap hping3 nc tc iptables)
uv run python -m cyberbattle.scripts.preflight   # shows what's available on this interpreter
```
`torch` has cp314 CPU wheels (2.9/2.10). The GNN is hand-rolled (no
`torch_geometric`); PettingZoo/gymnasium are optional (`--extra rl-extra`).

## Run (from the repo root)
All mrk_4 conditions train with `--train-freq 2 --det-every 4` (the defaults) on the GPU.
```bash
# env design check, nothing trained: graph-aware vs node-only scripted policies
uv run python -m cyberbattle.scripts.relational_gap --env relational
uv run python -m cyberbattle.scripts.mechanic_sweep --episodes 1000 --jobs 6   # each mechanic alone + leave-one-out
uv run python -m cyberbattle.scripts.winnability    # can the attacker win; do rewards favour attacking?

# static-opponent aside (before the 2x2): each side learns vs a fixed opponent
uv run python -m cyberbattle.training.train_loop --env relational --conditions mlp,gnn_deep \
    --seeds 0,1,2 --opponent static_defender --device cuda   # attacker learns; defender NOOPs
uv run python -m cyberbattle.training.train_loop --env relational --conditions mlp,gnn_deep \
    --seeds 0,1,2 --opponent static_attacker --device cuda   # defender learns; scripted attacker
uv run python -m cyberbattle.scripts.static_report        # every row >= 0.95 -> run the 2x2

# pipeline check: the 7 unique conditions (2x2 + ladder), 1 seed, 2k steps
uv run python -m cyberbattle.training.train_loop --smoke --env relational --conditions 2x2,ladder --jobs 3

# full runs: 7 conditions x 5 seeds x 50k steps -> logs/relational/{history,ckpt}_*
uv run python -m cyberbattle.training.train_loop --env relational --conditions 2x2,ladder \
    --seeds 0,1,2,3,4 --device cuda --jobs 3 --skip-existing

# analysis (all read logs/relational/):
uv run python -m cyberbattle.eval.metrics      # last-K CIs, 2x2 factorial effects, ladder, figures/
                                               # (defender_gap_2x2.png: atk win vs trained vs passive defender)
uv run python -m cyberbattle.eval.crossplay --episodes 10 --jobs 8   # frozen tournament
uv run python -m cyberbattle.eval.generalize --sizes 6-8,9-12 --jobs 8   # bigger held-out networks
```
`--conditions` takes encoder names, `<atk>-<def>` matchups, and the groups `2x2` and
`ladder`. Duplicates run once: the ladder's `mlp` is the 2x2's `mlp-mlp`.

## Real-Mininet track (root)
```bash
sudo uv run python -m cyberbattle.scripts.sanity_check_actions   # ground-truth gate
# then drive the SAME trained agents through MininetBackend (see its docstring).
```
Exploit ground truth = the vsftpd-2.3.4-style backdoor returning `uid=0(root)`
(or a Metasploit reverse-shell callback on `exploit/listener.py`). `network_reset`
flushes iptables/tc/OVS between episodes — the silent-corruption guard neither
mrk_1 nor mrk_2 had.

## Tests
```bash
for t in feature_extraction attacker_view_isolation encoder_parity eviction q_head \
         detector_stability matchup dqn_smoke network_reset; do
  uv run python -m cyberbattle.tests.test_$t
done
```
Tests cover both the legacy and the relational env. `network_reset` skips without root + Mininet.

## How the research question is measured
- **Win rate / sample efficiency**: `attacker_winrate_eval` over steps, GNN vs MLP
  (mean±std across seeds) — the learning curves.
- **Detection precision/recall**: the defender's `CompromiseHead` (jointly trained
  on its encoder) predicts per-node compromise; P/R reported over training.
- Random play ≈ 0% attacker wins, a scripted oracle ≈ 100% vs a passive defender,
  so there is a wide, learnable gradient between the two for DQN to climb.

## Design notes from mrk_3 (still apply)
- **Detection has teeth (eviction).** A port/block defense (`CLOSE_PORT` /
  `RATE_LIMIT_PORT` / `BLOCK_REQUEST`) on a host that is compromised **and**
  *detectable* — its `suspicion ≥ SUSPICION_INTERDICT` (0.5) — **evicts** the
  foothold: it is un-compromised, its port hardens, and the reachable frontier is
  recomputed so the pivot's opened path **retracts** (exploit/flood are gated on the
  live reachable set; knowledge/`k_discovered` stays monotonic). Consequences:
  avoiding detection now matters for *winning*, not just for score; a noisy attacker
  that re-attacks/floods trips the threshold, loses footholds, and can be denied the
  crown, while one clean exploit per pivot (peak suspicion ~0.36) stays stealthy.
  This removes the earlier failure mode where "attack more often" was pure upside and
  a caught attacker still won. `attacker.foothold_lost` (−12) and `defender.evict`
  (+40) price it.
- **Detection drives defense (the GNN-vs-MLP story).** The defender's detection head
  has its **own encoder** of the same kind as the condition (GNN or MLP), trained only
  by the detection loss. Its **detached** per-node compromise probability is fed into the
  defender policy's Q-head (`gnn/q_heads.py`, `use_detection`), so a *better detector
  targets eviction better*. Win-rate and detection precision/recall then measure the
  same relational capability. The detector used to share the policy encoder, and DQN
  updates collapsed it to P/R 0/0 in half the runs. Now the DQN can't touch it, its
  replay always keeps half positive frames, and a guard restores the best snapshot after
  two zero-recall evals that had positives (`det_restored_at` in the history). Defender
  ≈ 800k params (policy + detector encoder), matched across GNN and MLP; the attacker is ~400k.
- **Compromise is hidden from the defender's observation.** It is the latent
  state the defender *infers* (the `CompromiseHead` label), never an input
  feature — so detection precision/recall is a real relational-inference task
  (where the GNN can beat the MLP), not a trivial copy. The defender reasons from
  `suspicion` + flow features + topology, plus its own detached detection prediction.
- **Goal-directed reward shaping** (`compromise_progress` per pivot,
  `discover_bonus` on first vuln scan, in `reward_tables.yaml`) gives a dense
  signal toward the sparse +100 win. Without it, DQN never experiences the win
  under exploration and collapses to all-NOOP. Set both to 0 for the raw README
  table.
- **Flooding is one-shot, not farmable:** a host yields `flood_success` only on
  its first disruption. (Early versions let the attacker farm +20/step by
  flooding forever and never learning to exploit — fixed.)

## Verified behavior in mrk_3 (legacy env)
- Oracle 100% / random 4% vs a passive defender → a real learning gradient (with
  exploit/flood now gated on the live reachable frontier).
- **Eviction mechanism** (scripted-policy probe, `tests/test_eviction.py`): against a
  defender that evicts, a stealthy single-pivot attacker keeps return ~117 and wins,
  while a noisy (flood/re-attack) attacker drops to ~96 return and loses some wins —
  so stealth strictly dominates noise and being caught can deny the crown.
- Encoders at 400,400 / 401,520 params (the detection→policy coupling adds <0.1%);
  torch 2.15 on Python 3.14; GPU ~3× CPU. Earlier runs took ~55–64 min per 200k steps on the
  RTX 5060. A 50k run is expected at ~15–20 min (the detector's own encoder adds ~30%), so
  **4 matchups × 3 seeds × 50k** with `--jobs 3` is roughly **1–1.5 h**.
- All fast tests pass: `feature_extraction`, `attacker_view_isolation`,
  `encoder_parity`, `eviction`, `dqn_smoke`.
