# cyberbattle — GNN-context multi-agent DQN cyber range

Implements the mrk_3 design: an **attacker** and a **defender** agent play a
cyber-battle over the SDN/IoT topology, each with a **swappable encoder**
(GraphSAGE **GNN** vs flat **MLP**, both ~400k params) feeding a **DQN**. The two
agents learn **simultaneously** (independent DQN self-play). The headline study
is **GNN-vs-GNN** self-play versus **MLP-vs-MLP** self-play, over 5 seeds.

One `CyberBattleEnv` runs on either of two backends behind an identical
action/observation/reward contract:

| backend          | speed | exploit outcome | use |
|------------------|-------|-----------------|-----|
| `SimBackend`     | fast  | probabilistic   | bulk training + the 2×5 matrix |
| `MininetBackend` | real  | real nmap/hping3/vsftpd-backdoor/msf + probes | validation + demo |

### Hyperparameters (in `configs/`/`training/config.py`)
DQN · replay 100k · γ 0.99 · lr 1e-3 · ε linear 1.0→0.1 over **40k** steps ·
**50k** env steps · encoders ~400k params. ε decay is always 80% of the run
(`--eps-decay-frac 0.8`), so `--steps 200000` gives the earlier 160k schedule.
Conditions are attacker×defender encoder matchups `<atk>-<def>`: by default
`mlp-mlp, gnn-gnn, mlp-gnn, gnn-mlp` (the defender's detector uses the defender's encoder).

## Layout
```
graph_state/   topology_spec (from poster_top), feature_schema, graph_build (2 views)
gnn/           encoder (GraphSAGE | MLP), q_heads (DQN), aux_heads (defender detection)
env/           cyberbattle_env, sim_backend (+ outcome hooks), mininet_backend, action_masking, rewards
training/      dqn (buffer/target/ε), self_play (2 independent agents + detection head), train_loop, config
eval/          metrics (curves + summary, matplotlib)
scripts/       run_training, run_eval, sanity_check_actions (root), preflight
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
```bash
# fast end-to-end pipeline check (all 4 matchups, 1 seed, 2k steps):
uv run python -m cyberbattle.training.train_loop --smoke --device cuda --jobs 3

# 2×2 matchups × 3 seeds × 50k steps, 3 runs in parallel -> logs/history_*.json:
uv run python -m cyberbattle.training.train_loop --device cuda --jobs 3 --seeds 0,1,2

# aggregate into logs/figures/learning_curves.png + logs/summary.json + 2×2 win table:
uv run python -m cyberbattle.eval.metrics
```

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
for t in feature_extraction attacker_view_isolation encoder_parity eviction dqn_smoke network_reset; do
  uv run python -m cyberbattle.tests.test_$t
done
```
The torch-free tests (features, attacker-view isolation) run anywhere; the rest
skip cleanly without torch / root+Mininet.

## How the research question is measured
- **Win rate / sample efficiency**: `attacker_winrate_eval` over steps, GNN vs MLP
  (mean±std across seeds) — the learning curves.
- **Detection precision/recall**: the defender's `CompromiseHead` (jointly trained
  on its encoder) predicts per-node compromise; P/R reported over training.
- Random play ≈ 0% attacker wins, a scripted oracle ≈ 100% vs a passive defender,
  so there is a wide, learnable gradient between the two for DQN to climb.

## Design notes (important)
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

## Verified behavior (abstract sim, this machine)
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
