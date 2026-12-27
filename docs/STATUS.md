# mrk_4 status (2026-12-10: code complete, full runs training)

Copy of mrk_3 (from branch `mrk3-2x2-50k`) plus a relational env where graph
reasoning is required. Plan: see the "Plan: an environment where relational
reasoning pays off" notes from the Claude session.

## Done
- `env/env_config.py`: presets `legacy` (mrk_3 env), `procedural`, `relational`;
  every mechanic is a flag (`--env-set key=value`).
- `graph_state/procedural.py`: random core-tree topology per episode, padded +
  shuffled slot layout.
- `env/sim_backend.py`: crown intel, credentials (one key per subnet), background
  noise, lateral east-west flow on switches/APs, ground-truth eviction, protected
  crown, hidden honeypot kind. Legacy env verified byte-identical to mrk_3
  (rollout fingerprint matches).
- `gnn/encoder.py`: ladder `mlp`, `mlp_id`, `mlp_flat`, `gnn`, `gnn_deep`
  (all ~400-416k params); encoders/Q-head/detector take a per-sample adjacency.
- `training/`: replay stores bit-packed adjacency; fixed eval map set restored;
  checkpoints saved; `train_loop --env/--env-set/--skip-existing/--conditions ladder`.
- `eval/heuristics.py` + `scripts/relational_gap.py` (env design check):
  legacy: node-only attacker wins 100% (graph adds nothing);
  relational: node-only 0.19 vs graph-aware 1.00 (gap +0.81, CI [0.76, 0.85]).
  Detection signal (noise 0.08): P(comp | suspicious) 0.34 -> 0.58 with uplink flow.

- SPEED (2026-12-10): `--device` now defaults to `auto` (CUDA). The defender's
  detector runs once per DQN update instead of inside each of the 3 Q forwards. Q
  assembly is one gather, not a per-type loop. Outputs are bit-identical to before.
  New flags `--train-freq k` (target sync stays every 1k env steps) and
  `--det-every k`. gnn_deep relational on an RTX 5060: 35 ms/step with updates every step
  (~30 min per 50k run), 19 ms with `--train-freq 2 --det-every 4`, 14 ms with
  `--train-freq 4 --det-every 4`. CPU: >2 s/step, don't use it.

- Decision (2026-12-10): every mrk_4 condition trains with `--train-freq 2
  --det-every 4` (now the train_loop defaults). Only comparability BETWEEN mrk_4
  conditions matters, not with mrk_3.

- Tests (2026-12-10): all pass (network_reset skips without root). Updated for the
  relational env + ladder; new `test_q_head` pins the Q-head speed refactor.
- `--conditions` accepts groups: `2x2,ladder` = the 7 unique conditions.
- `eval/metrics.py`: last-K bootstrap CIs, 2x2 factorial effects (gnn_deep vs mlp),
  detection by defender encoder, ladder table, figures (curves_2x2, curves_ladder,
  ladder, winrate_2x2).
- `eval/crossplay.py`: frozen tournament of all final policies + random agents.
- `eval/generalize.py`: size-agnostic policies (mlp, gnn, gnn_deep) on bigger
  networks (n_core 6-8 -> 76 nodes, 9-12 -> 112 nodes; training 3-5 -> 49) vs random
  and scripted opponents + their co-trained partner.
- `scripts/mechanic_sweep.py` -> `logs/mechanic_sweep.json` (1000 episodes per policy):
  - Attacker gap (graph-aware minus node-only scripted attacker, vs passive defender):
    relational +0.82 [0.80, 0.84]; legacy, procedural alone and every single
    mechanic alone 0, except credentials alone +0.22. Leave-one-out: without
    credentials 0, without crown_intel +0.12, any other removed ~+0.81. So the
    attacker-side relational demand comes from credentials x crown_intel together.
  - Defender side is weaker. Neighbour flow raises P(compromised | suspicious) from
    0.20 to 0.35 (only with lateral_traffic; background_noise is what makes own
    suspicion ambiguous: 0.27 -> 0.20). But the scripted graph-aware defender beats the
    node-only one by only +35 return [+20, +50]. That gap disappears without
    ground_truth_evict (+1) and does NOT need lateral_traffic (+46 without it): it
    comes from false-positive scoring, not from using neighbour evidence. A trained
    GNN defender may still use the flow signal, but the env does not force it.
  - (The 0.34 -> 0.58 detection numbers above are from an earlier version of the
    check; the current code gives 0.20 -> 0.35.)
- First full-run attempt stopped (2026-12-10, user runs the sweep manually). The 4
  runs it finished used the old rules and are archived in `logs/relational_v1/`.

## Why the attacker never won (diagnosed 2026-12-10) and the fix
Every old-rules run had attacker eval win ~0 (`mlp` 0-0.13, `gnn_deep-mlp` 0.00).
The trained `gnn_deep-mlp` seed 0: defender 100% NOOP (harmless: the scripted
attacker beats it 100%), attacker NOOP 64% / scan 19% / flood 16% / exploit 0.4%,
0% wins even vs a passive defender. Causes:
1. Exploring looked far worse than doing nothing. Random attacker play averaged
   -71 per episode vs passive (-156 vs a random defender), against 0 for NOOP, mostly
   from always-valid actions that do nothing in the sim (cancel_exploit -4,
   change_ip -8) and floods (-1, -30 when detected). The attacker learned NOOP.
2. Failure outweighed progress: a sprung trap -80 (and the episode ends) vs +10 per
   pivot, with the epsilon-random defender arming many cheap traps early on.
3. Nothing pointed at the crown.
4. Structural (matters once the defender learns): unlimited cheap invisible traps
   beat even the perfect scripted attacker (wins 0.10); and with ground_truth_evict +
   defender-first resolution, a defender blocking every compromised host makes the
   crown unwinnable (0.00): the crown's key foothold is always evicted first.

Fix (relational preset only; legacy and the old rules verified unchanged by rollout
fingerprint): `trap_budget=2`, `attacker_first=True`, `crown_shaping=5`
(potential-based, telescopes to k*(phi_T - phi_0)), and attacker reward overrides:
win +200, trap_hit -30, foothold_lost -5, compromise_progress +5, key_bonus +20 (new),
flood_success 0, flood_attempt -0.25, flood_detected -5, cancel_exploit -0.25,
change_ip -1. Defender rewards unchanged.

`scripts/winnability.py` (`logs/winnability.json`, 200 episodes), old -> new:
- scripted attacker win: vs passive 1.00 -> 1.00, random 0.33 -> 0.38,
  trap-spam 0.10 -> 0.49, block-every-compromised 0.00 -> 0.89.
- return vs passive: scripted 142 -> 261, flood -5 -> -8, noop 0, random -71 -> -10.

Training now logs `attacker_winrate_vs_passive` at each eval (separates "the defender
got good" from "the attacker stopped attacking"); `--opponent passive` trains the
attacker alone (output `logs/<env>_vs_passive/`).

## Second fix: attacker action loops (2026-12-10)
`gnn_deep` attacker vs a passive defender under the first fix: eval win 0.23 (5k) ->
0.47 (10k) -> 0.00 from 20k to 50k (`logs/relational_v2_vs_passive/`). Greedy rollouts:
95% of steps repeated the previous action (re-flood one host, exploit a host with no
vulnerability: 107 of 129 exploits failed, rescan the crown, NOOP). Loops cost ~0 and
losing cost the attacker nothing.
Fix (relational only): attacker `step` -0.5 and `defeat` -50, so stalling to timeout and
springing a trap both cost -80; `useful_actions_only` masks (no rescans, exploit only a
known vulnerability, no re-flooding a disrupted host). A locked crown stays exploitable,
so working out which key opens it is still the attacker's problem.
- random attacker vs passive: wins 0.01 -> 0.36 (exploration now sees wins);
  NOOP return 0 -> -80.
- relational gap (mechanic_sweep_v3): still +0.81 [0.77, 0.84].
- A defender that traps the key holder sharing the crown's core switch beats the
  scripted attacker 1.00, so a learning defender can reach 100% vs it.

## Static-opponent aside (before the 2x2)
`--opponent static_defender` (attacker learns; defender always NOOPs) and
`--opponent static_attacker` (defender learns; scripted graph-aware attacker) ->
`logs/relational_static_{defender,attacker}/`. `scripts/static_report.py` checks the
learning side reaches >= 0.95 for each encoder. Plan: `mlp,gnn_deep` x 3 seeds per mode.

First runs (`gnn_deep` seed 0, 50k; `logs/relational_static_{defender,attacker}_50k/`):
- attacker vs static defender: 0.77 final, unstable (0.00-0.67 along the way)
- defender vs scripted attacker: 0.60 final, flat from 15k. Greedy play: harassment
  (rate limits, blocks, evictions; 58% wins); it trapped the crown's key holder in
  1 of 60 episodes, though that wins 100%. A trap win paid 60 - 4 = 56 vs 100 for
  surviving, so the relational preset now pays `trap_triggered` 100 (every win equal).
- Rerunning both at 100k.

## Next
1. Static-opponent aside until `static_report.py` passes, then the 2x2.
2. Full sweep (user, manually): `--env relational --conditions 2x2,ladder --seeds
   0,1,2,3,4 --device cuda --jobs 3 --skip-existing`, then metrics/crossplay/generalize.
3. Possible env follow-up (needs a decision): give the defender a reason to use
   neighbour evidence, e.g. make the eviction payoff depend on blocking the host the
   flow points to, then re-run the sweep. It would need new training runs.
