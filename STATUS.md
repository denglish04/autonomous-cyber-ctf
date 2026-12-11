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
- Full runs started 2026-12-10: `--env relational --conditions 2x2,ladder --seeds
  0-4 --jobs 3` -> `logs/relational/` (log: `logs/relational/train_full.log`).

## Next
1. When training finishes: `eval.metrics`, `eval.crossplay`, `eval.generalize` on
   `logs/relational/`.
2. Possible env follow-up (needs a decision): give the defender a reason to use
   neighbour evidence, e.g. make the eviction payoff depend on blocking the host the
   flow points to, then re-run the sweep. It would need new training runs.
