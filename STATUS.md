# mrk_4 status (work in progress, paused 2026-12-10)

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

## Next
1. Finish smoke test: `python -m cyberbattle.training.train_loop --smoke --env relational --conditions ladder`.
2. Not yet ported/updated: `eval/crossplay.py`, `eval/generalize.py` (bigger graphs),
   metrics last-K bootstrap CIs + factorial effects; tests not yet updated for the
   new signatures (adj arg, encoder ladder, procedural env).
