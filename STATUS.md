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

## Next
1. SPEED: relational training is far too slow on CPU (profile: ~0.08 s per learn
   step; time is in encoder forward/backward + detector training every step).
   Options: train detector every k steps, smaller batch for detector, use CUDA,
   train_freq 2-4.
2. Finish smoke test: `python -m cyberbattle.training.train_loop --smoke --env relational --conditions ladder`.
3. Not yet ported/updated: `eval/crossplay.py`, `eval/generalize.py` (bigger graphs),
   metrics last-K bootstrap CIs + factorial effects; tests not yet updated for the
   new signatures (adj arg, encoder ladder, procedural env).
