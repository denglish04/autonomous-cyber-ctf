# Autonomous Cyber CTF with Multi-Agent Reinforcement Learning

An attacker and a defender learn against each other in a simulated network
capture-the-flag game. The attacker moves laterally from host to host to
compromise a high-value target. The defender watches for suspicious activity and
tries to evict it. Both are Deep Q-Network (DQN) agents trained at the same time.

The question: does giving an agent a graph neural network (GNN) that sees the
network's structure help it, compared with a flat multilayer perceptron (MLP) of
about the same size (~400k parameters)?

## Results

Final attacker win rate after 50,000 steps, mean ± std over 3 seeds
(`logs_2x2_50k/summary.json`):

| Attacker | Defender | Attacker win rate |
| --- | --- | --- |
| MLP | GNN | 90% ± 3% |
| GNN | GNN | 48% ± 22% |
| MLP | MLP | 24% ± 18% |
| GNN | MLP | not completed |

![Learning curves](logs_2x2_50k/figures/learning_curves.png)

In these runs the GNN did not help either side. Against the same GNN defender, the
MLP attacker won more often than the GNN attacker. Against the same MLP attacker,
the GNN defender lost more often than the MLP defender. Treat this as preliminary:
there are only 3 seeds, win rates swing widely between evaluations, and the fourth
matchup did not finish. `logs/` holds earlier runs with mixed run lengths.

## Quick start

Python 3.14 and [uv](https://docs.astral.sh/uv/):

    uv sync
    uv run python -m cyberbattle.training.train_loop --smoke --device cpu
    uv run python -m cyberbattle.tests.test_eviction

Training uses a fast simulator. A second backend drives real tools in Mininet
(Linux, root) for validation.

## Layout

- `cyberbattle/`: environment, agents, training, evaluation and tests. Its
  [README](cyberbattle/README.md) has the full commands and design notes.
- `mininet_env/`: network topology and real attacker/defender actions
- `docs/DESIGN.md`: original design plan, including reward tables. Some planned
  parts, such as PPO, were not built.

Split out of the `comps_fall` senior project repo with its history. Run the
Mininet attack tools only on networks you own or are authorized to test.
