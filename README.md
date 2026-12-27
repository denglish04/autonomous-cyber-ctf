# Autonomous Cyber CTF with Multi-Agent Reinforcement Learning

An attacker and a defender learn against each other in a simulated network
capture-the-flag game. The attacker moves laterally from host to host to
compromise a high-value target. The defender watches for suspicious activity and
tries to evict it. Both are Deep Q-Network (DQN) agents trained at the same time.

The question: does a graph neural network (GNN) encoder help an agent attack or
defend a network, compared with a multilayer perceptron (MLP) of about the same
size (~400k parameters)?

## Results

**The GNN helped the defender.** Against the MLP attacker, averaged over the last
five evaluations (3 seeds, 50,000 steps):

| Defender | MLP attacker win rate | Steps to learn to stop it |
| --- | --- | --- |
| GNN | 3% | about 5,000 to 15,000 |
| MLP | 32% | about 40,000 |

**The attacker comparison is still open.** The GNN attacker did not learn under
DQN: it won under 17% of games even against an idle defender.

![Attacker win rate against trained and idle defenders](docs/figures/defender_gap_2x2.png)

Limits: 3 seeds per pairing, short training, and a simulator rather than real
network traffic. By the end of training the MLP defender also stopped the attacker;
its 32% average includes earlier, weaker checkpoints.

## How it works

Each episode generates a new random network. The rules reward reasoning about how
hosts connect: for example, the target is locked and its key sits on another host
in the same subnet. In a check with scripted attackers, one that used the graph had a
win rate 81 percentage points higher than one that ignored it.

An earlier version used one fixed 25-node network, where a scripted attacker that
ignored the graph already won every game, so it was not a fair test. Its results are
in `logs_2x2_50k/` and the older `logs/history_*` files. That environment is still
available with `--env legacy`.

## Quick start

Python 3.14 and [uv](https://docs.astral.sh/uv/). Full training needs a CUDA GPU.

    uv sync
    uv run python -m cyberbattle.tests.test_winnability
    uv run python -m cyberbattle.scripts.relational_gap --env relational

Train the 2x2 study:

    uv run python -m cyberbattle.training.train_loop --env relational \
        --conditions 2x2 --seeds 0,1,2 --device cuda --jobs 3

## Layout

- `cyberbattle/`: environment, agents, training, evaluation and tests. Its
  [README](cyberbattle/README.md) has the full commands and design notes.
- `mininet_env/`: real attacker and defender actions for Mininet (Linux, root).
  Used to validate actions in the earlier version, not for the results above.
- `docs/STATUS.md`: development log. `docs/DESIGN.md`: original plan.

Split out of the `comps_fall` senior project repo with its history. Run the
Mininet attack tools only on networks you own or are authorized to test.
