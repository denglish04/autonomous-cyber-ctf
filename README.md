#### Graph Neural Networks for Context-Aware Reinforcement Learning in Adversarial Cyber Network Simulation

This is a cyber battle simulator training RL-Agents with GNN context against each other.
    - Both Agents are provided with GNN layers to interpret the network topology during the simulation
    - The defensive agent is provided with a graph topology of the whole network 
    - The offensive agent is provided with a graph topology based on its exploration history 


# Actions space and Rewards for Offensive RL-Agents are defined as follows: 
    ___________________________________________________________________________________________|
    |       ACTION       |  REWARD  |  RATIONALE                                               |
    -------------------------------------------------------------------------------------------|
    | Successful Exploit |  + 100   | Terminal win condition                                   | 
    | Trap Hit           |  - 80    | Punishes falling for Trap Set by defender (@ -4 cost)    |
    | Port Scan          |  - 0.125 | Cheap and repeatable recon                               |
    | Exploit Attempt    |  - 0.25  | Commit to action with low cost                           |
    | Cancel Exploit     |  - 4     | Bail out if detection risk rises at increased cost       | 
    | Change IP          |  - 8     | Evade Rate Limit IP  (defender action)                   | 
    | Flood Attempt      |  - 1     | Loud action, semicheap to launch mirrors Rate Limit IP   |
    | Flood Success      |  + 15/25 | Disruption only, intentionally lower reward than exploit |
    | Flood Detected     |  - 30    | Strong Negative Reward                                   |
    -------------------------------------------------------------------------------------------|


# Action space and Rewards for Defensive RL-Agents are defined as follows: 
    ______________________________________________________________________________________________|
    |       ACTION       |  REWARD  |  RATIONALE                                                  |
    ----------------------------------------------------------------------------------------------|
    | Successful Defense |  + 100   | Terminal win cond - 200 step episode w/o succesful exploit  | 
    | Rate limit IP      |  - 8     | Counter Attacker Change IP                                  | 
    | Rate limit Port    |  - 12    | Counters sustained Flood Attempt without closing service    |
    | Close Port         |  - 40    | Heavy cost, deny port to attacker and legit traffic         |
    | Trap Set           |  - 4     | Bail out if detection risk rises at increased cost          |
    | Block Normal Req   |  - 8     | False-postive, defender blocks legit traffic                |
    | Flood Detected     |  + 20/30 | Correctly identify flood in prog, pairs attr flood detected | 
    | False Flood Alarm  |  - 15    | Flags legit traffic spike and Rate Limit Port on clean host |
    | Missed Flood       |  - 25/40 | Flood occurs with no response, costs def what attr gains    |
    ----------------------------------------------------------------------------------------------|



# Mininet State Space
The state space is configured using MININET and 
    - 1500 Episodes - Max 200 actions steps per episode 
    - Hosts are executing "a software" vulnerable to exploitation 
    - steps can timeout if the actions hang


Controller (your RL training loop, outside Mininet)
    │
    ├── sends actions via SSH/RPC to Mininet host processes
    │
Mininet process (run as root, e.g. via `sudo mn` or Python API)
    ├── Attacker host(s) — real nmap, hping3, exploit scripts
    ├── Target host(s) — vulnerable service(s) running
    ├── Defender control point — switch or a Mininet host running iptables/tc, or an SDN controller (Ryu) managing OVS flow rules
    └── Monitoring — tcpdump/OVS stats feeding state back to controller

- tc filters, iptables rules, and OVS flow tables all persist independently of Mininet’s own net.stop(). If you don’t explicitly flush iptables -F, remove tc qdiscs, and clear OVS flow tables between episodes, episode 2 inherits episode 1’s rate limits/blocks silently — this is a very easy source of corrupted training data that’s hard to debug after the fact.


# Attacker Commands for Actions
    _________________________________________________________________________________|
    |       Action         |         Command Implementation                          | 
    ---------------------------------------------------------------------------------|
    |        Scan          |     host.cmd('nmap -sS -p- {target_ip}')                | 
    |     Exploit Attempt  |     to be determined                                    | 
    |     Flood Attempt    |     host.cmd('hping3 -S --flood -p {port} {target_ip}') |
    |     Cancel Exploit   |     pkill or track PID and os.kill                      | 
    |       Change IP      |     host.cmd('ifconfig {intf} {new_ip}')                | 
    |                                            ## update topology static routes?   |
    ---------------------------------------------------------------------------------|

# Defender Commands for Actions
    ________________________________________________________________________________________|
    |      Action          |         Command Implementation                                 |
    ----------------------------------------------------------------------------------------|
    |    Rate limit IP     |  tc filter add dev {intf} match ip src {ip} police rate {rate} |             
    |    Rate limit Port   |  tc filter add dev {intf} match port {port} police rate {port} | 
    |    Close Port        |  iptables -A INPUT -p tcp --dport {port} -j DROP               | 
    |    Trap Set          |  netcat -1k (honeypot ie fake SSH/HTTP listener)               | 
    |    Block Normal Req  |  flow rule or iptable rule dropping legit traffic              | 
    ----------------------------------------------------------------------------------------|
    
# Service with real vulnerability 
- [Metasploitable](https://sourceforge.net/projects/metasploitable/)
- An intentionally vulnerable Linux virtual machine. This VM can be used to conduct security training, test security tools, and practice common penetration testing techniques.
- Detect success programmatically — a reverse shell callback listener is the cleanest signal (bind a listener on the attacker host, treat “connection received” as ground truth), rather than parsing exploit tool stdout, which is brittle

# Gymnasium Framework for Multi-Agent Training 
- [PettingZoo](https://github.com/Farama-Foundation/PettingZoo)
- PettingZoo is a Python library for conducting research in multi-agent reinforcement learning, akin to a multi-agent version of Gymnasium. 

# Evaluation Plan 
- Win Rate over Time 
- false positive rate 

## Planned File Structure 
cyberbattle-gnn/
├── README.md
├── configs/
│   ├── topology_default.yaml          # Mininet topology params (hosts, subnets, links)
│   ├── training_config.yaml           # episodes, max steps, PPO hyperparams
│   └── reward_tables.yaml             # Tables 3 & 4 as data, not hardcoded constants
│
├── mininet_env/
│   ├── topology.py                    # build_topology(), deploy_services_and_traps()
│   ├── network_reset.py               # hard_reset_network_state() — flush iptables/tc/OVS
│   ├── attacker_actions.py            # scan(), exploit_attempt(), flood_attempt(), change_ip(), cancel_exploit()
│   ├── defender_actions.py            # rate_limit_ip(), rate_limit_port(), close_port(), trap_set(), block_request()
│   ├── outcome_probes.py              # detect_compromise(), detect_flood(), trap_hit_check(), latency_probe()
│   └── exploit/
│       ├── listener.py                # reverse-shell callback listener for ground-truth exploit success
│       └── msf_resource_scripts/      # Metasploit resource scripts per target service
│
├── graph_state/
│   ├── attacker_knowledge_graph.py    # incrementally-built discovery graph (grows per episode)
│   ├── defender_graph.py              # fixed-topology graph w/ hidden compromise labels
│   └── feature_schema.py              # NODE_FEATURES, EDGE_FEATURES constants + extraction fns
│
├── gnn/
│   ├── encoder.py                     # shared GAT/GraphSAGE encoder class
│   ├── policy_heads.py                # action scoring head, value head
│   └── aux_heads.py                   # compromise classifier, attack-path edge scorer (defender only)
│
├── env/
│   ├── pettingzoo_env.py              # ParallelEnv wrapper tying mininet_env + graph_state together
│   └── action_masking.py              # valid-action masks (discovered nodes, port states, etc.)
│
├── training/
│   ├── ppo_attacker.py
│   ├── ppo_defender.py
│   ├── train_loop.py                  # alternating-freeze / simultaneous training orchestration
│   └── self_play_pool.py              # checkpoint pool, if/when you get to self-play
│
├── sim_fallback/                      # optional but recommended: fast abstract env for pretraining
│   └── abstract_cyberbattle_env.py    # same action/reward schema, no real Mininet calls
│
├── eval/
│   ├── metrics.py                     # win rate, FP rate, episode length tracking
│   └── generalization_test.py         # train on hosts A/B, test on isomorphic C/D
│
├── scripts/
│   ├── run_training.py
│   ├── run_eval.py
│   └── sanity_check_actions.py        # standalone test of each attacker/defender command, outside RL loop
│
├── tests/
│   ├── test_network_reset.py
│   ├── test_feature_extraction.py
│   └── test_attacker_view_isolation.py   # explicitly verify attacker graph never leaks ground truth
│
└── logs/
    └── (episode logs, checkpoints, outcome traces — gitignored)


# GOALS
Compare Rl-Agent Defender against Deeplearning GNN Encoder RL-Agent 
- Win rate over training episodes (learning curves)	Basic sample efficiency — does GNN converge faster/to a higher win rate? 
- Detection precision/recall curve (for the defender’s flood/compromise inference)	Does the GNN’s relational signal produce a better precision/recall tradeoff than a flat baseline computing suspicion per-host independently?
- Wall-clock/sample efficiency	GNNs are often slower to train per-step but may need fewer episodes to reach a given win rate — worth reporting both axes honestly rather than cherry-picking whichever favors your hypothesis

# POSTER
    - abstract 
    - Introduction 
    - Methodology
    - (your attacker/defender/GNN pipeline), 
    - Architecture diagram placeholder, 
    - Results, 
    - Conclusion
