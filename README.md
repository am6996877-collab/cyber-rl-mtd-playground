# Cyber RL Network Lab

A local Docker lab for comparing route-finding and reinforcement-learning agents
on a small network with a firewall, packet monitor, decoy hosts, and a honeypot.
The dashboard is available at <http://localhost:8502> after startup.

## Run it

Follow [how to run.md](how%20to%20run.md) for the PowerShell commands to start
the Docker lab, open the dashboard, run the manual firewall controller, and stop
the containers.

## Agents

- **BFS** chooses a route with the fewest hops.
- **A\*** weighs route cost and security risk.
- **Learning agent** uses tabular Q-Learning and accounts for the current
  firewall block.
- `agent_code/agents.py` also provides Q-Learning and SARSA training from the
  command line.

## Playground copy

This is an experimental copy of the lab that can run beside the original:

| | Original | Playground |
|---|---|---|
| Compose project | `cyber_rl_lab` | `cyber_rl_play` |
| Containers | `cyber_*` | `play_*` |
| Subnets | `10.10.1.0/24`, `10.10.2.0/24` | `10.20.1.0/24`, `10.20.2.0/24` |
| Dashboard | <http://localhost:8501> | <http://localhost:8502> |

Changes from the original:

- Removed unused packages (`scapy`, `paramiko`, `net-tools`) from the attacker image.
- Removed `execute_on_live_network` and the command-line block from `solvers.py`;
  BFS and A* run from the dashboard.

This is an isolated educational lab. Run it locally, not against networks you
do not own or have permission to test.
