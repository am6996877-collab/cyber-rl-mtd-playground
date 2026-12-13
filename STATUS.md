# Project Status

## Overview

The project is a Docker-based network lab with a Streamlit dashboard. Six network
nodes (attacker, gateway, two ordinary hosts, honeypot, and target) provide
multiple routes to a sample flag. The dashboard is a separate seventh container.

## Current features

- **BFS** selects the route with the fewest hops; **A\*** uses route costs to
  avoid risky nodes.
- The dashboard's **Learning agent** uses tabular Q-Learning and trains with the
  current firewall block included in its state.
- `agent_code/agents.py` provides separate tabular Q-Learning and SARSA
  command-line training in live or simulated environments.
- The gateway forwards traffic, applies the manually controlled firewall rule,
  and captures network packets for the lab's IDS display.
- Start the firewall controller in the gateway container, then use **Change
  blocked path** in the dashboard. The block stays fixed during an agent run;
  it does not rotate on a timer.
- The dashboard shows packet flow, per-hop output, and a session run-history
  table.

## Run

Use the PowerShell steps in [how to run.md](how%20to%20run.md). The dashboard
opens at <http://localhost:8502>. The optional command-line agents and smoke
tests are listed there as well.

## Main files

- `docker-compose.yml` and `configs/`: Docker services and images.
- `agent_code/dashboard.py`: dashboard, animation, results, and history.
- `agent_code/real_cyber_env.py`: live network environment and reward signals.
- `agent_code/solvers.py`: network graph, BFS, and risk-aware A*.
- `agent_code/mtd_agent.py`: dashboard Learning agent.
- `agent_code/agents.py`: command-line Q-Learning and SARSA trainers.
- `agent_code/mtd_controller.py`: manual gateway firewall control.
- `logs/`: runtime packet, honeypot, firewall, and training output; these are
  generated files, not project source.
