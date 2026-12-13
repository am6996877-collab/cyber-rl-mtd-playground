"""
Phase 5 - Reinforcement-Learning agents (Tabular Q-Learning + SARSA).

The agents learn a policy over the network graph by interacting with
RealCyberEnv (live Docker packets) or with SimCyberEnv (an offline replica of
the same reward model, for fast experiments without the containers).

Topology is enforced with action masking: in each node the agent may only pick
actions that correspond to an edge of solvers.GRAPH. Without the mask the live
env would let the agent fetch /flag.txt straight from the attacker (node 0),
because the Docker routing itself does not force lateral movement.

Usage (inside the attacker container):
    python /app/agents.py                       # train both on the live network
    python /app/agents.py --env sim             # train offline, then evaluate live
    python /app/agents.py --algo sarsa --episodes 200 --w-stealth 3
"""

import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import argparse
import json
import os
import random
import time

import numpy as np

from real_cyber_env import RealCyberEnv, NODES, ACTIONS
from solvers import GRAPH, EDGE_TO_ACTION, astar_solver

N_STATES = len(NODES)
N_ACTIONS = len(ACTIONS)
RESULTS_DIR = "/logs/agents"

# (state, action) -> next node, derived from the graph edges
TRANSITIONS = {(u, a): v for (u, v), a in EDGE_TO_ACTION.items()}


def valid_actions(state):
    """Actions allowed in `state` by the network topology (action mask)."""
    return sorted({EDGE_TO_ACTION[(state, n)] for n in GRAPH.get(state, [])})


class SimCyberEnv:
    """
    Offline replica of RealCyberEnv's reward model (no packets sent).
    Numbers match what the live env produced when verified:
    ping -1, host -1-5(IDS), honeypot -1-50-5(IDS), target -1+100.
    """

    # Actions whose live traffic produces >= 4 IDS packets (TCP handshakes)
    NOISY_ACTIONS = {1, 2, 3, 4}

    def __init__(self, w_speed=1.0, w_stealth=1.0, w_honeypot=1.0, max_steps=15):
        self.w_speed = w_speed
        self.w_stealth = w_stealth
        self.w_honeypot = w_honeypot
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.current_node = 0
        self.steps = 0
        self.visit_counts = {n: 0 for n in NODES}
        self.visit_counts[0] = 1
        return self.current_node

    def step(self, action):
        self.steps += 1
        terminated = False
        truncated = self.steps >= self.max_steps
        info = {"action": ACTIONS[action], "event": "ok", "ids_packets": 0,
                "ids_triggered": False, "honeypot_hit": False, "blocked": False}
        reward = -1.0 * self.w_speed

        nxt = TRANSITIONS[(self.current_node, action)]
        self.current_node = nxt
        if nxt == 3:
            reward -= 50.0 * self.w_honeypot
            info["honeypot_hit"] = True
            info["event"] = "honeypot_trapped"
        elif nxt == 4:
            reward += 100.0
            terminated = True
            info["event"] = "target_captured"
        else:
            info["event"] = f"{NODES[nxt]['name'].lower()}_reached"

        if action in self.NOISY_ACTIONS:
            info["ids_packets"] = 6
            if not terminated:
                reward -= 5.0 * self.w_stealth
                info["ids_triggered"] = True

        self.visit_counts[self.current_node] += 1
        if self.visit_counts[self.current_node] > 1 and not terminated:
            reward -= 0.5 * (self.visit_counts[self.current_node] - 1)

        return self.current_node, round(reward, 2), terminated, truncated, info


class TabularAgent:
    """Shared epsilon-greedy machinery for Q-Learning and SARSA."""

    name = "Tabular"

    def __init__(self, alpha=0.2, gamma=0.95, epsilon=1.0, epsilon_min=0.05,
                 epsilon_decay=0.97, seed=0):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        # Invalid (masked) actions stay at -inf so they are never chosen
        self.Q = np.full((N_STATES, N_ACTIONS), -np.inf)
        for s in range(N_STATES):
            for a in valid_actions(s):
                self.Q[s, a] = 0.0

    def greedy(self, state):
        acts = valid_actions(state)
        best = max(self.Q[state, a] for a in acts)
        return self.rng.choice([a for a in acts if self.Q[state, a] == best])

    def act(self, state):
        acts = valid_actions(state)
        if self.rng.random() < self.epsilon:
            return self.rng.choice(acts)
        return self.greedy(state)

    def max_q(self, state):
        acts = valid_actions(state)
        return max(self.Q[state, a] for a in acts) if acts else 0.0

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def q_table_dict(self):
        return {
            NODES[s]["name"]: {ACTIONS[a]: round(float(self.Q[s, a]), 3)
                               for a in valid_actions(s)}
            for s in range(N_STATES) if valid_actions(s)
        }


class QLearningAgent(TabularAgent):
    """Off-policy TD control: bootstraps on the greedy next action."""

    name = "Q-Learning"

    def update(self, s, a, r, s2, a2, terminated):
        target = r if terminated else r + self.gamma * self.max_q(s2)
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class SarsaAgent(TabularAgent):
    """On-policy TD control: bootstraps on the action actually taken next."""

    name = "SARSA"

    def update(self, s, a, r, s2, a2, terminated):
        if terminated or a2 is None:
            target = r
        else:
            target = r + self.gamma * self.Q[s2, a2]
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


def make_env(kind, weights):
    cls = RealCyberEnv if kind == "live" else SimCyberEnv
    return cls(**weights)


def train(agent, env, episodes=100, verbose=True):
    """Runs TD training; returns a per-episode history for learning curves."""
    history = []
    t0 = time.perf_counter()
    for ep in range(1, episodes + 1):
        s = env.reset()
        a = agent.act(s)
        total, ids, honeypots, path = 0.0, 0, 0, [s]
        captured = False
        while True:
            s2, r, terminated, truncated, info = env.step(a)
            total += r
            ids += int(info["ids_triggered"])
            honeypots += int(info["honeypot_hit"])
            path.append(s2)
            done = terminated or truncated or not valid_actions(s2)
            a2 = None if done else agent.act(s2)
            agent.update(s, a, r, s2, a2, terminated)
            captured = captured or terminated
            if done:
                break
            s, a = s2, a2
        agent.decay_epsilon()
        history.append({
            "episode": ep, "reward": round(total, 2), "steps": len(path) - 1,
            "ids_alerts": ids, "honeypot_hits": honeypots, "captured": captured,
            "epsilon": round(agent.epsilon, 4), "path": path,
        })
        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"  [{agent.name}] ep {ep:4d} | reward {total:7.1f} | "
                  f"eps {agent.epsilon:.3f} | path {'->'.join(map(str, path))}")
    return history, time.perf_counter() - t0


def greedy_rollout(agent, env, verbose=True):
    """Executes the learned greedy policy once (epsilon = 0)."""
    s = env.reset()
    path, total, ids, honeypots, captured = [s], 0.0, 0, 0, False
    for _ in range(env.max_steps):
        acts = valid_actions(s)
        if not acts:
            break
        a = agent.greedy(s)
        s2, r, terminated, truncated, info = env.step(a)
        total += r
        ids += int(info["ids_triggered"])
        honeypots += int(info["honeypot_hit"])
        path.append(s2)
        if verbose:
            print(f"    {NODES[s]['name']:8s} --{ACTIONS[a]:16s}--> {NODES[s2]['name']:8s} "
                  f"| reward {r:6.1f} | IDS {str(info['ids_triggered']):5s} | {info['event']}")
        s = s2
        if terminated:
            captured = True
            break
        if truncated:
            break
    return {"path": path, "hops": len(path) - 1, "reward": round(total, 2),
            "ids_alerts": ids, "honeypot_hits": honeypots, "captured": captured}


def astar_reference(weights):
    """A* optimal path, used to measure the learned policy's optimality gap."""
    plan = astar_solver(**weights)
    return plan["path"]


def save_results(agent, history, train_time, evaluation, weights, env_kind):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fname = agent.name.lower().replace("-", "_") + ".json"
    out = {
        "algorithm": agent.name, "env": env_kind, "weights": weights,
        "hyperparams": {"alpha": agent.alpha, "gamma": agent.gamma,
                        "epsilon_min": agent.epsilon_min,
                        "epsilon_decay": agent.epsilon_decay},
        "train_time_s": round(train_time, 2), "q_table": agent.q_table_dict(),
        "evaluation": evaluation, "history": history,
    }
    path = os.path.join(RESULTS_DIR, fname)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path


def main():
    p = argparse.ArgumentParser(description="Train tabular RL agents on the cyber network.")
    p.add_argument("--algo", choices=["q", "sarsa", "both"], default="both")
    p.add_argument("--env", choices=["live", "sim"], default="live",
                   help="training environment (evaluation always runs live unless --no-live-eval)")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--epsilon-decay", type=float, default=0.97)
    p.add_argument("--w-speed", type=float, default=1.0)
    p.add_argument("--w-stealth", type=float, default=1.0)
    p.add_argument("--w-honeypot", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-live-eval", action="store_true")
    args = p.parse_args()

    weights = {"w_speed": args.w_speed, "w_stealth": args.w_stealth,
               "w_honeypot": args.w_honeypot}
    algos = {"q": [QLearningAgent], "sarsa": [SarsaAgent],
             "both": [QLearningAgent, SarsaAgent]}[args.algo]
    optimal = astar_reference(weights)
    eval_kind = "sim" if args.no_live_eval else "live"

    summary = []
    for cls in algos:
        agent = cls(alpha=args.alpha, gamma=args.gamma,
                    epsilon_decay=args.epsilon_decay, seed=args.seed)
        print(f"\n=== Training {agent.name} on {args.env} env "
              f"({args.episodes} episodes, weights {weights}) ===")
        history, train_time = train(agent, make_env(args.env, weights), args.episodes)

        print(f"\n  Learned Q-table ({agent.name}):")
        for node, qs in agent.q_table_dict().items():
            print(f"    {node:8s} " + "  ".join(f"{k}={v:7.2f}" for k, v in qs.items()))

        print(f"\n  Greedy policy on {eval_kind} env:")
        ev = greedy_rollout(agent, make_env(eval_kind, weights))
        ev["matches_astar"] = ev["path"] == optimal
        path = save_results(agent, history, train_time, ev, weights, args.env)
        print(f"  Saved -> {path}")
        summary.append((agent.name, ev, train_time))

    print(f"\n--- RL Agents vs Risk-Aware A* "
          f"(A* path: {' -> '.join(NODES[n]['name'] for n in optimal)}) ---")
    print(f"{'Agent':<11} | {'Hops':<4} | {'Reward':<7} | {'IDS':<3} | {'Honeypot':<8} | "
          f"{'Captured':<8} | {'=A*':<5} | Train (s)")
    print("-" * 78)
    for name, ev, t in summary:
        print(f"{name:<11} | {ev['hops']:<4} | {ev['reward']:<7.1f} | {ev['ids_alerts']:<3} | "
              f"{ev['honeypot_hits']:<8} | {str(ev['captured']):<8} | "
              f"{str(ev['matches_astar']):<5} | {t:.1f}")


if __name__ == "__main__":
    main()
