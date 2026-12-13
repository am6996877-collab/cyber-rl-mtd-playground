"""
Learning agent using tabular Q-Learning.

A normal agent memorizes one path. Under Moving Target Defense that fails, because
the open route keeps changing. So here the STATE includes what the MTD is currently
blocking, and the agent learns a policy that ADAPTS:

    state = (current_node, blocked_route)      blocked_route in {None, 'Host_1', 'Honeypot', 'Host_2'}

It trains fast on a simulator where each episode has a random route blocked,
then evaluates the learned policy on the LIVE network, reading the real block from
/logs/snort/mtd_state.json (written by mtd_controller.py).

Run (with the MTD controller running in another terminal):
    docker exec play_attacker python /app/mtd_agent.py
"""
import json
import random

from real_cyber_env import RealCyberEnv, NODES, ACTIONS
from solvers import GRAPH, EDGE_TO_ACTION

MTD_STATE_FILE = "/logs/snort/mtd_state.json"

BLOCK_NODE = {"Host_1": 2, "Honeypot": 3, "Host_2": 5}
BLOCKS = [None, *BLOCK_NODE]


def valid_actions(node, blocked=None):
    blocked_node = BLOCK_NODE.get(blocked)
    return [
        EDGE_TO_ACTION[(node, nxt)]
        for nxt in GRAPH.get(node, [])
        if nxt != blocked_node
    ]


def action_dest(node, action):
    for nxt in GRAPH.get(node, []):
        if EDGE_TO_ACTION[(node, nxt)] == action:
            return nxt
    return None


class MtdSim:
    """Offline reward model + MTD blocking, for fast training (no packets)."""

    def __init__(self, w_speed=1.0, w_stealth=1.0, w_honeypot=1.0, max_steps=12):
        self.w_speed, self.w_stealth, self.w_honeypot = w_speed, w_stealth, w_honeypot
        self.max_steps = max_steps

    def reset(self, blocked):
        self.node, self.steps, self.blocked = 0, 0, blocked
        return self.node

    def step(self, action):
        self.steps += 1
        truncated = self.steps >= self.max_steps
        dest = action_dest(self.node, action)

        # Route blocked by MTD -> firewall drops it, agent stays put
        if self.blocked and dest == BLOCK_NODE.get(self.blocked):
            return self.node, -10.0 * self.w_speed, False, truncated, {"event": "firewall_blocked"}

        reward = -1.0 * self.w_speed
        self.node = dest
        terminated = False
        if dest == 3:                       # honeypot
            reward -= 50.0 * self.w_honeypot
        elif dest == 4:                     # target
            reward += 100.0
            terminated = True
        if action != 0 and not terminated:  # Network probes trip the IDS
            reward -= 5.0 * self.w_stealth
        return self.node, round(reward, 2), terminated, truncated, {"event": "ok"}


def train(episodes=400, alpha=0.4, gamma=0.95, eps=1.0, eps_min=0.05, eps_decay=0.99,
          w_speed=1.0, w_stealth=1.0, w_honeypot=1.0):
    sim = MtdSim(w_speed, w_stealth, w_honeypot)
    Q = {}

    def q(s):
        return Q.setdefault(s, {a: 0.0 for a in range(len(ACTIONS))})

    for _ in range(episodes):
        blocked = random.choice(BLOCKS)          # MTD randomizes the block each episode
        node = sim.reset(blocked)
        done = False
        while not done:
            acts = valid_actions(node, blocked)
            if not acts:
                break
            s = (node, blocked)
            a = random.choice(acts) if random.random() < eps else max(acts, key=lambda x: q(s)[x])
            node2, r, term, trunc, _ = sim.step(a)
            done = term or trunc or not valid_actions(node2, blocked)
            future = max(
                (q((node2, blocked))[x] for x in valid_actions(node2, blocked)),
                default=0.0,
            )
            target = r if term else r + gamma * future
            q(s)[a] += alpha * (target - q(s)[a])
            node = node2
        eps = max(eps_min, eps * eps_decay)
    return Q


def greedy_plan(Q, blocked):
    """The path the learned policy chooses under a given block."""
    node, path, acts = 0, [0], []
    for _ in range(6):
        valid = valid_actions(node, blocked)
        if not valid:
            break
        qv = Q.get((node, blocked), {a: 0.0 for a in range(len(ACTIONS))})
        best = max(valid, key=lambda a: qv[a])
        nxt = action_dest(node, best)
        acts.append(best)
        path.append(nxt)
        node = nxt
        if node == 4:
            break
    return path, acts


def read_live_block():
    try:
        with open(MTD_STATE_FILE) as f:
            return json.load(f).get("blocked_name")
    except (OSError, ValueError):
        return None


if __name__ == "__main__":
    print("=== Training learning agent (offline, fast) ===\n")
    Q = train()

    print("Learned policy for each MTD situation:")
    for b in BLOCKS:
        path, _ = greedy_plan(Q, b)
        label = "no block" if b is None else f"{b} blocked"
        print(f"  [{label:16s}]  " + " -> ".join(NODES[n]["name"] for n in path))

    live_block = read_live_block()
    print(f"\n=== Live network — MTD is currently blocking: {live_block or 'nothing'} ===")
    plan_path, plan_acts = greedy_plan(Q, live_block)
    print("Agent adapts and plans: " + " -> ".join(NODES[n]["name"] for n in plan_path) + "\n")

    env = RealCyberEnv()
    env.reset()
    total = 0.0
    for a in plan_acts:
        ns, r, term, trunc, info = env.step(a)
        total += r
        print(f"  {ACTIONS[a]:16s} -> {NODES[ns]['name']:8s} | reward {r:6.1f} | {info['event']}")
        if term:
            break
    print(f"\nTotal reward on the live network: {round(total, 2)}  "
          f"(agent chose this path because of what MTD was blocking)")
