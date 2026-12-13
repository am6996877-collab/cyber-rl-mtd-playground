import heapq
import time
from collections import deque
from real_cyber_env import NODES

# Network adjacency graph (u -> list of reachable neighbors)
# Path A (2 hops, deceptive): 0 -> 3 (Honeypot) -> 4 (Target)
# Safe paths (3 hops): 0 -> 1 (Gateway) -> 2/5 (Host_1/Host_2) -> 4 (Target)
GRAPH = {
    0: [1, 3],
    1: [2, 5],
    2: [4],
    3: [4],
    4: [],
    5: [4],
}

# Maps each graph hop (u, v) to the real network action in RealCyberEnv
EDGE_TO_ACTION = {
    (0, 1): 0,  # ping_gateway
    (0, 3): 2,  # ssh_honeypot
    (1, 2): 1,  # http_host_1
    (1, 5): 4,  # http_host_2
    (2, 4): 3,  # http_target_flag
    (3, 4): 3,  # http_target_flag
    (5, 4): 3,  # http_target_flag
}

# Admissible heuristic h(n): minimum hops remaining to Target (Node 4)
MIN_HOPS_TO_TARGET = {0: 2, 1: 2, 2: 1, 3: 1, 4: 0, 5: 1}


def node_security_cost(node, w_speed=1.0, w_stealth=1.0, w_honeypot=1.0):
    """Multi-objective security cost for entering a node."""
    node_type = NODES[node]["type"]
    if node_type == "gateway":
        return 1.0 * w_speed
    if node_type == "host":
        return (1.0 * w_speed) + (5.0 * w_stealth)
    if node_type == "honeypot":
        return (1.0 * w_speed) + (50.0 * w_honeypot)
    if node_type == "target":
        return 1.0 * w_speed
    return 0.0


def bfs_solver(start=0, goal=4):
    """Unweighted Breadth-First Search: minimizes hop count, ignores security risk."""
    t0 = time.perf_counter()
    queue = deque([(start, [start])])
    visited = {start}
    explored = 0

    while queue:
        node, path = queue.popleft()
        explored += 1
        if node == goal:
            runtime_ms = (time.perf_counter() - t0) * 1000
            return {"algorithm": "BFS", "path": path, "explored": explored, "runtime_ms": runtime_ms}

        for neighbor in GRAPH.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return {"algorithm": "BFS", "path": None, "explored": explored, "runtime_ms": 0.0}


def astar_solver(start=0, goal=4, w_speed=1.0, w_stealth=1.0, w_honeypot=1.0):
    """Risk-Aware A* Search: evaluates f(n) = g(n) + h(n) to avoid high-risk traps."""
    t0 = time.perf_counter()
    # Priority queue items: (f_score, g_score, node, path)
    pq = [(MIN_HOPS_TO_TARGET[start] * w_speed, 0.0, start, [start])]
    best_g = {start: 0.0}
    explored = 0

    while pq:
        f_score, g_score, node, path = heapq.heappop(pq)
        explored += 1

        if node == goal:
            runtime_ms = (time.perf_counter() - t0) * 1000
            return {
                "algorithm": "Risk-Aware A*",
                "path": path,
                "planned_cost": g_score,
                "explored": explored,
                "runtime_ms": runtime_ms,
            }

        for neighbor in GRAPH.get(node, []):
            step_cost = node_security_cost(neighbor, w_speed, w_stealth, w_honeypot)
            new_g = g_score + step_cost
            if new_g < best_g.get(neighbor, float("inf")):
                best_g[neighbor] = new_g
                h = MIN_HOPS_TO_TARGET[neighbor] * w_speed
                heapq.heappush(pq, (new_g + h, new_g, neighbor, path + [neighbor]))

    return {"algorithm": "Risk-Aware A*", "path": None, "explored": explored, "runtime_ms": 0.0}
