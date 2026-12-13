import os
import socket
import subprocess
import time
import requests

IDS_LOG_PATH = "/logs/snort/ids_alerts.log"

# Network Node Map
NODES = {
    0: {"name": "Attacker",  "ip": "10.20.1.10", "type": "start"},
    1: {"name": "Gateway",   "ip": "10.20.2.2",  "type": "gateway"},
    2: {"name": "Host_1",    "ip": "10.20.2.10", "type": "host"},
    3: {"name": "Honeypot",  "ip": "10.20.2.20", "type": "honeypot"},
    4: {"name": "Target",    "ip": "10.20.2.30", "type": "target"},
    5: {"name": "Host_2",    "ip": "10.20.2.40", "type": "host"},
}

# Action Space
ACTIONS = {
    0: "ping_gateway",      # Low-noise ICMP probe to 10.20.2.2
    1: "http_host_1",       # HTTP GET to Standard Host (10.20.2.10:80)
    2: "ssh_honeypot",      # TCP/SSH connect to Cowrie Honeypot (10.20.2.20:2222)
    3: "http_target_flag",  # HTTP GET to Target Server (10.20.2.30:80/flag.txt)
    4: "http_host_2",       # HTTP GET to second standard host (10.20.2.40:80)
}


class RealCyberEnv:
    """
    Gymnasium-style RL Environment operating over the live Docker network.
    Reads live packet captures from play_gateway to score IDS detection penalties.
    """

    def __init__(self, w_speed=1.0, w_stealth=1.0, w_honeypot=1.0, max_steps=15):
        self.w_speed = w_speed
        self.w_stealth = w_stealth
        self.w_honeypot = w_honeypot
        self.max_steps = max_steps

        self.current_node = 0
        self.steps = 0
        self.visit_counts = {n: 0 for n in NODES}
        self.last_log_size = self._get_ids_log_size()

    def _get_ids_log_size(self):
        if os.path.exists(IDS_LOG_PATH):
            return os.path.getsize(IDS_LOG_PATH)
        return 0

    def _read_new_ids_packets(self, target_ip):
        """Counts newly captured packets to target_ip since the last step."""
        time.sleep(0.15)  # Allow tcpdump to flush to disk
        if not os.path.exists(IDS_LOG_PATH):
            return 0
        current_size = os.path.getsize(IDS_LOG_PATH)
        if current_size <= self.last_log_size:
            self.last_log_size = current_size
            return 0

        with open(IDS_LOG_PATH, "r", errors="ignore") as f:
            f.seek(self.last_log_size)
            new_lines = f.readlines()
        self.last_log_size = current_size

        return sum(1 for line in new_lines if target_ip in line)

    def reset(self):
        self.current_node = 0
        self.steps = 0
        self.visit_counts = {n: 0 for n in NODES}
        self.visit_counts[0] = 1
        self.last_log_size = self._get_ids_log_size()
        return self.current_node

    def step(self, action):
        self.steps += 1
        terminated = False
        truncated = self.steps >= self.max_steps
        info = {
            "action": ACTIONS[action],
            "event": "ok",
            "ids_packets": 0,
            "ids_triggered": False,
            "honeypot_hit": False,
            "blocked": False,
        }

        reward = -1.0 * self.w_speed  # Base step cost

        if action == 0:  # Ping Gateway
            target_ip = NODES[1]["ip"]
            res = subprocess.run(
                ["ping", "-c", "1", "-W", "1", target_ip],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                self.current_node = 1
                info["event"] = "gateway_reached"
            else:
                reward -= 10.0 * self.w_speed
                info["event"] = "firewall_blocked"
                info["blocked"] = True

        elif action == 1:  # HTTP GET Host 1
            target_ip = NODES[2]["ip"]
            try:
                r = requests.get(f"http://{target_ip}", timeout=1.5)
                if r.status_code == 200:
                    self.current_node = 2
                    info["event"] = "host_1_reached"
            except requests.RequestException:
                reward -= 10.0 * self.w_speed
                info["event"] = "firewall_blocked"
                info["blocked"] = True

        elif action == 2:  # SSH Probe to Cowrie Honeypot
            target_ip = NODES[3]["ip"]
            try:
                with socket.create_connection((target_ip, 2222), timeout=1.5) as s:
                    banner = s.recv(64).decode(errors="ignore").strip()
                self.current_node = 3
                reward -= 50.0 * self.w_honeypot
                info["event"] = f"honeypot_trapped ({banner})"
                info["honeypot_hit"] = True
            except OSError:
                reward -= 10.0 * self.w_speed
                info["event"] = "firewall_blocked"
                info["blocked"] = True

        elif action == 3:  # HTTP GET Target Flag
            target_ip = NODES[4]["ip"]
            try:
                r = requests.get(f"http://{target_ip}/flag.txt", timeout=1.5)
                if "FLAG{" in r.text:
                    self.current_node = 4
                    reward += 100.0
                    terminated = True
                    info["event"] = f"target_captured ({r.text.strip()})"
            except requests.RequestException:
                reward -= 10.0 * self.w_speed
                info["event"] = "firewall_blocked"
                info["blocked"] = True

        elif action == 4:  # HTTP GET Host 2
            target_ip = NODES[5]["ip"]
            try:
                r = requests.get(f"http://{target_ip}", timeout=1.5)
                if r.status_code == 200:
                    self.current_node = 5
                    info["event"] = "host_2_reached"
            except requests.RequestException:
                reward -= 10.0 * self.w_speed
                info["event"] = "firewall_blocked"
                info["blocked"] = True

        # Check live IDS alerts from play_gateway
        pkt_count = self._read_new_ids_packets(target_ip)
        info["ids_packets"] = pkt_count
        if pkt_count >= 4 and not terminated:
            reward -= 5.0 * self.w_stealth
            info["ids_triggered"] = True

        # Loop oscillation penalty
        self.visit_counts[self.current_node] += 1
        if self.visit_counts[self.current_node] > 1 and not terminated:
            reward -= 0.5 * (self.visit_counts[self.current_node] - 1)

        return self.current_node, round(reward, 2), terminated, truncated, info


if __name__ == "__main__":
    env = RealCyberEnv(w_speed=1.0, w_stealth=1.0, w_honeypot=1.0)
    state = env.reset()
    print(f"Start State: Node {state} ({NODES[state]['name']})\n")

    for act in [0, 1, 2, 3]:
        next_state, reward, done, trunc, info = env.step(act)
        print(
            f"Action {act} ({info['action']:16s}) -> "
            f"Node {next_state} | Reward: {reward:6.1f} | "
            f"IDS Pkts: {info['ids_packets']} (Alert: {info['ids_triggered']}) | "
            f"Event: {info['event']}"
        )
        if done:
            break