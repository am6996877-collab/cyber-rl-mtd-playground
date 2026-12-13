"""Manual Moving Target Defense controller for the gateway container.

The blocked route only changes when requested by the dashboard. The Target
and Gateway are never blocked, so a path to the flag always exists.

It writes the current state to /logs/mtd_state.json (a shared volume) so the
environment and the dashboard can see which route is blocked right now.

Run it in its own terminal:
    docker exec play_gateway python3 /app/mtd_controller.py
Use “Change blocked path” in the dashboard to move the firewall manually.
Stop with Ctrl+C (it cleans up its rules).
"""
import json
import os
import random
import signal
import subprocess
import sys
import time

STATE_FILE = "/logs/mtd_state.json"
PAUSE_FILE = "/logs/mtd_pause"
CHANGE_FILE = "/logs/mtd_change.json"
HEARTBEAT_INTERVAL = 5

# Routes MTD is allowed to shift. The Target and Gateway are never touched.
SHIFTABLE = {
    "Host_1":   "10.20.2.10",
    "Honeypot": "10.20.2.20",
    "Host_2":   "10.20.2.40",
}


def iptables(*args):
    subprocess.run(["iptables", *args],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def block(ip):
    # Insert at the TOP of FORWARD so our DROP wins over Docker's ACCEPT rules.
    iptables("-I", "FORWARD", "1", "-d", ip, "-j", "DROP")


def unblock(ip):
    for _ in range(3):  # delete any duplicates of the rule
        iptables("-D", "FORWARD", "-d", ip, "-j", "DROP")


def clear_all():
    for ip in SHIFTABLE.values():
        unblock(ip)
    for path in (STATE_FILE, PAUSE_FILE, CHANGE_FILE):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def write_state(name, ip, change_id=None, paused=False, pause_id=None):
    with open(STATE_FILE, "w") as f:
        json.dump({
            "blocked_name": name,
            "blocked_ip": ip,
            "ts": time.time(),
            "paused": paused,
            "pause_id": pause_id,
            "change_id": change_id,
        }, f)


def read_pause_request():
    try:
        with open(PAUSE_FILE) as f:
            return f.read().strip() or None
    except FileNotFoundError:
        return None


def shutdown(*_):
    print("\n[MTD] stopping — clearing all firewall shifts...", flush=True)
    clear_all()
    sys.exit(0)


def main():
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    clear_all()  # start from a clean slate
    print("[MTD] controller started — use the dashboard to change the blocked route "
          "(Target 10.20.2.30 stays reachable). Ctrl+C to stop.", flush=True)

    current = None
    last_change_id = None
    names = list(SHIFTABLE.keys())
    last_heartbeat = 0.0
    while True:
        pause_id = read_pause_request()
        if pause_id:
            if current:
                write_state(
                    *current,
                    change_id=last_change_id,
                    paused=True,
                    pause_id=pause_id,
                )
                print(f"[MTD] holding {current[0]} block for agent run", flush=True)
            while read_pause_request() == pause_id:
                time.sleep(0.1)
            if current:
                write_state(*current, change_id=last_change_id)
                print("[MTD] agent run finished; manual firewall control resumed", flush=True)
            continue

        if current is None:
            name = names[0]
            current = (name, SHIFTABLE[name])
            block(current[1])
            write_state(*current)
            print(f"[MTD] now BLOCKING route to {name} ({current[1]})", flush=True)

        try:
            with open(CHANGE_FILE) as request_file:
                request = json.load(request_file)
        except FileNotFoundError:
            request = None
        except (OSError, ValueError) as error:
            print(f"[MTD] invalid manual change request: {error}", flush=True)
            request = None
            try:
                os.remove(CHANGE_FILE)
            except FileNotFoundError:
                pass

        if request and request.get("request_id"):
            choices = [name for name in names if name != current[0]]
            name = random.choice(choices)
            ip = SHIFTABLE[name]
            block(ip)
            unblock(current[1])
            current = (name, ip)
            last_change_id = request["request_id"]
            write_state(*current, change_id=last_change_id)
            print(f"[MTD] manually changed block -> {name} ({ip})", flush=True)
            try:
                with open(CHANGE_FILE) as request_file:
                    latest_request = json.load(request_file)
                if latest_request.get("request_id") == request["request_id"]:
                    os.remove(CHANGE_FILE)
            except FileNotFoundError:
                pass

        if time.monotonic() - last_heartbeat >= HEARTBEAT_INTERVAL:
            write_state(*current, change_id=last_change_id)
            last_heartbeat = time.monotonic()
        time.sleep(0.1)


if __name__ == "__main__":
    main()
