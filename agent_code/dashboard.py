"""Compact Streamlit dashboard for the existing local Docker cyber-RL lab."""
import html
import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime

import streamlit as st
from real_cyber_env import RealCyberEnv, NODES
from solvers import bfs_solver, astar_solver, GRAPH, EDGE_TO_ACTION
from mtd_agent import train as mtd_train, greedy_plan, BLOCK_NODE

st.set_page_config(page_title="Cyber-RL MTD Dashboard", page_icon="🛡️", layout="wide")
STATE, PAUSE, CHANGE = (f"/logs/snort/mtd_{name}" for name in ("state.json", "pause", "change.json"))
COLORS = dict(start="#3B82F6", gateway="#9CA3AF", host="#22C55E", honeypot="#EF4444", target="#F59E0B")
AGENTS = ("BFS", "Risk-Aware A*", "Learning agent")
esc = lambda value: html.escape(str(value))

st.markdown("""<style>
.block-container{max-width:1800px;padding-top:1.8rem}
.flow{background:#0b1220;color:#f8fafc;padding:1rem;border-radius:12px;margin:.6rem 0}
.track{display:flex;align-items:center;overflow-x:auto;padding:1rem 0}
.node{min-width:7rem;text-align:center;white-space:nowrap}.node small{color:#cbd5e1}
.dot{display:block;width:12px;height:12px;border-radius:50%;margin:6px auto}
.edge{height:3px;min-width:2rem;flex:1;background:#475569;position:relative}
.passed{background:#34d399}.blocked{background:#ef4444!important}
.active{background:#1e5473}.active:after{content:"";position:absolute;top:-5px;width:13px;height:13px;border-radius:50%;background:#38bdf8;box-shadow:0 0 14px #38bdf8;animation:travel 1.15s infinite alternate}
@keyframes travel{from{left:0}to{left:calc(100% - 13px)}}
@media(prefers-reduced-motion:reduce){.active:after{animation:none;left:calc(100% - 13px)}}
</style>""", unsafe_allow_html=True)


def read_mtd():
    try:
        with open(STATE) as f:
            d = json.load(f)
        return dict(active=time.time() - d.get("ts", 0) < 60,
                    name=d.get("blocked_name"), ip=d.get("blocked_ip"),
                    paused=d.get("paused", False), pause_id=d.get("pause_id"),
                    change_id=d.get("change_id"))
    except (OSError, ValueError):
        return dict(active=False, name=None, ip=None, paused=False, pause_id=None, change_id=None)


def wait_mtd(condition, error, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = read_mtd()
        if condition(state):
            return state
        time.sleep(0.1)
    raise RuntimeError(error)


def write_request(path, content):
    temp = f"{path}.{uuid.uuid4().hex}"
    with open(temp, "w") as f:
        f.write(content)
    os.replace(temp, path)


def change_block():
    state = read_mtd()
    if not state["active"] or state["paused"]:
        raise RuntimeError("Firewall controller must be active and not paused.")
    request = uuid.uuid4().hex
    write_request(CHANGE, json.dumps({"request_id": request}))
    return wait_mtd(lambda s: s["active"] and s["change_id"] == request,
                    "Gateway did not confirm the firewall change.")


@contextmanager
def hold_firewall():
    state = read_mtd()
    if not state["active"]:
        yield state
        return
    if state["paused"]:
        raise RuntimeError("Firewall is already held by another run.")
    request = uuid.uuid4().hex
    write_request(PAUSE, request)
    try:
        yield wait_mtd(lambda s: s["active"] and s["paused"] and s["pause_id"] == request,
                       "Gateway did not acknowledge the firewall hold.")
    finally:
        try:
            with open(PAUSE) as f:
                owned = f.read().strip() == request
        except FileNotFoundError:
            owned = False
        if owned:
            os.remove(PAUSE)
            wait_mtd(lambda s: not s["paused"] or s["pause_id"] != request,
                     "Gateway did not release the firewall.", timeout=3)


def topology(path=(), blocked=None):
    edges = set(zip(path, path[1:]))
    dot = ['digraph G { rankdir=LR; bgcolor="transparent";',
           'node [shape=box, style="filled,rounded", fontcolor=white, margin=0.22];']
    for n, m in NODES.items():
        label = f'{m["name"]}\n{m["ip"]}' + ("\n⛔ BLOCKED" if n == blocked else "")
        border = ', color="#DC2626", penwidth=3, style="filled,rounded,dashed"' if n == blocked else (', color=white, penwidth=3' if n in path else ', penwidth=0')
        dot.append(f'{n} [label={json.dumps(label, ensure_ascii=False)}, fillcolor="{COLORS[m["type"]]}"{border}];')
    for u, neighbors in GRAPH.items():
        for v in neighbors:
            style = 'color="#DC2626", style=dashed, penwidth=2' if v == blocked else ('color="#FACC15", penwidth=3' if (u, v) in edges else 'color="#4B5563"')
            dot.append(f'{u} -> {v} [{style}];')
    return "\n".join(dot + ["}"])


def show_flow(box, path, name, index, row, complete=False, final=False):
    if not path or not row:
        box.caption("No packet hops were recorded.")
        return
    parts = []
    failed = row["Blocked"]
    for i, n in enumerate(path):
        m = NODES[n]
        color = "#ef4444" if failed and i == index + 1 else COLORS[m["type"]]
        parts.append(f'<div class="node"><b>{esc(m["name"])}</b><span class="dot" style="background:{color}"></span><small>{esc(m["ip"])}</small></div>')
        if i < len(path) - 1:
            style = "passed" if complete or i < index else ""
            if not complete and i == index:
                style = "blocked" if failed else ("passed" if final else "active")
            parts.append(f'<span class="edge {style}"></span>')
    step = "Route complete" if complete else ("Route blocked" if failed else f"Packet {index + 1} of {len(path) - 1}")
    box.markdown(f'<div class="flow"><b>📡 {esc(name)} · {step}</b><div class="track">{"".join(parts)}</div>'
                 f'Action: <b>{esc(row["Action"])}</b> · IDS: {esc(row["IDS"])} · {esc(row["IDS pkts"])} packets'
                 f'<div>{esc(row["Event"])}</div></div>', unsafe_allow_html=True)


def execute(name, weights, box):
    with hold_firewall() as state:
        blocked = state["name"] if state["active"] else None
        if name == "Learning agent":
            path, _ = greedy_plan(mtd_train(**weights), blocked)
            details = f"Firewall block at run: {blocked or 'none'}"
        else:
            plan = bfs_solver() if name == "BFS" else astar_solver(**weights)
            path = plan["path"]
            details = f'Explored {plan["explored"]} states · search {plan["runtime_ms"]:.3f} ms'

        path = path or []
        env = RealCyberEnv(**weights)
        env.reset()
        rows, total, alerts, traps, success = [], 0.0, 0, 0, False
        for u, v in zip(path, path[1:]):
            _, reward, terminated, _, info = env.step(EDGE_TO_ACTION[u, v])
            total += reward
            alerts += int(info["ids_triggered"])
            traps += int(info["honeypot_hit"])
            success = success or terminated
            rows.append({"Hop": f'{NODES[u]["name"]} → {NODES[v]["name"]}',
                         "Action": info["action"], "Reward": reward, "IDS pkts": info["ids_packets"],
                         "IDS": "🚨" if info["ids_triggered"] else "—", "Blocked": info["blocked"], "Event": info["event"]})
            show_flow(box, path, name, len(rows) - 1, rows[-1])
            time.sleep(0.7)
            if info["blocked"]:
                break
        result = dict(name=name, path=path, blocked=blocked, rows=rows, success=success,
                      reward=round(total, 2), alerts=alerts, traps=traps, details=details)
    return result


def save_result(r):
    st.session_state.last = r
    output = "\n".join(f'{x["Hop"]}: {x["Action"]} · reward {x["Reward"]} · IDS {x["IDS pkts"]} pkts · {x["Event"]}' for x in r["rows"])
    st.session_state.history.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"),
        "Agent": r["name"], "Path": " → ".join(NODES[n]["name"] for n in r["path"]),
        "Hops": len(r["rows"]), "Reward": r["reward"], "IDS alerts": r["alerts"],
        "Honeypot hits": r["traps"], "Captured": "Yes" if r["success"] else "No",
        "Firewall block": r["blocked"] or "None", "Output": r["details"] + "\n" + output})


# Dashboard
with st.sidebar:
    st.header("⚙️ Reward weights")
    weights = {key: st.slider(label, 0.0, 3.0, 1.0, 0.1) for key, label in
               [("w_speed", "Speed"), ("w_stealth", "Stealth"), ("w_honeypot", "Honeypot aversion")]}
st.session_state.setdefault("last", None)
st.session_state.setdefault("history", [])
if st.session_state.last and "reward" not in st.session_state.last:
    st.session_state.last = None  # Reset the old result format after upgrading.
st.title("🛡️ Cyber Network Simulator")
st.caption("Live Docker lab · Agent routes · Packet flow and defense events")
mtd = read_mtd()
status, change, refresh = st.columns([4, 2, 1])
if mtd["active"]:
    status.info(f'Firewall blocks **{mtd["name"]}** ({mtd["ip"]}).' + (" Held during agent run." if mtd["paused"] else ""))
else:
    status.warning("Firewall control is off. Start mtd_controller.py in play_gateway.")
if change.button("🔀 Change blocked path", disabled=not mtd["active"] or mtd["paused"], width="stretch"):
    try:
        change_block()
        st.session_state.last = None
        st.rerun()
    except (RuntimeError, OSError) as error:
        st.error(str(error))
if refresh.button("🔄 Refresh", width="stretch"):
    st.rerun()

last = st.session_state.last
flow = st.empty()
left, right = st.columns([1.1, 1])
with left:
    st.subheader("Network topology · " + ("latest run" if last else "live"))
    current = mtd["name"] if mtd["active"] else None
    blocked = last["blocked"] if last else current
    st.graphviz_chart(topology(last["path"] if last else (), BLOCK_NODE.get(blocked)), width="stretch")
    if last and blocked != current:
        st.caption(f"Latest run block: {blocked or 'none'} · Current block: {current or 'none'}")
with right:
    st.subheader("Choose an agent")
    for name in AGENTS:
        if st.button(name, width="stretch"):
            try:
                with st.spinner(f"Running {name} in the local Docker lab…"):
                    save_result(execute(name, weights, flow))
                st.rerun()
            except (RuntimeError, OSError) as error:
                st.error(str(error))
    st.caption("Runs send real packets through the local Docker lab.")

if last:
    rows = last["rows"]
    show_flow(flow, last["path"], last["name"], len(rows) - 1, rows[-1] if rows else None, last["success"], final=True)
    st.divider()
    st.subheader(f'Result · {last["name"]}')
    if last["name"] == "Learning agent":
        st.caption(f'Firewall at run: {last["blocked"] or "none"} · Agent learns a route for each block.')
    metrics = [("Hops", len(rows)), ("Reward", last["reward"]), ("IDS alerts", last["alerts"]),
               ("Honeypot hits", last["traps"]), ("Captured", "✅" if last["success"] else "❌")]
    for col, (label, value) in zip(st.columns(len(metrics)), metrics):
        col.metric(label, value)
    st.caption(last["details"])
    st.subheader("Hop-by-hop results")
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
        if rows[-1]["Blocked"]:
            st.warning("Firewall blocked the route.")
    else:
        st.info("The selected route contained no packet hops.")
else:
    flow.caption("Run an agent to watch packets travel across its route.")

st.divider()
st.subheader("Run history")
if st.session_state.history:
    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
else:
    st.caption("Agent runs will appear here.")
