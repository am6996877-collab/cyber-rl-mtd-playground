"""
Live RL Dashboard for the Autonomous Cyber-Network Penetration project.
Runs inside its own container on the attacker subnet and drives the real
Docker network through real_cyber_env.py + solvers.py.

Also shows the live firewall state and a learning agent that accounts for it.
"""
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

st.markdown(
    """
    <style>
    .block-container { max-width: 1800px; padding-top: 1.8rem; padding-bottom: 3rem; }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 0.8rem 1rem;
        border-radius: 0.8rem;
    }
    .packet-flow {
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 0.9rem;
        padding: 1rem 1.1rem;
        margin: 0.6rem 0 1rem;
        background: #0b1220;
        color: #f8fafc;
    }
    .packet-flow-heading { display: flex; justify-content: space-between; gap: 1rem; color: #f8fafc; }
    .packet-flow-title { font-weight: 700; font-size: 1.15rem; }
    .packet-flow-step { color: #cbd5e1; font-size: 1rem; }
    .packet-flow-track { display: flex; align-items: center; overflow-x: auto; padding: 1.3rem 0.2rem; }
    .packet-flow-node {
        display: flex; flex-direction: column; align-items: center; gap: 0.3rem;
        min-width: 7rem; color: #e2e8f0; font-size: 1rem; white-space: nowrap;
    }
    .packet-flow-node-name { font-weight: 700; font-size: 1.05rem; }
    .packet-flow-node-ip { color: #cbd5e1; font-size: 0.85rem; }
    .packet-flow-dot {
        width: 0.8rem; height: 0.8rem; border-radius: 50%;
        background: var(--node-color); box-shadow: 0 0 0 4px rgba(148, 163, 184, 0.12);
    }
    .packet-flow-node.passed { color: #e2e8f0; }
    .packet-flow-node.blocked { color: #fecaca; }
    .packet-flow-node.blocked .packet-flow-dot { background: #ef4444 !important; }
    .packet-flow-node.current .packet-flow-dot { box-shadow: 0 0 0 5px rgba(56, 189, 248, 0.2); }
    .packet-flow-node.next .packet-flow-dot { box-shadow: 0 0 0 5px rgba(250, 204, 21, 0.18); }
    .packet-flow-edge {
        height: 3px; flex: 1; min-width: 2rem; position: relative;
        background: rgba(148, 163, 184, 0.25); border-radius: 4px;
    }
    .packet-flow-edge.passed { background: #34d399; }
    .packet-flow-edge.blocked { background: #ef4444; }
    .packet-flow-edge.active { background: rgba(56, 189, 248, 0.35); }
    .packet-flow-edge.active::after {
        content: ""; position: absolute; top: -5px; left: 0;
        width: 13px; height: 13px; border-radius: 50%; background: #38bdf8;
        box-shadow: 0 0 14px #38bdf8;
        animation: packet-travel 1.15s ease-in-out infinite alternate;
    }
    @keyframes packet-travel { to { left: calc(100% - 13px); } }
    .packet-flow-details { display: flex; flex-wrap: wrap; gap: 0.5rem 1.2rem; color: #f1f5f9; font-size: 1rem; }
    .packet-flow-event { margin-top: 0.65rem; color: #cbd5e1; font-size: 0.95rem; }
    @media (prefers-reduced-motion: reduce) {
        .packet-flow-edge.active::after { animation: none; left: calc(100% - 13px); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MTD_STATE_FILE = "/logs/snort/mtd_state.json"
MTD_PAUSE_FILE = "/logs/snort/mtd_pause"
MTD_CHANGE_FILE = "/logs/snort/mtd_change.json"

NODE_STYLE = {
    "start":    {"color": "#3B82F6"},
    "gateway":  {"color": "#9CA3AF"},
    "host":     {"color": "#22C55E"},
    "honeypot": {"color": "#EF4444"},
    "target":   {"color": "#F59E0B"},
}


def read_mtd():
    """Read the current MTD state written by mtd_controller.py."""
    try:
        with open(MTD_STATE_FILE) as f:
            d = json.load(f)
        age = time.time() - d.get("ts", 0)
        active = age < 60
        return {
            "active": active,
            "name": d.get("blocked_name"),
            "ip": d.get("blocked_ip"),
            "paused": d.get("paused", False),
            "pause_id": d.get("pause_id"),
            "change_id": d.get("change_id"),
        }
    except (OSError, ValueError):
        return {
            "active": False,
            "name": None,
            "ip": None,
            "paused": False,
            "pause_id": None,
            "change_id": None,
        }


def change_firewall_block():
    """Request a manual block change and wait for the gateway to confirm it."""
    state = read_mtd()
    if not state["active"]:
        raise RuntimeError("Start the MTD controller in play_gateway first.")
    if state["paused"]:
        raise RuntimeError("Wait for the current agent run to finish before changing the block.")

    request_id = uuid.uuid4().hex
    temp_path = f"{MTD_CHANGE_FILE}.{request_id}"
    with open(temp_path, "w") as request_file:
        json.dump({"request_id": request_id}, request_file)
    os.replace(temp_path, MTD_CHANGE_FILE)

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = read_mtd()
        if state["active"] and state["change_id"] == request_id:
            return state
        time.sleep(0.1)
    raise RuntimeError(
        "The gateway did not confirm the firewall change. "
        "Check that mtd_controller.py is running in play_gateway."
    )


@contextmanager
def hold_firewall_for_run():
    """Keep the live MTD block unchanged until this agent run finishes."""
    state = read_mtd()
    if not state["active"]:
        yield state
        return

    pause_id = uuid.uuid4().hex
    with open(MTD_PAUSE_FILE, "w") as pause_file:
        pause_file.write(pause_id)

    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = read_mtd()
            if state["active"] and state["paused"] and state["pause_id"] == pause_id:
                yield state
                return
            time.sleep(0.1)
        raise RuntimeError(
            "The MTD controller did not acknowledge the firewall hold. "
            "Restart mtd_controller.py in play_gateway, then try again."
        )
    finally:
        try:
            with open(MTD_PAUSE_FILE) as pause_file:
                requested_pause = pause_file.read().strip()
        except FileNotFoundError:
            requested_pause = None
        if requested_pause == pause_id:
            os.remove(MTD_PAUSE_FILE)
            release_deadline = time.monotonic() + 3
            while time.monotonic() < release_deadline:
                state = read_mtd()
                if not state["paused"] or state["pause_id"] != pause_id:
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError(
                    "The gateway did not release the firewall after the agent run. "
                    "Check that mtd_controller.py is running in play_gateway."
                )


def build_dot(path=None, blocked_node=None):
    """Graphviz DOT for the network: highlight `path`, mark the MTD-blocked node."""
    path = path or []
    path_edges = set(zip(path[:-1], path[1:]))
    lines = [
        "digraph G {",
        "  rankdir=LR;",
        '  bgcolor="transparent";',
        '  node [style="filled,rounded", shape=box, fontname="Helvetica",',
        '        fontcolor="white", penwidth=0, margin=0.22];',
    ]
    for n, meta in NODES.items():
        color = NODE_STYLE[meta["type"]]["color"]
        if n == blocked_node:
            label = f'{meta["name"]}\\n{meta["ip"]}\\n⛔ BLOCKED'
            extra = ', color="#DC2626", penwidth=3, style="filled,rounded,dashed"'
        else:
            label = f'{meta["name"]}\\n{meta["ip"]}'
            extra = ', color="#FFFFFF", penwidth=3' if n in path else ""
        lines.append(f'  {n} [label="{label}", fillcolor="{color}"{extra}];')
    for u, nbrs in GRAPH.items():
        for v in nbrs:
            if v == blocked_node:
                lines.append(f'  {u} -> {v} [color="#DC2626", penwidth=2.0, style=dashed];')
            elif (u, v) in path_edges:
                lines.append(f'  {u} -> {v} [color="#FACC15", penwidth=3.0];')
            else:
                lines.append(f'  {u} -> {v} [color="#4B5563", penwidth=1.0];')
    lines.append("}")
    return "\n".join(lines)


def run_live(path, weights, on_hop=None):
    """Execute a planned path as real packets, collecting per-hop detail."""
    env = RealCyberEnv(**weights)
    env.reset()
    rows, total = [], 0.0
    ids_alerts = honeypot_hits = 0
    success = False
    for u, v in zip(path[:-1], path[1:]):
        action = EDGE_TO_ACTION[(u, v)]
        _, reward, terminated, _, info = env.step(action)
        total += reward
        ids_alerts += int(info["ids_triggered"])
        honeypot_hits += int(info["honeypot_hit"])
        success = success or terminated
        rows.append({
            "Hop": f'{NODES[u]["name"]} → {NODES[v]["name"]}',
            "Action": info["action"],
            "Reward": reward,
            "IDS pkts": info["ids_packets"],
            "IDS": "🚨" if info["ids_triggered"] else "—",
            "Blocked": info["blocked"],
            "Event": info["event"],
        })
        if on_hop:
            on_hop(path, len(rows) - 1, info)
        if info["blocked"]:
            break
    summary = {
        "hops": len(rows),
        "total_reward": round(total, 2),
        "ids_alerts": ids_alerts,
        "honeypot_hits": honeypot_hits,
        "success": success,
    }
    return rows, summary


def render_packet_flow(container, path, hop_index, algorithm, info, complete=False, failed=False):
    """Render the selected route and animate the packet during each live hop."""
    if not path:
        return

    nodes = []
    for index, node in enumerate(path):
        state = "passed" if complete or index <= hop_index else ""
        if not complete and index == hop_index:
            state = "current"
        elif not complete and index == hop_index + 1:
            state = "blocked" if failed else "next"
        meta = NODES[node]
        nodes.append(
            f'<div class="packet-flow-node {state}">'
            f'<span class="packet-flow-dot" style="--node-color:{NODE_STYLE[meta["type"]]["color"]}"></span>'
            f'<span class="packet-flow-node-name">{html.escape(meta["name"])}</span>'
            f'<span class="packet-flow-node-ip">{html.escape(meta["ip"])}</span>'
            "</div>"
        )
        if index < len(path) - 1:
            edge_state = "passed" if complete or index < hop_index else ""
            if not complete and index == hop_index:
                edge_state = "blocked" if failed else "active"
            nodes.append(f'<span class="packet-flow-edge {edge_state}"></span>')

    step = "Route complete" if complete else f"Packet {hop_index + 1} of {len(path) - 1}"
    ids_status = (
        f'🚨 IDS alert · {info["ids_packets"]} packets'
        if info["ids_triggered"]
        else f'✓ {info["ids_packets"]} packets observed'
    )
    container.markdown(
        f'<div class="packet-flow">'
        f'<div class="packet-flow-heading"><span class="packet-flow-title">📡 '
        f'{html.escape(algorithm)} packet flow</span><span class="packet-flow-step">'
        f'{step}</span></div>'
        f'<div class="packet-flow-track">{"".join(nodes)}</div>'
        f'<div class="packet-flow-details"><span>Action: <b>{html.escape(info["action"])}</b></span>'
        f'<span>{ids_status}</span></div>'
        f'<div class="packet-flow-event">{html.escape(info["event"])}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def run_with_animation(path, weights, container, algorithm):
    """Run a route while showing each real packet hop in the dashboard."""
    latest = {}

    def show_hop(route, hop_index, info):
        latest["info"] = info
        render_packet_flow(container, route, hop_index, algorithm, info)
        time.sleep(0.7)

    rows, summary = run_live(path, weights, on_hop=show_hop)
    if latest:
        render_packet_flow(
            container,
            path,
            len(rows) - 1,
            algorithm,
            latest["info"],
            complete=summary["success"],
            failed=latest["info"]["blocked"],
        )
    return rows, summary


def add_history_entry(agent, path, rows, summary, details=None, blocked_at_run=None):
    """Keep a readable summary and hop output for each run in this session."""
    hop_output = "\n".join(
        f'{row["Hop"]}: {row["Action"]} · reward {row["Reward"]} · '
        f'IDS {row["IDS pkts"]} pkts · {row["Event"]}'
        for row in rows
    )
    if details:
        hop_output = f"{details}\n{hop_output}"

    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Agent": agent,
        "Path": " → ".join(NODES[node]["name"] for node in path),
        "Hops": summary["hops"],
        "Reward": summary["total_reward"],
        "IDS alerts": summary["ids_alerts"],
        "Honeypot hits": summary["honeypot_hits"],
        "Captured": "Yes" if summary["success"] else "No",
        "Firewall block": blocked_at_run or "None",
        "Output": hop_output,
    })


# ------------------------------- Sidebar -------------------------------
with st.sidebar:
    st.header("⚙️ Reward weights")
    w_speed = st.slider("Speed  (w₁)", 0.0, 3.0, 1.0, 0.1,
                        help="Higher → agent cares more about short/fast paths")
    w_stealth = st.slider("Stealth  (w₂)", 0.0, 3.0, 1.0, 0.1,
                          help="Higher → agent avoids tripping the IDS")
    w_honeypot = st.slider("Honeypot aversion  (w₃)", 0.0, 3.0, 1.0, 0.1,
                           help="Higher → agent avoids the honeypot trap")

weights = dict(w_speed=w_speed, w_stealth=w_stealth, w_honeypot=w_honeypot)

# ------------------------------- Header --------------------------------
st.title("🛡️ Cyber Network Simulator")
st.caption("Live Docker lab · Agent routes · Packet flow and defense events")

if "last" not in st.session_state:
    st.session_state.last = None
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------------- MTD status ----------------------------
mtd = read_mtd()
mtd_node = BLOCK_NODE.get(mtd["name"]) if mtd["active"] else None
last = st.session_state.last
graph_blocked = BLOCK_NODE.get(last["blocked_at_run"]) if last else mtd_node

mcol, ccol, rcol = st.columns([4, 1.5, 1])
with ccol:
    if st.button(
        "🔀 Change blocked path",
        width="stretch",
        disabled=not mtd["active"] or mtd["paused"],
    ):
        try:
            changed_state = change_firewall_block()
        except RuntimeError as error:
            st.error(str(error))
        else:
            st.session_state.last = None
            mtd = changed_state
            mtd_node = BLOCK_NODE.get(mtd["name"])
            last = None
            graph_blocked = mtd_node
            st.success(f"Firewall now blocks {changed_state['name']}.")
with mcol:
    if mtd["active"]:
        st.info(f"🛡️ Firewall is blocking the route to "
                f"**{mtd['name']}** ({mtd['ip']}).")
        if mtd["paused"]:
            st.info("Firewall block is held steady while the agent runs.")
    else:
        st.warning("Firewall control is off. Start `mtd_controller.py` in the gateway container.")
with rcol:
    if st.button("🔄 Refresh", width="stretch"):
        st.rerun()

# ------------------------------- Layout --------------------------------
packet_flow = st.empty()
if not st.session_state.last:
    packet_flow.caption("Run an agent to watch packets travel across its chosen route.")

left, right = st.columns([1.1, 1])

with left:
    st.subheader(
        "Network topology · latest run" if last else "Network topology · live"
    )
    highlight = st.session_state.last["path"] if st.session_state.last else None
    st.graphviz_chart(build_dot(highlight, blocked_node=graph_blocked), width="stretch")
    if last and last["blocked_at_run"] != (mtd["name"] if mtd["active"] else None):
        st.caption(
            f"Topology shows the firewall block at the latest run "
            f"({last['blocked_at_run'] or 'none'}); current block is "
            f"{mtd['name'] if mtd['active'] else 'none'}. "
            "Refresh an agent run to update the topology."
        )

with right:
    st.subheader("Choose an agent")
    c1, c2 = st.columns(2)
    run_bfs = c1.button("🔎 BFS", width="stretch")
    run_astar = c2.button("🧠 A*", width="stretch")
    run_learning = st.button("🧠 Learning agent", width="stretch")
    st.caption("Runs send real packets through the local Docker lab.")

    if run_bfs or run_astar:
        try:
            with st.spinner("Sending real packets across the network…"):
                with hold_firewall_for_run() as run_state:
                    if run_bfs:
                        plan, name = bfs_solver(), "BFS"
                    else:
                        plan, name = astar_solver(**weights), "Risk-Aware A*"
                    rows, summ = run_with_animation(plan["path"], weights, packet_flow, name)
                    blocked_at_run = run_state["name"] if run_state["active"] else None
                    st.session_state.last = {
                        "mode": "single", "name": name, "path": plan["path"],
                        "plan": plan, "rows": rows, "summary": summ,
                        "blocked_at_run": blocked_at_run,
                    }
                    add_history_entry(
                        name,
                        plan["path"],
                        rows,
                        summ,
                        f'Explored {plan["explored"]} states · search {plan["runtime_ms"]:.3f} ms',
                        blocked_at_run=blocked_at_run,
                    )
        except RuntimeError as error:
            st.error(str(error))
        else:
            st.rerun()

    if run_learning:
        try:
            with st.spinner("Training the learning agent using the current firewall state…"):
                with hold_firewall_for_run() as run_state:
                    blocked = run_state["name"] if run_state["active"] else None
                    Q = mtd_train(**weights)
                    plan_path, _ = greedy_plan(Q, blocked)
                    rows, summ = run_with_animation(
                        plan_path, weights, packet_flow, "Learning agent"
                    )
                    st.session_state.last = {
                        "mode": "learning", "name": "Learning agent",
                        "path": plan_path, "blocked": blocked, "rows": rows,
                        "summary": summ, "blocked_at_run": blocked,
                    }
                    add_history_entry(
                        "Learning agent",
                        plan_path,
                        rows,
                        summ,
                        f"Firewall block at run: {blocked or 'none'}",
                        blocked_at_run=blocked,
                    )
        except RuntimeError as error:
            st.error(str(error))
        else:
            st.rerun()
# ------------------------------- Results -------------------------------
last = st.session_state.last
graph_blocked = (
    BLOCK_NODE.get(last["blocked_at_run"]) if last else mtd_node
)
if last:
    last_row = last["rows"][-1]
    render_packet_flow(
        packet_flow,
        last["path"],
        len(last["rows"]) - 1,
        last.get("name", "Learning agent"),
        {
            "action": last_row["Action"],
            "ids_packets": last_row["IDS pkts"],
            "ids_triggered": last_row["IDS"] != "—",
            "event": last_row["Event"],
        },
        complete=last["summary"]["success"],
        failed=last_row["Blocked"],
    )
    st.divider()
    if last["mode"] == "single":
        st.subheader(f"Result · {last['name']}")
        s = last["summary"]
        m = st.columns(4)
        m[0].metric("Hops", s["hops"])
        m[1].metric("Total reward", s["total_reward"])
        m[2].metric("IDS alerts", s["ids_alerts"])
        m[3].metric("Captured", "✅" if s["success"] else "❌")
        st.subheader("Hop-by-hop results")
        st.dataframe(last["rows"], width="stretch", hide_index=True)
        if not s["success"] and last_row["Blocked"]:
            st.warning("The firewall blocked this route. The agent stopped at the blocked hop.")

    elif last["mode"] == "learning":
        st.subheader("🧠 Learning agent")
        b = last["blocked"]
        st.markdown(f"Firewall was blocking **{b or 'nothing'}** → the agent chose: "
                    + " → ".join(NODES[n]["name"] for n in last["path"]))
        s = last["summary"]
        m = st.columns(4)
        m[0].metric("Hops", s["hops"])
        m[1].metric("Total reward", s["total_reward"])
        m[2].metric("IDS alerts", s["ids_alerts"])
        m[3].metric("Captured", "✅" if s["success"] else "❌")
        st.subheader("Hop-by-hop results")
        st.dataframe(last["rows"], width="stretch", hide_index=True)
        if not s["success"] and last_row["Blocked"]:
            st.warning("The firewall blocked this route. The agent stopped at the blocked hop.")
        st.info("This agent learns which route to take for each firewall block.")

else:
    st.info("Pick an agent above and press a button to send it across the live network.")

st.divider()
st.subheader("Run history")
if st.session_state.history:
    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
else:
    st.caption("Agent runs will appear here with their route, metrics, and hop-by-hop output.")
