import json
import os
import sys
import streamlit as st

# Ensure the project root is in sys.path so src imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.main import run_multi_agent_race_engineer

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Multi-Agent Race Engineer",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --- LOAD CSS ---
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "styles", "theme.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_data
def load_circuits() -> dict:
    db_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data",
        "circuits_db.json",
    )
    if not os.path.exists(db_path):
        return {}
    with open(db_path, "r", encoding="utf-8") as f:
        return json.load(f)


load_css()
circuits_db = load_circuits()

# --- PERSISTENT TELEMETRY & VISIBILITY STATE ---
if "show_telemetry_menu" not in st.session_state:
    st.session_state.show_telemetry_menu = True
if "saved_circuit" not in st.session_state:
    st.session_state.saved_circuit = "Auto (from prompt)"
if "saved_use_lap" not in st.session_state:
    st.session_state.saved_use_lap = False
if "saved_lap" not in st.session_state:
    st.session_state.saved_lap = 10
if "saved_compound" not in st.session_state:
    st.session_state.saved_compound = "Auto (from prompt)"
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "SYSTEM ONLINE. RADIO CHECK. WHAT IS YOUR STATUS?"}
    ]

# --- TOP HEADER & TOP-RIGHT TELEMETRY MENU TOGGLE ---
header_col, toggle_col = st.columns([5, 1.2], vertical_alignment="center")
with header_col:
    st.markdown("<h1 class='glow-title'>MULTI-AGENT RACE ENGINEER</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-title'>Tactical Decision Support System // ACTIVE</p>", unsafe_allow_html=True)
with toggle_col:
    toggle_label = "HIDE TELEMETRY" if st.session_state.show_telemetry_menu else "SHOW TELEMETRY"
    if st.button(toggle_label, key="toggle_telemetry_menu", width="stretch"):
        st.session_state.show_telemetry_menu = not st.session_state.show_telemetry_menu
        st.rerun()

# --- MAIN LAYOUT: CHAT + OPTIONAL RIGHT TELEMETRY SIDE MENU ---
if st.session_state.show_telemetry_menu:
    chat_col, side_col = st.columns([2.6, 1.1], gap="large")
else:
    chat_col = st.container()
    side_col = None

if side_col is not None:
    with side_col:
        with st.container(border=True):
            st.markdown("### Telemetry Input")
            st.caption("Set track, lap, and compound here; add tire age, gaps, flags, or weather in your prompt.")

            circuit_options = ["Auto (from prompt)"] + sorted(
                circuits_db.keys(),
                key=lambda k: circuits_db[k].get("display_name", k),
            )
            if "sb_circuit" not in st.session_state:
                st.session_state["sb_circuit"] = (
                    st.session_state.saved_circuit
                    if st.session_state.saved_circuit in circuit_options
                    else "Auto (from prompt)"
                )

            def _on_circuit_change():
                chosen = st.session_state.get("sb_circuit", "Auto (from prompt)")
                st.session_state.saved_circuit = chosen
                use_lap = chosen != "Auto (from prompt)"
                st.session_state.saved_use_lap = use_lap
                st.session_state["sb_use_lap"] = use_lap
                if chosen in circuits_db:
                    cap = int(circuits_db[chosen].get("total_laps", 70))
                    clamped = min(st.session_state.saved_lap, cap)
                    st.session_state.saved_lap = clamped
                    st.session_state["sb_lap"] = clamped

            selected_circuit_key = st.selectbox(
                "Circuit",
                options=circuit_options,
                key="sb_circuit",
                on_change=_on_circuit_change,
                format_func=lambda k: circuits_db[k].get("display_name", k.title()) if k in circuits_db else k,
            )
            st.session_state.saved_circuit = selected_circuit_key

            circuit_info = circuits_db.get(selected_circuit_key)
            max_laps = int(circuit_info.get("total_laps", 70)) if circuit_info else 78

            if "sb_use_lap" not in st.session_state:
                st.session_state["sb_use_lap"] = st.session_state.saved_use_lap
            use_lap_slider = st.checkbox("Set Lap via Slider", key="sb_use_lap")
            st.session_state.saved_use_lap = use_lap_slider

            if use_lap_slider:
                clamped_lap = max(1, min(st.session_state.saved_lap, max_laps))
                st.session_state["sb_lap"] = clamped_lap
                selected_lap = st.slider(
                    f"Current Lap (1–{max_laps})",
                    min_value=1,
                    max_value=max_laps,
                    key="sb_lap",
                )
                st.session_state.saved_lap = selected_lap

            compound_options = ["Auto (from prompt)", "Soft", "Medium", "Hard", "Intermediate", "Wet"]
            if "sb_compound" not in st.session_state:
                st.session_state["sb_compound"] = (
                    st.session_state.saved_compound
                    if st.session_state.saved_compound in compound_options
                    else "Auto (from prompt)"
                )
            selected_compound = st.selectbox(
                "Tire Compound",
                options=compound_options,
                key="sb_compound",
            )
            st.session_state.saved_compound = selected_compound

            if circuit_info:
                st.divider()
                st.markdown("**Circuit Profile (2022–2023 FastF1)**")
                st.caption(
                    f"- **Race Distance:** {max_laps} laps\n"
                    f"- **Pit Lane Loss:** {circuit_info.get('pit_lane_time_loss')}s\n"
                    f"- **Degradation:** {circuit_info.get('degradation_level')}\n"
                    f"- **Overtaking:** {circuit_info.get('overtaking_difficulty')}\n"
                    f"- **Typical Strategy:** {circuit_info.get('typical_strategy')}"
                )

# Build active telemetry overrides from persisted state (works whether menu is shown or hidden)
telemetry_overrides = {}
active_circuit_info = circuits_db.get(st.session_state.saved_circuit)
if active_circuit_info:
    telemetry_overrides["circuit_name"] = st.session_state.saved_circuit
    telemetry_overrides["total_laps"] = int(active_circuit_info.get("total_laps", 70))
if st.session_state.saved_use_lap:
    max_cap = int(active_circuit_info.get("total_laps", 70)) if active_circuit_info else 78
    telemetry_overrides["lap_number"] = min(st.session_state.saved_lap, max_cap)
if st.session_state.saved_compound != "Auto (from prompt)":
    telemetry_overrides["tire_compound"] = st.session_state.saved_compound

# --- CHAT RENDERING ---
with chat_col:
    for msg in st.session_state.messages:
        role_class = msg["role"]
        with st.chat_message(msg["role"]):
            st.markdown(f"<div class='{role_class}'>{msg['content']}</div>", unsafe_allow_html=True)

# --- INPUT HANDLING ---
if prompt := st.chat_input("Add tire age, gap, track status (e.g. '14 laps on tires, 1.4s behind Leclerc, should we pit?')..."):
    active_tags = []
    if "circuit_name" in telemetry_overrides:
        cname = circuits_db[telemetry_overrides["circuit_name"]].get("display_name", telemetry_overrides["circuit_name"].title())
        active_tags.append(cname)
    if "lap_number" in telemetry_overrides:
        lap_str = f"Lap {telemetry_overrides['lap_number']}"
        if "total_laps" in telemetry_overrides:
            lap_str += f"/{telemetry_overrides['total_laps']}"
        active_tags.append(lap_str)
    if "tire_compound" in telemetry_overrides:
        active_tags.append(f"{telemetry_overrides['tire_compound']} tires")

    display_prompt = f"[{', '.join(active_tags)}] {prompt}" if active_tags else prompt

    st.session_state.messages.append({"role": "user", "content": display_prompt})
    with chat_col:
        with st.chat_message("user"):
            st.markdown(f"<div class='user'>{display_prompt}</div>", unsafe_allow_html=True)

        with st.chat_message("assistant"):
            with st.spinner("CALCULATING TELEMETRY..."):
                try:
                    response = run_multi_agent_race_engineer(
                        prompt,
                        telemetry_overrides=telemetry_overrides or None,
                    )
                    st.markdown(f"<div class='assistant'>{response}</div>", unsafe_allow_html=True)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_msg = f"SYSTEM ERROR: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
