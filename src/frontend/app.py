import sys
import os
import streamlit as st

# Ensure the project root is in sys.path so src imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.main import run_multi_agent_race_engineer

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Multi-Agent Race Engineer",
    page_icon="🏎️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- LOAD CSS ---
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "styles", "theme.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# --- HEADER ---
st.markdown("<h1 class='glow-title'>MULTI-AGENT RACE ENGINEER</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Tactical Decision Support System // ACTIVE</p>", unsafe_allow_html=True)

# --- SESSION STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "SYSTEM ONLINE. RADIO CHECK. WHAT IS YOUR STATUS?"}
    ]

# --- CHAT RENDERING ---
for msg in st.session_state.messages:
    # Use HTML wrapping trick to allow CSS targeting of user vs assistant
    role_class = msg["role"]
    with st.chat_message(msg["role"]):
        st.markdown(f"<div class='{role_class}'>{msg['content']}</div>", unsafe_allow_html=True)

# --- INPUT HANDLING ---
if prompt := st.chat_input("TRANSMIT TO PIT WALL..."):
    # 1. Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(f"<div class='user'>{prompt}</div>", unsafe_allow_html=True)
        
    # 2. Generate response using the multi-agent backend
    with st.chat_message("assistant"):
        with st.spinner("CALCULATING TELEMETRY..."):
            try:
                response = run_multi_agent_race_engineer(prompt)
                st.markdown(f"<div class='assistant'>{response}</div>", unsafe_allow_html=True)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                error_msg = f"SYSTEM ERROR: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
