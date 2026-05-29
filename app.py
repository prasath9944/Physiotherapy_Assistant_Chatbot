"""
app.py
------
Streamlit front-end for the Physiotherapy Assistant FastAPI backend.

Features:
  • Multiple named chat sessions (sidebar)
  • Auto-detects image requests in the user's message → sets generate_image=True
  • Renders structured JSON responses: answer, exercises, red-flags, citations
  • Displays generated diagrams inline
  • Clean, modern UI with custom CSS

Run:
    streamlit run app.py
  (make sure `uvicorn main:app --port 8000` is already running)
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Optional

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE = "http://localhost:8000"
CHAT_ENDPOINT = f"{API_BASE}/chat"
IMAGE_ENDPOINT = f"{API_BASE}/chat/image"
HISTORY_ENDPOINT = f"{API_BASE}/sessions/{{session_id}}/history"
DELETE_ENDPOINT = f"{API_BASE}/sessions/{{session_id}}"

# Keywords that trigger automatic image generation
IMAGE_KEYWORDS = re.compile(
    r"\b(show|draw|diagram|image|picture|illustrat|visual|sketch|figure|"
    r"demonstrate|exercise diagram|posture diagram)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Page config & global CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PhysioBot",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        background: #334155;
        border: 1px solid #475569;
        border-radius: 8px;
        color: #e2e8f0 !important;
        width: 100%;
        text-align: left;
        padding: 0.5rem 0.75rem;
        transition: background 0.2s;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #475569;
        border-color: #64748b;
    }
    .active-session > button {
        background: #1d4ed8 !important;
        border-color: #3b82f6 !important;
        color: white !important;
    }

    /* ── Main header ── */
    .app-header {
        background: linear-gradient(135deg, #1d4ed8 0%, #7c3aed 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .app-header h1 {
        color: white !important;
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .app-header p {
        color: #bfdbfe !important;
        margin: 0;
        font-size: 0.9rem;
    }

    /* ── Chat bubbles ── */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        padding-bottom: 1rem;
    }
    .bubble-user {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        color: white;
        border-radius: 18px 18px 4px 18px;
        padding: 0.75rem 1.1rem;
        max-width: 72%;
        align-self: flex-end;
        box-shadow: 0 2px 8px rgba(37,99,235,0.25);
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .bubble-ai {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 18px 18px 18px 4px;
        padding: 0.75rem 1.1rem;
        max-width: 82%;
        align-self: flex-start;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        font-size: 0.95rem;
        line-height: 1.5;
        color: #1e293b;
    }
    .bubble-role {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
        opacity: 0.65;
    }

    /* ── Cards ── */
    .card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-top: 0.5rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }
    .card-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.5rem;
    }
    .red-flag-badge {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-radius: 8px;
        padding: 0.4rem 0.7rem;
        color: #b91c1c;
        font-size: 0.85rem;
        margin-bottom: 0.3rem;
    }
    .exercise-card {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    .exercise-name {
        font-weight: 700;
        color: #15803d;
        font-size: 0.95rem;
    }
    .citation-tag {
        display: inline-block;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 0.2rem 0.55rem;
        font-size: 0.78rem;
        color: #1d4ed8;
        margin: 0.15rem 0.15rem 0.15rem 0;
    }
    .clarify-item {
        background: #fefce8;
        border: 1px solid #fde68a;
        border-radius: 8px;
        padding: 0.4rem 0.7rem;
        color: #92400e;
        font-size: 0.85rem;
        margin-bottom: 0.3rem;
    }

    /* ── Input area ── */
    .stTextInput > div > div > input {
        border-radius: 12px !important;
        border: 1.5px solid #cbd5e1 !important;
        font-size: 0.95rem !important;
        padding: 0.65rem 1rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
        border: none !important;
        border-radius: 10px !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 0.65rem 1.5rem !important;
        transition: opacity 0.2s !important;
    }
    .stButton > button[kind="primary"]:hover {
        opacity: 0.88 !important;
    }

    /* ── Divider ── */
    hr { border-color: #e2e8f0; margin: 0.75rem 0; }

    /* hide default Streamlit menu */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def init_state() -> None:
    if "sessions" not in st.session_state:
        # {session_name: session_id}
        st.session_state.sessions: dict[str, str] = {}
    if "active_session" not in st.session_state:
        st.session_state.active_session: Optional[str] = None
    if "messages" not in st.session_state:
        # {session_name: list of message dicts}
        st.session_state.messages: dict[str, list] = {}


def create_session(name: str) -> None:
    sid = str(uuid.uuid4())
    st.session_state.sessions[name] = sid
    st.session_state.messages[name] = []
    st.session_state.active_session = name


def switch_session(name: str) -> None:
    st.session_state.active_session = name


def delete_session(name: str) -> None:
    sid = st.session_state.sessions.get(name)
    if sid:
        try:
            requests.delete(DELETE_ENDPOINT.format(session_id=sid), timeout=5)
        except Exception:
            pass
    st.session_state.sessions.pop(name, None)
    st.session_state.messages.pop(name, None)
    if st.session_state.active_session == name:
        remaining = list(st.session_state.sessions.keys())
        st.session_state.active_session = remaining[0] if remaining else None


def wants_image(text: str) -> bool:
    return bool(IMAGE_KEYWORDS.search(text))


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def call_chat(session_id: str, message: str, generate_image: bool) -> dict:
    payload = {
        "session_id": session_id,
        "message": message,
        "generate_image": generate_image,
    }
    resp = requests.post(CHAT_ENDPOINT, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


def call_generate_image(session_id: str, prompt: Optional[str] = None) -> dict:
    payload: dict = {"session_id": session_id}
    if prompt:
        payload["prompt"] = prompt
    resp = requests.post(IMAGE_ENDPOINT, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------

def render_ai_response(data: dict, image_path: Optional[str] = None) -> None:
    """Render the structured JSON response from the API."""

    # Main answer
    st.markdown(data.get("answer", "*(no answer)*"))

    # Red flags
    red_flags = data.get("red_flags") or []
    if red_flags:
        st.markdown('<div class="card-title" style="color:#b91c1c">🚨 Red Flags</div>', unsafe_allow_html=True)
        for rf in red_flags:
            st.markdown(f'<div class="red-flag-badge">⚠️ {rf}</div>', unsafe_allow_html=True)

    # Clarifying questions
    cqs = data.get("clarifying_questions") or []
    if cqs:
        st.markdown('<div class="card-title" style="color:#92400e;margin-top:0.5rem">❓ Clarifying Questions</div>', unsafe_allow_html=True)
        for cq in cqs:
            st.markdown(f'<div class="clarify-item">• {cq}</div>', unsafe_allow_html=True)

    # Home exercises
    exercises = data.get("home_exercises") or []
    if exercises:
        st.markdown('<div class="card-title" style="color:#15803d;margin-top:0.5rem">🏃 Home Exercises</div>', unsafe_allow_html=True)
        for ex in exercises:
            name = ex.get("name", "Exercise")
            steps = ex.get("steps") or []
            dosage = ex.get("dosage", "")
            avoid_if = ex.get("avoid_if") or []
            html = f'<div class="exercise-card"><div class="exercise-name">{name}</div>'
            if dosage:
                html += f'<div style="font-size:0.82rem;color:#166534;margin:0.2rem 0">⏱ {dosage}</div>'
            if steps:
                html += "<ol style='margin:0.3rem 0 0.3rem 1.2rem;padding:0;font-size:0.88rem'>"
                for s in steps:
                    html += f"<li>{s}</li>"
                html += "</ol>"
            if avoid_if:
                html += f'<div style="font-size:0.8rem;color:#991b1b;margin-top:0.3rem">🚫 Avoid if: {", ".join(avoid_if)}</div>'
            html += "</div>"
            st.markdown(html, unsafe_allow_html=True)

    # Citations
    citations = data.get("citations") or []
    if citations:
        st.markdown('<div class="card-title" style="color:#1d4ed8;margin-top:0.5rem">📄 Citations</div>', unsafe_allow_html=True)
        tags = "".join(f'<span class="citation-tag">📌 {c}</span>' for c in citations)
        st.markdown(tags, unsafe_allow_html=True)

    # Image
    img_info = data.get("image") or {}
    effective_path = image_path or data.get("image_path")
    if effective_path and Path(effective_path).exists():
        st.image(effective_path, caption=img_info.get("alt_text", "Physiotherapy diagram"), use_container_width=True)
    elif img_info.get("should_generate") and not effective_path:
        st.info("💡 This response has a suggested diagram. Click **Generate Image** below to create it.")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

init_state()

with st.sidebar:
    st.markdown(
        "<div style='font-size:1.3rem;font-weight:700;margin-bottom:0.25rem'>🦴 PhysioBot</div>"
        "<div style='font-size:0.8rem;opacity:0.6;margin-bottom:1.5rem'>Physiotherapy Assistant</div>",
        unsafe_allow_html=True,
    )

    st.markdown("**💬 Chat Sessions**")

    # New session form
    with st.expander("＋ New Session", expanded=not st.session_state.sessions):
        new_name = st.text_input("Session name", placeholder="e.g. Back Pain - John", label_visibility="collapsed")
        if st.button("Create", key="create_btn", type="primary"):
            name = new_name.strip() or f"Session {len(st.session_state.sessions) + 1}"
            if name in st.session_state.sessions:
                st.error("Name already exists.")
            else:
                create_session(name)
                st.rerun()

    st.markdown("---")

    # List sessions
    for sname in list(st.session_state.sessions.keys()):
        is_active = sname == st.session_state.active_session
        col1, col2 = st.columns([5, 1])
        with col1:
            label = f"{'▶ ' if is_active else ''}{sname}"
            css_class = "active-session" if is_active else ""
            st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)
            if st.button(label, key=f"sess_{sname}"):
                switch_session(sname)
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            if st.button("🗑", key=f"del_{sname}", help="Delete session"):
                delete_session(sname)
                st.rerun()

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem;opacity:0.5;text-align:center'>"
        "Powered by GPT-4o · ChromaDB<br>© 2026 PhysioBot"
        "</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

# Header
st.markdown(
    """
    <div class="app-header">
        <div>
            <h1>🦴 Physiotherapy Assistant</h1>
            <p>Ask me about exercises, pain management, posture correction, and more.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

active = st.session_state.active_session

if active is None:
    st.markdown(
        """
        <div style="text-align:center;padding:4rem 2rem;color:#94a3b8">
            <div style="font-size:3rem;margin-bottom:1rem">👈</div>
            <div style="font-size:1.1rem;font-weight:600">Create a session to get started</div>
            <div style="font-size:0.9rem;margin-top:0.5rem">Use the sidebar to create a new chat session</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

session_id = st.session_state.sessions[active]
msgs: list = st.session_state.messages[active]

# Session info bar
col_info, col_clear = st.columns([6, 1])
with col_info:
    st.markdown(
        f"<div style='font-size:0.85rem;color:#64748b;padding:0.25rem 0'>"
        f"<b>Session:</b> {active} &nbsp;|&nbsp; "
        f"<b>ID:</b> <code style='font-size:0.8rem'>{session_id[:16]}…</code> &nbsp;|&nbsp; "
        f"<b>Messages:</b> {len(msgs)}"
        f"</div>",
        unsafe_allow_html=True,
    )
with col_clear:
    if st.button("Clear", help="Clear chat history for this session"):
        try:
            requests.delete(DELETE_ENDPOINT.format(session_id=session_id), timeout=5)
        except Exception:
            pass
        st.session_state.messages[active] = []
        st.rerun()

st.markdown("<hr>", unsafe_allow_html=True)

# ── Chat history display ────────────────────────────────────────────────────

chat_area = st.container()

with chat_area:
    for msg in msgs:
        role = msg["role"]
        if role == "user":
            st.markdown(
                f'<div class="chat-container">'
                f'<div class="bubble-user">'
                f'<div class="bubble-role">You</div>{msg["content"]}'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="chat-container"><div class="bubble-ai">'
                '<div class="bubble-role" style="color:#1d4ed8">🤖 PhysioBot</div>',
                unsafe_allow_html=True,
            )
            render_ai_response(msg["data"], image_path=msg.get("image_path"))

            # "Generate Image" button if image was suggested but not yet generated
            img_info = msg.get("data", {}).get("image", {})
            if img_info.get("should_generate") and not msg.get("image_path"):
                btn_key = f"gen_img_{msg['id']}"
                if st.button("🖼 Generate Image", key=btn_key):
                    with st.spinner("Generating diagram…"):
                        try:
                            img_resp = call_generate_image(
                                session_id, img_info.get("prompt")
                            )
                            msg["image_path"] = img_resp.get("image_path")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Image generation failed: {e}")

            st.markdown("</div></div>", unsafe_allow_html=True)

# ── Input area ──────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    input_col, btn_col = st.columns([7, 1])
    with input_col:
        user_input = st.text_input(
            "Message",
            placeholder="Ask about exercises, pain, posture… or say 'show me a diagram'",
            label_visibility="collapsed",
        )
    with btn_col:
        submitted = st.form_submit_button("Send ➤", type="primary", use_container_width=True)

# Hint row
st.markdown(
    "<div style='font-size:0.78rem;color:#94a3b8;margin-top:0.3rem'>"
    "💡 Tip: Include words like <b>show</b>, <b>diagram</b>, <b>image</b> or <b>illustrate</b> "
    "to automatically generate a visual diagram."
    "</div>",
    unsafe_allow_html=True,
)

# ── Handle submission ────────────────────────────────────────────────────────

if submitted and user_input.strip():
    text = user_input.strip()
    gen_image = wants_image(text)

    # Append user message immediately
    msgs.append({"role": "user", "content": text})

    with st.spinner("PhysioBot is thinking…"):
        try:
            result = call_chat(session_id, text, gen_image)
        except requests.exceptions.ConnectionError:
            st.error(
                "❌ Cannot reach the API server at `localhost:8000`. "
                "Run `uvicorn main:app --reload --port 8000` first."
            )
            msgs.pop()  # remove the user message we just appended
            st.stop()
        except Exception as e:
            st.error(f"API error: {e}")
            msgs.pop()
            st.stop()

    # Append AI message
    msgs.append(
        {
            "role": "ai",
            "id": str(uuid.uuid4()),
            "data": result,
            "image_path": result.get("image_path"),
        }
    )
    st.rerun()
