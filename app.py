"""
Streamlit web app: upload electricity bill -> OCR -> JSON extraction -> chat Q&A.

Run:
    streamlit run app.py

Auditing/monitoring:
    phoenix serve  (then open http://localhost:6006)  -- every OCR/LLM step is traced
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make project-root imports work regardless of how Streamlit was launched.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from config.attributes import ATTRIBUTES, ATTRIBUTE_LIST
from core import qa, store
from core.extractor import extract_with_retry
from core.ocr import run_ocr

st.set_page_config(page_title="Electricity Bill OCR", page_icon="⚡", layout="wide")

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"

MODEL_NAME = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")


# ---------------------------------------------------------------- session init
def _init_session() -> None:
    store.init_db()
    defaults = {
        "bill_json": None,          # last extracted record (dict)
        "ocr_lines": [],
        "chat": [],                 # [(role, text), ...]
        "processing": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


_init_session()


# ---------------------------------------------------------------- pipeline step
def process_bill(uploaded_file) -> None:
    """Upload -> OCR -> LLM extraction -> persist. All updates go to session state."""
    save_path = UPLOAD_DIR / uploaded_file.name
    UPLOAD_DIR.mkdir(exist_ok=True)
    save_path.write_bytes(uploaded_file.getvalue())

    with st.spinner("Running PaddleOCR ..."):
        ocr = run_ocr(save_path)
        st.session_state.ocr_lines = ocr["lines"]

    with st.spinner(f"Extracting attributes with {MODEL_NAME} (local Ollama) ..."):
        bill = extract_with_retry("\n".join(ocr["lines"]))
        record = bill.model_dump()
        st.session_state.bill_json = record
        store.save_bill(uploaded_file.name, record)

    st.session_state.chat.append(("assistant",
                                   f"✅ Extracted bill **{uploaded_file.name}**. "
                                   "Ask me anything about it below."))


# ---------------------------------------------------------------- layout
st.title("⚡ Electricity Bill OCR & Q&A")
st.caption(
    f"Upload a bill image → PaddleOCR → structured JSON ({len(ATTRIBUTE_LIST)} attributes) "
    f"→ natural-language answers via {MODEL_NAME} (local, offline)."
)

with st.sidebar:
    st.header("1️⃣ Upload bill")
    uploaded = st.file_uploader("Bill image (PNG / JPG)", type=["png", "jpg", "jpeg"])
    extract_btn = st.button("Extract attributes", type="primary", disabled=uploaded is None)

    st.header("📜 Bill history")
    bills = store.list_bills()
    if bills:
        for b in bills:
            amount = b.get("grand_total")
            st.write(f"**#{b['id']}** {b['filename']} — "
                     f"{b.get('bill_month') or '—'} · "
                     f"{'Rs ' + format(amount, ',.0f') if amount else '—'} · "
                     f"{b.get('connection_type') or '—'}")
    else:
        st.write("_No bills stored yet_")

    st.header("🔍 Monitoring")
    st.markdown(
        "Every OCR call, prompt, and LLM answer is traced with OpenTelemetry.\n\n"
        "Start the audit UI with:\n\n"
        "```\nphoenix serve   # → http://localhost:6006\n```\n\n"
        f"Ollama model: `{MODEL_NAME}`"
    )

if extract_btn and uploaded is not None:
    try:
        process_bill(uploaded)
    except (RuntimeError, FileNotFoundError) as exc:
        st.error(str(exc))

# ------------------------------------------------------------- extracted JSON
if st.session_state.bill_json:
    st.header("2️⃣ Extracted JSON")
    data = st.session_state.bill_json

    col_a, col_b = st.columns(2)
    with col_a:
        for attr in ATTRIBUTE_LIST[:len(ATTRIBUTE_LIST) // 2]:
            val = data.get(attr.name)
            col_a.metric(attr.label, val if val is not None else "—")
    with col_b:
        for attr in ATTRIBUTE_LIST[len(ATTRIBUTE_LIST) // 2:]:
            val = data.get(attr.name)
            col_b.metric(attr.label, val if val is not None else "—")

    with st.expander("Raw JSON"):
        st.json(data)

    st.download_button(
        "⬇️ Download JSON",
        data=json.dumps(data, indent=2, default=str),
        file_name=f"{data.get('bill_month') or 'bill'}.json",
        mime="application/json",
    )

# ------------------------------------------------------------------ chat pane
st.header("3️⃣ Ask questions about the bill")
history_for_qa = store.list_bills()

for role, text in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(text)

if question := st.chat_input("e.g. How much do I have to pay, and by when?"):
    st.session_state.chat.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking ..."):
            try:
                answer = qa.answer_question(
                    question,
                    st.session_state.bill_json or {},
                    history_for_qa,
                )
            except RuntimeError as exc:
                answer = f"⚠️ {exc}"
            st.markdown(answer)
    st.session_state.chat.append(("assistant", answer))
