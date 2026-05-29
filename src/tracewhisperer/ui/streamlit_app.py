from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("TRACEWHISPERER_API_URL", "http://localhost:8000")

st.set_page_config(page_title="TraceWhisperer", page_icon="🧭", layout="wide")
st.title("TraceWhisperer")
st.caption("Ask natural-language debugging questions over LLM pipeline traces.")

with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("API URL", API_URL)
    if st.button("Refresh runs"):
        st.session_state.pop("runs", None)

    try:
        if "runs" not in st.session_state:
            st.session_state.runs = requests.get(f"{api_url}/runs", timeout=5).json()
    except Exception as exc:  # noqa: BLE001 - Streamlit should surface connection failures
        st.error(f"Could not reach API: {exc}")
        st.stop()

    run_ids = [run["run_id"] for run in st.session_state.runs]
    if not run_ids:
        st.info("No runs yet. Load demo data with `make demo`.")
        st.stop()
    run_id = st.selectbox("Trace run", run_ids)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask why this run misbehaved…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("Inspecting trace…", expanded=True) as status:
            response = requests.post(f"{api_url}/ask", json={"run_id": run_id, "question": question}, timeout=60)
            response.raise_for_status()
            report = response.json()["report"]
            status.update(label="Diagnosis complete", state="complete")
        st.markdown(report["answer"])
        with st.expander("Evidence spans"):
            for span in report["evidence"]:
                st.markdown(f"**seq={span['seq']} · {span['event_type']} · {span['component']}**")
                st.code(span["text"][:800])
    st.session_state.messages.append({"role": "assistant", "content": report["answer"]})
