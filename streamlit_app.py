from __future__ import annotations

import base64

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');

          html, body, [class*="css"]  {
            font-family: 'Manrope', sans-serif;
          }

          .stApp {
            background:
              radial-gradient(circle at 0% 0%, #fff3d6 0%, rgba(255,243,214,0.45) 35%, rgba(255,243,214,0) 70%),
              radial-gradient(circle at 100% 100%, #e6f5ff 0%, rgba(230,245,255,0.45) 35%, rgba(230,245,255,0) 70%),
              linear-gradient(160deg, #fdfdfd 0%, #f7fafc 100%);
          }

          .hero-card {
            padding: 1rem 1.2rem;
            border-radius: 16px;
            border: 1px solid #dbe7f3;
            background: linear-gradient(135deg, #ffffff 0%, #f7fbff 100%);
            box-shadow: 0 10px 30px rgba(20, 40, 70, 0.08);
            margin-bottom: 0.9rem;
          }

          .hero-title {
            font-size: 1.7rem;
            font-weight: 800;
            color: #183a59;
            margin-bottom: 0.2rem;
          }

          .hero-subtitle {
            font-size: 0.95rem;
            color: #43617d;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _error_message(exc: requests.RequestException) -> str:
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and payload.get("detail"):
            return str(payload["detail"])
        if response.text:
            return response.text
    return str(exc)


def _create_session(uploaded_file) -> dict:
    # Create a backend session from uploaded CSV
    files = {
        "dataset": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "text/csv",
        )
    }
    response = requests.post(f"{API_URL}/sessions/upload", files=files, timeout=120)
    response.raise_for_status()
    return response.json()


def _ask_question(session_id: str, question: str) -> tuple[str, str | None, list[bytes], str]:
    # Send question to backend and decode returned figure images
    response = requests.post(
        f"{API_URL}/sessions/{session_id}/ask",
        json={"question": question},
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    images = [base64.b64decode(value) for value in payload.get("figures_base64", [])]
    return (
        payload.get("answer", ""),
        payload.get("table_markdown"),
        images,
        payload.get("stdout", ""),
    )


def _close_session(session_id: str) -> None:
    requests.delete(f"{API_URL}/sessions/{session_id}", timeout=30)


def main() -> None:
    st.set_page_config(page_title="CSV Analyst", page_icon=":bar_chart:", layout="wide")
    _inject_styles()
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-title">CSV Analyst Studio</div>
          <div class="hero-subtitle">Upload one CSV and ask follow-up business questions with charts and tables.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "dataset_name" not in st.session_state:
        st.session_state.dataset_name = ""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "row_count" not in st.session_state:
        st.session_state.row_count = 0
    if "column_count" not in st.session_state:
        st.session_state.column_count = 0
    if "encoding_used" not in st.session_state:
        st.session_state.encoding_used = ""

    with st.container(border=True):
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Start Analysis", use_container_width=True):
            if uploaded_file is None:
                st.error("Please upload a CSV first.")
            else:
                try:
                    with st.status("Creating session...", expanded=True) as status:
                        status.write("Uploading CSV to backend")
                        payload = _create_session(uploaded_file)
                        status.write("Building retriever and preparing analysis context")
                        status.update(label="Session ready", state="complete")
                    st.session_state.session_id = payload["session_id"]
                    st.session_state.dataset_name = payload["dataset_name"]
                    st.session_state.row_count = payload["row_count"]
                    st.session_state.column_count = payload["column_count"]
                    st.session_state.encoding_used = payload.get("encoding_used", "unknown")
                    st.session_state.messages = []
                    st.success(
                        "Session ready for "
                        f"{payload['dataset_name']} "
                        f"({payload['row_count']} rows, {payload['column_count']} columns)"
                    )
                except requests.RequestException as exc:
                    st.error(_error_message(exc))

    with col2:
        if st.button("Reset Session", use_container_width=True):
            if st.session_state.session_id:
                _close_session(st.session_state.session_id)
            st.session_state.session_id = None
            st.session_state.dataset_name = ""
            st.session_state.row_count = 0
            st.session_state.column_count = 0
            st.session_state.encoding_used = ""
            st.session_state.messages = []
            st.rerun()

    if st.session_state.session_id:
        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset", st.session_state.dataset_name)
        c2.metric("Rows x Columns", f"{st.session_state.row_count} x {st.session_state.column_count}")
        c3.metric("Encoding", st.session_state.encoding_used or "unknown")
    else:
        st.warning("No active session yet.")

    # Render chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            table_markdown = message.get("table_markdown")
            if table_markdown:
                st.markdown(table_markdown)
            stdout = message.get("stdout", "")
            if stdout:
                with st.expander("Execution log"):
                    st.code(stdout)
            for image in message.get("images", []):
                st.image(image, use_container_width=True)

    # Ask follow-up questions on active session
    question = st.chat_input("Ask a question about your CSV")
    if question and st.session_state.session_id:
        st.session_state.messages.append({"role": "user", "content": question})
        try:
            with st.spinner("Running analysis and generating visuals..."):
                answer, table_markdown, images, stdout = _ask_question(st.session_state.session_id, question)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "table_markdown": table_markdown,
                    "stdout": stdout,
                    "images": images,
                }
            )
        except requests.RequestException as exc:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"Request failed: {_error_message(exc)}",
                    "table_markdown": None,
                    "stdout": "",
                    "images": [],
                }
            )
        st.rerun()
    elif question:
        st.warning("Start analysis first by uploading a CSV.")


if __name__ == "__main__":
    main()
