from __future__ import annotations

import base64
import contextlib
import io
import os
import re
import tempfile
import textwrap
from pathlib import Path
from threading import Lock
from uuid import uuid4

# Force a headless matplotlib backend so plots work on servers without Tcl/Tk.
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

# Load environment variables from .env
load_dotenv()


# Basic runtime settings from environment (no hardcoded keys)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
CSV_ENCODING = os.getenv("CSV_ENCODING", "utf-8").strip()
FALLBACK_ENCODINGS = ("utf-8-sig", "cp1252", "latin1", "iso-8859-1")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


class AskResponse(BaseModel):
    answer: str
    table_markdown: str | None
    figures_base64: list[str]
    stdout: str


class SessionResponse(BaseModel):
    session_id: str
    row_count: int
    column_count: int
    dataset_name: str
    encoding_used: str


class AgentSession:
    # Keep one dataframe + retriever + chat history per uploaded dataset
    def __init__(self, dataset_name: str, df: pd.DataFrame, retriever):
        self.dataset_name = dataset_name
        self.df = df
        self.retriever = retriever
        self.history = ChatMessageHistory()
        self.lock = Lock()


app = FastAPI(title="Data Analyst RAG API", version="2.0.0")
_sessions: dict[str, AgentSession] = {}
_sessions_lock = Lock()


def _build_retriever(df: pd.DataFrame):
    # Convert CSV rows into overlapping text chunks for retrieval
    rows = df.to_csv(index=False).splitlines()
    docs: list[Document] = []
    chunk_size = 80
    overlap = 20
    step = max(1, chunk_size - overlap)

    for start in range(0, len(rows), step):
        chunk = "\n".join(rows[start : start + chunk_size])
        if chunk.strip():
            docs.append(Document(page_content=chunk))

    if not docs:
        docs.append(Document(page_content="Dataset has no rows."))

    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})


def _canonical_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Clean column names and text values so generated analysis code is more reliable
    normalized = df.copy()

    cleaned_columns: list[str] = []
    used: dict[str, int] = {}
    for idx, column in enumerate(normalized.columns):
        raw_name = str(column).replace("\x00", "").strip()
        name = _canonical_text(raw_name)
        if not name:
            name = f"column_{idx + 1}"
        if name[0].isdigit():
            name = f"col_{name}"
        if name in used:
            used[name] += 1
            name = f"{name}_{used[name]}"
        else:
            used[name] = 0
        cleaned_columns.append(name)
    normalized.columns = cleaned_columns

    for column in normalized.select_dtypes(include="object").columns:
        normalized[column] = normalized[column].map(
            lambda value: value.replace("\x00", "").strip() if isinstance(value, str) else value
        )

    return normalized


def _read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    # Try multiple encodings to avoid common CSV decode failures
    tried_errors: list[str] = []
    candidates: list[str] = []

    if CSV_ENCODING:
        candidates.append(CSV_ENCODING)
    for encoding in FALLBACK_ENCODINGS:
        if encoding not in candidates:
            candidates.append(encoding)

    for encoding in candidates:
        try:
            df = pd.read_csv(path, encoding=encoding, on_bad_lines="skip")
            return _normalize_dataframe(df), encoding
        except Exception as exc:  # noqa: BLE001
            tried_errors.append(f"{encoding}: {exc}")

    # Last resort: force-decode bytes and replace invalid characters
    try:
        decoded = path.read_bytes().decode("latin1", errors="replace")
        df = pd.read_csv(io.StringIO(decoded), on_bad_lines="skip")
        return _normalize_dataframe(df), "latin1-replace"
    except Exception as exc:  # noqa: BLE001
        tried_errors.append(f"latin1-replace: {exc}")

    raise ValueError(
        "Could not read CSV with fallback encodings. "
        f"Tried: {', '.join(candidates)}. "
        f"Errors: {' | '.join(tried_errors)}"
    )


def _dataset_context(df: pd.DataFrame, max_rows: int = 5) -> str:
    # Give the model exact schema + a preview to reduce bad column guesses
    dtype_lines = [f"- {name}: {dtype}" for name, dtype in df.dtypes.astype(str).items()]
    sample_markdown = df.head(max_rows).to_markdown(index=False)
    return (
        "Available columns (exact names):\n"
        + ", ".join(df.columns.astype(str).tolist())
        + "\n\nDtypes:\n"
        + "\n".join(dtype_lines)
        + "\n\nSample rows:\n"
        + sample_markdown
    )


def _history_text(history: ChatMessageHistory, max_messages: int = 8) -> str:
    # Keep only the latest conversation turns in prompt context
    messages = history.messages[-max_messages:]
    lines = []
    for message in messages:
        role = "User" if message.type == "human" else "Assistant"
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines) if lines else "No prior messages."


def _format_table(df: pd.DataFrame, max_rows: int = 12) -> str:
    preview = df.copy()
    for col in preview.select_dtypes(include="number").columns:
        preview[col] = preview[col].round(4)
    if len(preview) > max_rows:
        preview = preview.head(max_rows)
    return preview.to_markdown(index=False)


def _extract_python_code(llm_text: str) -> str | None:
    match = re.search(r"```python(.*?)```", llm_text, re.DOTALL)
    if not match:
        return None
    return match.group(1).strip()


def _remove_python_blocks(text: str) -> str:
    return re.sub(r"```[\s\S]*?```", "", text).strip()


def _run_generated_code(code: str, df: pd.DataFrame) -> tuple[str, str | None, list[str]]:
    # Execute model-generated python in a controlled local namespace
    allowed_imports = {"pandas", "numpy", "seaborn", "matplotlib"}
    canonical_to_real = {_canonical_text(col): col for col in df.columns.astype(str)}

    def find_col(name: str) -> str:
        # Resolve user-friendly names like "Order Date" -> "orderdate" / "order_date"
        target = _canonical_text(name)
        if target in canonical_to_real:
            return canonical_to_real[target]

        partial_matches = [real for canon, real in canonical_to_real.items() if target in canon or canon in target]
        if len(partial_matches) == 1:
            return partial_matches[0]
        if len(partial_matches) > 1:
            return partial_matches[0]

        raise KeyError(f"Column '{name}' not found. Available: {list(df.columns)}")

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root not in allowed_imports:
            raise ImportError(f"Import not allowed: {name}")
        return __import__(name, globals, locals, fromlist, level)

    env = {
        "__builtins__": {
            "abs": abs,
            "all": all,
            "any": any,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "print": print,
            "range": range,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "Exception": Exception,
            "KeyError": KeyError,
            "ValueError": ValueError,
            "__import__": _safe_import,
        },
        "__name__": "__main__",
        "pd": pd,
        "np": np,
        "sns": sns,
        "plt": plt,
        "df": df.copy(),
        "find_col": find_col,
    }
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        exec(code, env, env)

    table_markdown = None
    final_table = env.get("final_table")
    if isinstance(final_table, pd.DataFrame):
        table_markdown = _format_table(final_table)

    figures_b64 = []
    for number in plt.get_fignums():
        fig = plt.figure(number)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight")
        buffer.seek(0)
        figures_b64.append(base64.b64encode(buffer.read()).decode("utf-8"))
    plt.close("all")

    return captured.getvalue().strip(), table_markdown, figures_b64


def _repair_code_after_failure(
    *,
    question: str,
    original_code: str,
    error_text: str,
    df: pd.DataFrame,
) -> str | None:
    # One automatic repair pass for schema-related failures
    repair_prompt = textwrap.dedent(
        f"""
        You are fixing Python analysis code that failed.

        Use the exact dataframe columns below and return only corrected code in one python block.
        No prose.
        Do not import libraries.
        The runtime already has: df, pd, np, sns, plt, find_col.

        Question:
        {question}

        Available columns:
        {", ".join(df.columns.astype(str).tolist())}

        Error:
        {error_text}

        Failed code:
        ```python
        {original_code}
        ```
        """
    ).strip()

    llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0, api_key=OPENAI_API_KEY)
    repaired_text = llm.invoke([("system", "Fix only the code."), ("human", repair_prompt)]).content
    return _extract_python_code(repaired_text)


def _ask_agent(session: AgentSession, question: str) -> AskResponse:
    # Retrieve relevant data rows
    docs = session.retriever.invoke(question)
    context_text = "\n\n".join(doc.page_content for doc in docs)

    # Build prompt for code-generating data analyst behavior
    system_prompt = textwrap.dedent(
        """
        You are an expert data analyst with Python execution access.

        Rules:
        - You receive a pandas DataFrame named df.
        - Do not import libraries; pd, np, sns, and plt are already available.
        - If a column name is uncertain, resolve it with find_col("likely name").
        - First inspect df.columns and df.head().
        - Never invent column names.
        - Use only pandas, numpy, seaborn, matplotlib.
        - Choose visualization type by use case:
          * Time trend -> line chart
          * Category comparison/ranking -> bar chart
          * Numeric relationship -> scatter plot
          * Distribution -> histogram (or box plot for outliers)
        - If a final table is relevant, store it in variable: final_table
        - If plotting, call plt.tight_layout().
        - Always explain findings clearly.
        - Return Python code in one block:
          ```python
          # code
          ```
        """
    ).strip()

    user_prompt = textwrap.dedent(
        f"""
        Chat history:
        {_history_text(session.history)}

        Dataset schema:
        {_dataset_context(session.df)}

        Retrieved context:
        {context_text}

        Question:
        {question}
        """
    ).strip()

    llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0, api_key=OPENAI_API_KEY)
    llm_text = llm.invoke([("system", system_prompt), ("human", user_prompt)]).content

    code = _extract_python_code(llm_text)
    answer_text = _remove_python_blocks(llm_text)
    stdout = ""
    table_markdown = None
    figures_b64: list[str] = []

    if code:
        try:
            stdout, table_markdown, figures_b64 = _run_generated_code(code, session.df)
        except Exception as exc:  # noqa: BLE001
            repaired_code = _repair_code_after_failure(
                question=question,
                original_code=code,
                error_text=str(exc),
                df=session.df,
            )
            if repaired_code:
                try:
                    stdout, table_markdown, figures_b64 = _run_generated_code(repaired_code, session.df)
                    answer_text = f"{answer_text}\n\nAuto-repaired code using dataset schema."
                except Exception as second_exc:  # noqa: BLE001
                    answer_text = f"{answer_text}\n\nPython execution failed: {second_exc}"
            else:
                answer_text = f"{answer_text}\n\nPython execution failed: {exc}"

    # Save conversation for follow-up questions
    session.history.add_user_message(question)
    session.history.add_ai_message(answer_text)

    return AskResponse(
        answer=answer_text,
        table_markdown=table_markdown,
        figures_base64=figures_b64,
        stdout=stdout,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/sessions/upload", response_model=SessionResponse)
async def create_session_from_upload(dataset: UploadFile = File(...)) -> SessionResponse:
    # Upload CSV, load dataframe, create retriever, and open new session
    suffix = Path(dataset.filename or "dataset.csv").suffix or ".csv"
    temp_path = Path(tempfile.gettempdir()) / f"{uuid4().hex}{suffix}"
    temp_path.write_bytes(await dataset.read())

    try:
        df, encoding_used = _read_csv_with_fallback(temp_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc

    retriever = _build_retriever(df)
    session_id = uuid4().hex
    session = AgentSession(dataset_name=dataset.filename or temp_path.name, df=df, retriever=retriever)

    with _sessions_lock:
        _sessions[session_id] = session

    return SessionResponse(
        session_id=session_id,
        row_count=len(df),
        column_count=len(df.columns),
        dataset_name=session.dataset_name,
        encoding_used=encoding_used,
    )


@app.post("/sessions/{session_id}/ask", response_model=AskResponse)
def ask_question(session_id: str, payload: AskRequest) -> AskResponse:
    with _sessions_lock:
        session = _sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    with session.lock:
        try:
            return _ask_agent(session, payload.question)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/sessions/{session_id}", status_code=204)
def close_session(session_id: str) -> None:
    with _sessions_lock:
        if session_id not in _sessions:
            raise HTTPException(status_code=404, detail="Session not found.")
        del _sessions[session_id]
