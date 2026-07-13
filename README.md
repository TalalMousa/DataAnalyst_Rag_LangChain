# Data Analyst RAG

A conversational CSV-analysis application built with FastAPI, Streamlit, LangChain, OpenAI embeddings, and FAISS. Users upload a dataset, ask business questions in natural language, and receive explanations, calculated tables, and generated visualizations.

## What the application does

1. Accepts a CSV upload through the Streamlit interface.
2. Normalizes column names and reads common text encodings with fallback handling.
3. Converts CSV rows into overlapping text chunks and indexes them in FAISS.
4. Retrieves relevant chunks for each question.
5. Gives the language model the dataset schema, sample rows, conversation history, and retrieved context.
6. Generates Python analysis code using pandas, NumPy, Seaborn, and Matplotlib.
7. Executes the analysis against the complete DataFrame.
8. Returns a written answer, Markdown table, execution output, and charts.

Retrieval helps the model locate relevant context, while exact calculations run against the complete pandas DataFrame rather than the retrieved text alone.

## Architecture

```text
Streamlit frontend
       |
       | CSV upload and questions
       v
FastAPI backend
       |
       +-- DataFrame normalization and schema context
       +-- OpenAI embeddings + FAISS retrieval
       +-- LangChain chat model and conversation history
       +-- Generated Python analysis
       |
       v
Answers, tables, logs, and charts
```

## Main files

- `main.py`: FastAPI API, CSV loading, session management, retrieval, prompting, code execution, and result formatting.
- `streamlit_app.py`: file upload, session controls, chat interface, tables, charts, and error display.
- `requirements.txt`: runtime dependencies.

## API endpoints

- `GET /health`: backend health check.
- `POST /sessions/upload`: upload a CSV and create an analysis session.
- `POST /sessions/{session_id}/ask`: ask a question about the uploaded dataset.
- `DELETE /sessions/{session_id}`: remove an in-memory session.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Create a `.env` file in the project directory:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
CSV_ENCODING=utf-8
```

The `.env` file is ignored by Git and should never be committed.

## Run the application

Start the FastAPI backend:

```bash
uvicorn main:app --reload
```

In a second terminal, start Streamlit:

```bash
streamlit run streamlit_app.py
```

Open the Streamlit URL, upload a CSV, select **Start Analysis**, and ask questions about the data.

Example questions:

- Which category generated the highest revenue?
- Show the monthly sales trend.
- Which numerical variables are most strongly correlated?
- Compare average order value across regions.
- Plot the distribution of the target variable.

## Reliability features

- Normalizes duplicate, empty, and difficult column names.
- Tries several common CSV encodings.
- Supplies exact column names and data types to the model.
- Keeps separate DataFrames, retrievers, histories, and locks for each session.
- Restricts generated code to a small set of analysis libraries and built-ins.
- Attempts one automatic schema-aware repair when generated code fails.
- Uses a headless Matplotlib backend so charts work on servers.

## Current limitations

- Sessions are stored in memory and disappear when the backend restarts.
- FAISS indexes and uploaded datasets are not persisted.
- Large datasets can increase embedding cost, latency, and memory usage.
- The generated-code environment is restricted, but it is not a complete security sandbox. A public deployment should use isolated containers with resource, filesystem, network, and execution-time limits.
- Model-generated conclusions should be validated before they are used for important business decisions.

## Technology stack

- Python
- FastAPI and Pydantic
- Streamlit
- pandas and NumPy
- Matplotlib and Seaborn
- LangChain
- OpenAI chat and embedding models
- FAISS

## Future improvements

- Persistent sessions and vector indexes
- Authentication and per-user data isolation
- Containerized code execution
- File-size and resource limits
- Automated tests and continuous integration
- Support for additional data formats and database connections

## Project purpose

This project demonstrates how retrieval, language models, deterministic data analysis, an API, and an interactive frontend can be combined into an end-to-end AI-assisted analytics workflow.
