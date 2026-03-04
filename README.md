# Data Analyst RAG (Simple)

This is now a simple 2-file app:

- `main.py`: FastAPI backend (upload CSV + ask questions)
- `streamlit_app.py`: Streamlit frontend (CSV upload + chat)

## 1) Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Create your `.env` file (it is ignored by git):

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
CSV_ENCODING=utf-8
```

## 2) Run FastAPI

```bash
uvicorn main:app --reload
```

## 3) Run Streamlit

```bash
streamlit run streamlit_app.py
```

Then upload a CSV in Streamlit and start asking questions.
