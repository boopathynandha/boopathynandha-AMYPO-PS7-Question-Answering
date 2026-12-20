# AMYPO PS7 — AI Knowledge & SQLite Database Assistant

An upgraded question-answering application with two complementary modes:

1. **Document Q&A (RAG):** ingest TXT, Markdown, PDF, DOCX and CSV files; retrieve relevant passages with ChromaDB; generate answers with Groq; show validated source citations.
2. **SQLite Q&A:** upload a `.db`, `.sqlite` or `.sqlite3` file and ask questions in natural language. The assistant inspects the schema, generates a SQL query, and executes it in read-only mode.

## Technology
- Python 3.10+
- Streamlit user interface
- FastAPI JSON API
- ChromaDB persistent vector index with local default embeddings
- Groq hosted LLM inference
- SQLite read-only query engine
- pypdf and python-docx document extraction

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set the Groq API key (required for generated answers):

```bash
# macOS/Linux
export GROQ_API_KEY="your_key"
# Windows PowerShell
$env:GROQ_API_KEY="your_key"
```

Start Streamlit:

```bash
streamlit run ui/streamlit_app.py
```

Start the API separately:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation is available at `/docs` while the API is running.

## Streamlit Community Cloud

- Set the app entry point to `ui/streamlit_app.py`.
- Add `GROQ_API_KEY` in App settings → Secrets:

```toml
GROQ_API_KEY = "your_key"
GROQ_MODEL = "openai/gpt-oss-20b"
```

Choose a Groq model currently enabled for your account. Provider model availability and quotas can change.

## Features and API endpoints

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/ask` | Ask a document-grounded question |
| `POST /api/v1/retrieve` | Inspect retrieved passages |
| `GET /api/v1/documents` | List indexed documents |
| `POST /api/v1/documents` | Upload and index a document |
| `DELETE /api/v1/documents/{filename}` | Delete a document |
| `POST /api/v1/sql/ask` | Ask a question about an uploaded SQLite database |
| `GET /api/v1/health` | Application readiness summary |

For API document upload/delete operations, set `ADMIN_API_KEY` on the server and send the same value in the `X-Admin-Key` request header. If no key is configured, these management endpoints remain open; configure a key before exposing the API publicly. The Streamlit interface is separate and does not implement user accounts or role-based access control.

Example SQL endpoint request:

```json
{
  "database": "college.db",
  "question": "Show the five students with the highest marks"
}
```

Upload the database through the Streamlit sidebar first. The API looks for it in `data/databases/`.

## Improvements in this version

- Added a second, real SQL-question-answering path for SQLite databases.
- SQLite connections open in read-only mode; write/DDL/attach/pragma operations are denied by a SQLite authorizer.
- SQL output is restricted to one `SELECT`/`WITH` statement and capped at 100 returned rows.
- Removed the unsafe citation fallback: an answer without a valid source citation is now rejected in favour of the documented refusal.
- Added prompt-injection guidance so retrieved document text is treated as data, not instructions.
- Added a lightweight lexical relevance boost alongside vector similarity.
- Reindexing writes the new content version before removing the old indexed version.
- Startup reconciles new and changed source files instead of only indexing when the entire collection is empty.
- Query logging is disabled by default to reduce retention of user questions.
- Confidence UI is renamed **retrieval strength (heuristic)** because similarity is not a calibrated probability of answer correctness.
- Added optional API admin-key protection for upload/delete routes.
- Improved user-facing error messages and documented deployment/configuration.

## Configuration

| Variable | Default | Description |
|---|---:|---|
| `GROQ_API_KEY` | unset | Required hosted inference key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model name |
| `TOP_K` | `4` | Number of passages retrieved |
| `MIN_SIMILARITY` | `0.25` | Retrieval relevance threshold |
| `LEXICAL_WEIGHT` | `0.12` | Exact-word overlap boost |
| `CHUNK_WORDS` | `110` | Target chunk size |
| `MAX_UPLOAD_MB` | `20` | API upload size limit |
| `LOG_QUERIES` | `0` | Set to `1` to enable question logging |
| `ADMIN_API_KEY` | unset | Optional API upload/delete key; set before public API exposure |
| `CHROMA_DIR` | `chroma_db` | ChromaDB storage directory |
| `DATA_DIR` | `data` | Document and database directory |

## Important limitations

- Document generation still uses Groq's hosted service. Prompts and retrieved passages are sent to Groq; do not upload sensitive or restricted content without authorization and a provider-terms review.
- Embeddings and ChromaDB retrieval run locally, but the complete application is **not fully offline**.
- Scanned/image-only PDFs need OCR, which is not included.
- SQLite Q&A is read-only, but generated SQL can still be logically incorrect. Review the displayed SQL and results before relying on them.
- Streamlit Community Cloud local files may be ephemeral. Uploaded documents, ChromaDB data and SQLite files can be lost after a restart/redeploy. Use persistent external storage for production.
- The confidence value is a retrieval-strength heuristic, not a calibrated probability.
- No full user login, tenant isolation, or role-based UI authorization is included. Protect deployments and uploaded data accordingly.
- The included sample documents are demonstration content, not authoritative institutional records.

## Evaluation

Run the FastAPI service, then:

```bash
python eval/evaluate.py --api http://127.0.0.1:8000
```

The included 19-question benchmark is a small demonstration benchmark, not proof of production accuracy. Run it with a configured Groq key and inspect `eval/report.md` and `eval/report.json`.
