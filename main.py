"""AMYPO Database Question-Answering API (PS7).

Required contract:  POST /api/v1/ask   and   GET /api/v1/health
Extra endpoints:    /api/v1/retrieve, /api/v1/documents (upload / list / delete)
"""
from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Response, UploadFile

from . import llm, rag, store, sql_assistant
from .chunking import SUPPORTED_EXTENSIONS
from .config import settings
from .schemas import (
    AskRequest, AskResponse, DocumentInfo, HealthResponse, RetrieveRequest, SQLAskRequest, SQLAskResponse,
    RetrieveResponse, SourceItem, UploadResponse,
)

VERSION = "2.0.0"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ps7.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        log.info("Index ready: %d chunks", store.ensure_indexed())
    except Exception:
        log.exception("Startup indexing failed - the API will start in degraded mode")
    if settings.warmup:
        threading.Thread(target=llm.warmup, daemon=True).start()
    yield


app = FastAPI(
    title="AMYPO Local Database Question-Answering API",
    version=VERSION,
    description=(
        "RAG question answering over AMYPO documents and records. "
        "ChromaDB retrieval and embeddings run in the app; answer generation uses the configured Groq hosted model."
    ),
    openapi_tags=[
        {"name": "QA", "description": "Ask questions, inspect retrieval"},
        {"name": "Documents", "description": "Manage the indexed knowledge base"},
        {"name": "System", "description": "Health and diagnostics"},
    ],
    lifespan=lifespan,
)


def _log_query(req: AskRequest, result: dict, latency_ms: int) -> None:
    if not settings.log_queries:
        return
    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user_id": req.user_id,
            "question": req.question,
            "answered": result["answered"],
            "confidence": result["confidence"],
            "latency_ms": latency_ms,
        }
        with (settings.log_dir / "query_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        log.warning("Could not write query log")


@app.post("/api/v1/ask", response_model=AskResponse, tags=["QA"],
          responses={503: {"description": "The hosted language model is not configured or reachable"}})
def ask(req: AskRequest, response: Response) -> AskResponse:
    """Answer a natural-language question. Every answer cites its source records;
    if the documents do not contain the answer the system says so and returns no sources."""
    started = time.perf_counter()
    try:
        result = rag.answer(req.question.strip())
    except llm.LLMUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Hosted language model unavailable: {exc}")
    latency_ms = int((time.perf_counter() - started) * 1000)
    response.headers["X-Latency-Ms"] = str(latency_ms)
    _log_query(req, result, latency_ms)
    return AskResponse(
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
        confidence=result["confidence"],
    )


@app.post("/api/v1/retrieve", response_model=RetrieveResponse, tags=["QA"])
def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    """Return the top-k passages for a question without generating an answer (for evaluation)."""
    return RetrieveResponse(passages=store.search(req.question.strip(), req.top_k))




def _require_admin(x_admin_key: str | None) -> None:
    if settings.admin_api_key and x_admin_key != settings.admin_api_key:
        raise HTTPException(401, "A valid X-Admin-Key header is required for document management.")


@app.post("/api/v1/sql/ask", response_model=SQLAskResponse, tags=["QA"])
def ask_sql(req: SQLAskRequest) -> SQLAskResponse:
    name = Path(req.database).name
    if name != req.database or Path(name).suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
        raise HTTPException(400, "Invalid database filename.")
    path = settings.data_dir / "databases" / name
    if not path.is_file():
        raise HTTPException(404, "Database not found. Upload it through the Streamlit interface first.")
    try:
        return SQLAskResponse(**sql_assistant.ask_database(path, req.question.strip()))
    except llm.LLMUnavailable as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        raise HTTPException(422, str(exc))


@app.get("/api/v1/documents", response_model=list[DocumentInfo], tags=["Documents"])
def list_documents() -> list[DocumentInfo]:
    return [DocumentInfo(**d) for d in store.list_documents()]


@app.post("/api/v1/documents", response_model=UploadResponse, status_code=201, tags=["Documents"])
def upload_document(file: UploadFile = File(...), x_admin_key: str | None = Header(default=None)) -> UploadResponse:
    _require_admin(x_admin_key)
    """Upload and index a .txt, .md, .pdf, .docx or .csv file."""
    name = Path(file.filename or "").name
    if not name or Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.data_dir / name
    dest.write_bytes(data)
    try:
        added = store.ingest_file(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not read this file: {exc}")
    if added == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "No extractable text found (is this a scanned PDF?)")
    return UploadResponse(filename=name, chunks_indexed=added)


@app.delete("/api/v1/documents/{filename}", status_code=204, tags=["Documents"])
def delete_document(filename: str, x_admin_key: str | None = Header(default=None)) -> Response:
    _require_admin(x_admin_key)
    name = Path(filename).name
    removed = store.delete_document(name)
    path = settings.data_dir / name
    existed = path.is_file()
    if existed:
        path.unlink()
    if removed == 0 and not existed:
        raise HTTPException(404, "Document not found")
    return Response(status_code=204)


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Liveness plus a readiness summary for the hosted model and non-empty index."""
    state = llm.status()
    try:
        docs = store.list_documents()
    except Exception:
        docs = []
    chunks = sum(d["chunks"] for d in docs)
    ready = state["reachable"] and state["model_available"] and chunks > 0
    return HealthResponse(
        status="ok" if ready else "degraded",
        version=VERSION,
        llm_model=settings.llm_model,
        embedding_model=settings.embed_model,
        hosted_llm_configured=state["reachable"],
        llm_available=state["model_available"],
        indexed_documents=len(docs),
        indexed_chunks=chunks,
    )
