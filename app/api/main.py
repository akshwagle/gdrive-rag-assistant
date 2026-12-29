import hmac
import logging
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from pydantic import BaseModel, Field

from app.config import get_settings
from app.embedding.embedder import Embedder, Reranker
from app.rag.answer import Answerer
from app.rag.llm import LLMError, make_llm
from app.search.store import SearchStore
from app.state import State
from app.sync import SyncService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class Filters(BaseModel):
    file_names: list[str] | None = Field(None, description="Only these files, e.g. ['Refund_Policy.pdf']")
    folders: list[str] | None = Field(None, description="Only these Drive folders (and their subfolders), e.g. ['Policies']")
    mime_types: list[str] | None = Field(None, description="e.g. ['application/pdf']")
    modified_after: date | None = None
    include_archived: bool = Field(False, description="Also search archive folders (superseded copies)")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=["What is our refund policy?"])
    filters: Filters | None = None
    top_k: int | None = Field(None, ge=1, le=20)


class Citation(BaseModel):
    n: int
    file_name: str
    path: str
    section: str | None
    page: int | None
    web_link: str | None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[Citation]
    cached: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    state = State(s.data_dir / "state.db")
    store = SearchStore(s)
    embedder = Embedder(s, state)
    app.state.settings = s
    app.state.state = state
    app.state.store = store
    app.state.sync = SyncService(s, state, store, embedder)
    app.state.answerer = Answerer(s, store, embedder, make_llm(s), Reranker(s.rerank_model) if s.rerank_model else None)
    app.state.jobs = {}
    yield


app = FastAPI(title="Drive RAG", version="1.0", lifespan=lifespan,
              description="Ask questions over documents synced from a Google Drive folder.")


@app.exception_handler(OpenSearchConnectionError)
async def opensearch_down(_: Request, exc: OpenSearchConnectionError):
    return JSONResponse(status_code=503, content={"detail": "search index unavailable (is OpenSearch running?)"})


def _run_job(job: dict, full: bool) -> None:
    def progress(done, total):
        job["progress"] = {"done": done, "total": total}

    try:
        job["report"] = app.state.sync.run(full=full, progress=progress)
        job["status"] = "completed"
    except Exception as e:
        logging.exception("sync failed")
        job["status"], job["error"] = "failed", f"{type(e).__name__}: {e}"
    finally:
        job["finished_at"] = datetime.now(timezone.utc).isoformat()
        app.state.answerer.invalidate()


@app.post("/sync-drive", status_code=202)
def sync_drive(full: bool = False, wait: bool = False):
    """Sync the Drive folder into the index. Incremental by default: only new, changed, renamed and
    deleted files are processed. Runs in the background; poll GET /sync-drive/{job_id}.
    `wait=true` blocks and returns the report. `full=true` re-processes every file."""
    if app.state.sync.lock.locked():
        raise HTTPException(409, "a sync is already running")
    job = {"job_id": uuid.uuid4().hex[:12], "status": "running", "full": full,
           "started_at": datetime.now(timezone.utc).isoformat(), "progress": None}
    app.state.jobs[job["job_id"]] = job
    if wait:
        _run_job(job, full)
        if job["status"] == "failed":
            raise HTTPException(500, job["error"])
        return JSONResponse(status_code=200, content=job)
    threading.Thread(target=_run_job, args=(job, full), daemon=True).start()
    return job


@app.get("/sync-drive/{job_id}")
def sync_status(job_id: str):
    job = app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    return job


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, x_admin_token: str | None = Header(None)):
    """Answer a question from the synced documents, with the files it used as sources."""
    s = app.state.settings
    allow_restricted = bool(s.admin_token and x_admin_token and hmac.compare_digest(s.admin_token, x_admin_token))
    filters = req.filters.model_dump(mode="json", exclude_none=True) if req.filters else {}
    try:
        return app.state.answerer.ask(req.query, filters, allow_restricted, req.top_k)
    except LLMError as e:
        raise HTTPException(502, str(e)) from e


@app.get("/documents")
def documents():
    """Every file seen in Drive and what happened to it (indexed, skipped and why, error)."""
    return [
        {k: v for k, v in f.items() if k != "chunks_json"}
        for f in app.state.state.files().values()
    ]


@app.get("/health")
def health():
    try:
        chunks = app.state.store.count()
        return {"status": "ok", "chunks": chunks}
    except OpenSearchConnectionError:
        return JSONResponse(status_code=503, content={"status": "degraded", "detail": "OpenSearch unreachable"})
