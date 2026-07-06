"""FastAPI server for RAGine — document ingestion, Q&A, and eval metrics.

Enterprise features:
  - Document lifecycle CRUD with pagination
  - Unified error schema (ErrorResponse) for all endpoints
  - X-Request-ID tracing via middleware
  - Prometheus /metrics endpoint
  - Structured logging via loguru
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, FileResponse
from fastapi.routing import APIRoute
from loguru import logger as loguru_logger
from pydantic import BaseModel, Field

from .engine import Engine, get_engine


# ── logging setup ──────────────────────────────────────

class InterceptHandler(logging.Handler):
    """Route standard logging to loguru."""
    def emit(self, record: logging.Record):
        level = loguru_logger.level(record.levelname).name
        loguru_logger.opt(depth=6, exception=record.exc_info).log(level, record.getMessage())


logging.basicConfig(handlers=[InterceptHandler()], level=logging.INFO, force=True)
loguru_logger.info("Logging initialized (loguru → stdout)")


# ── app ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: eagerly init engine to fail-fast if ES is unreachable."""
    try:
        engine = _engine()
        loguru_logger.info("RAGine ready — keyword backend: {}", engine._retriever.keyword_backend)
    except ConnectionError as e:
        loguru_logger.error("FATAL: {}", e)
        raise
    yield

app = FastAPI(title="RAGine API", version="0.1.0", lifespan=lifespan)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


# ── unified error model ────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    code: str
    detail: Optional[str] = None


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch all unhandled exceptions and return unified JSON."""
    loguru_logger.opt(exception=True).error("Unhandled error on {}: {}", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "code": "INTERNAL_ERROR", "detail": str(exc)},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Catch FastAPI HTTP exceptions and return unified JSON."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail if isinstance(exc.detail, str) else "Error",
            "code": f"HTTP_{exc.status_code}",
            "detail": str(exc.detail),
        },
    )


# ── request ID middleware ──────────────────────────────

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    loguru_logger.info("{} {} → {} ({}ms) [{}]", request.method, request.url.path,
                       response.status_code, f"{elapsed_ms:.0f}", request_id)
    return response


# ── Prometheus ─────────────────────────────────────────

try:
    from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
    _prometheus_imported = True
except ImportError:
    _prometheus_imported = False


class _Metrics:
    """Lazy singleton — metric objects created on first use.

    Avoids duplicate-registration when uvicorn reload re-imports the module.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _ensure(self):
        if hasattr(self, '_ready'):
            return
        if not _prometheus_imported:
            raise ImportError("prometheus_client not installed")
        self.request_count = Counter(
            "ragine_requests_total", "Total requests", ["method", "endpoint", "status"]
        )
        self.request_latency = Histogram(
            "ragine_request_duration_ms", "Request duration in ms",
            ["method", "endpoint"],
            buckets=(5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
        )
        self.query_count = Counter("ragine_queries_total", "Total queries answered")
        self.ingest_count = Counter("ragine_ingest_total", "Total documents ingested", ["type"])
        self.doc_delete_count = Counter("ragine_doc_deletes_total", "Total document deletions")
        self._ready = True


RAGINE_METRICS = _Metrics()
_prometheus_available = _prometheus_imported
if _prometheus_available:
    loguru_logger.info("Prometheus client available (lazy init)")


@app.get("/metrics")
async def metrics():
    if not _prometheus_available:
        return JSONResponse(
            status_code=501,
            content={"error": "Prometheus client not installed", "code": "NOT_IMPLEMENTED"},
        )
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── metrics middleware instrumentation ─────────────────

if _prometheus_available:
    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        response = await call_next(request)
        RAGINE_METRICS._ensure()
        RAGINE_METRICS.request_count.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code,
        ).inc()
        return response


# ── models ──────────────────────────────────────────────

class TextIngestRequest(BaseModel):
    content: str
    doc_name: str = "untitled"


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The question to ask")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return")
    conversation_id: str | None = Field(default=None, description="Conversation id for multi-turn context")
    doc_name: str | None = Field(default=None, description="Optional filter: search only this doc")


class SourceOut(BaseModel):
    doc_name: str
    excerpt: str
    position: int


class QueryResponse(BaseModel):
    query_id: str = ""
    content: str
    sources: list[SourceOut]
    confidence: float


class DocumentOut(BaseModel):
    doc_id: str
    name: str
    chars: int
    chunks: int
    timestamp: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentOut]
    total: int
    offset: int
    limit: int


class DeleteResponse(BaseModel):
    deleted: str
    remaining: int


class DeleteErrorResponse(BaseModel):
    error: str
    code: str


# ── helpers ─────────────────────────────────────────────

def _engine() -> Engine:
    return get_engine(eval_mode=True, trace_mode=True)


# ── api routes ──────────────────────────────────────────

@app.post("/api/ingest/text")
async def ingest_text(req: TextIngestRequest):
    """Ingest plain text as a document."""
    engine = _engine()
    try:
        chunks = await engine.ingest_text(req.content, doc_name=req.doc_name)
    except Exception as e:
        raise HTTPException(500, str(e))

    if _prometheus_available:
        RAGINE_METRICS._ensure()
        RAGINE_METRICS.ingest_count.labels(type="text").inc()

    return {
        "doc_id": req.doc_name,
        "chunks": len(chunks),
        "total_docs": engine.doc_count,
        "total_chunks": engine.chunk_count,
    }


@app.post("/api/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """Upload a file to ingest (.txt, .md, .json, .py, .pdf, .docx)."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    ext = Path(file.filename).suffix.lower()
    allowed = (".txt", ".md", ".json", ".py", ".csv", ".log", ".yaml", ".yml", ".pdf", ".docx")
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "File is empty")

    binary_exts = (".pdf", ".docx")
    engine = _engine()
    try:
        if ext in binary_exts:
            # PDF/DOCX: write to temp file, let engine parse properly
            import tempfile
            suffix = ext
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            try:
                chunks = await engine.ingest_file(tmp_path)
            finally:
                import os as _os
                _os.unlink(tmp_path)
            size_chars = sum(len(c.content) for c in chunks)
        else:
            # Text-based: decode and ingest directly
            content = raw.decode("utf-8", errors="strict")
            if not content.strip():
                raise HTTPException(400, "File is empty")
            chunks = await engine.ingest_text(content, doc_name=file.filename)
            size_chars = len(content)
    except HTTPException:
        raise
    except UnicodeDecodeError:
        raise HTTPException(400, f"File '{file.filename}' is not valid UTF-8. If it's a binary document, use a supported extension (.pdf, .docx).")
    except Exception as e:
        raise HTTPException(500, str(e))

    if _prometheus_available:
        RAGINE_METRICS._ensure()
        RAGINE_METRICS.ingest_count.labels(type=ext.lstrip(".")).inc()

    return {
        "filename": file.filename,
        "chunks": len(chunks),
        "size_chars": size_chars,
        "total_docs": engine.doc_count,
        "total_chunks": engine.chunk_count,
    }


@app.post("/api/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Ask a question against the knowledge base."""
    engine = _engine()
    if engine.doc_count == 0:
        raise HTTPException(400, "No documents ingested yet.")

    try:
        answer = await engine.query(req.question, top_k=req.top_k,
                                    conversation_id=req.conversation_id,
                                    doc_name=req.doc_name)
    except Exception as e:
        raise HTTPException(500, str(e))

    if _prometheus_available:
        RAGINE_METRICS._ensure()
        RAGINE_METRICS.query_count.inc()

    return QueryResponse(
        content=answer.content,
        sources=[
            SourceOut(
                doc_name=s.doc_name,
                excerpt=s.excerpt,
                position=s.position,
            )
            for s in answer.sources
        ],
        confidence=round(answer.confidence, 4),
        query_id=answer.query_id,
    )


@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents(offset: int = Query(default=0, ge=0), limit: int = Query(default=20, ge=1, le=100)):
    """List all ingested documents with pagination."""
    engine = _engine()
    all_docs = engine.list_documents()
    names = sorted(all_docs.keys())
    total = len(names)

    # Paginate
    page = names[offset:offset + limit]
    docs_out = []
    for name in page:
        rec = all_docs[name]
        docs_out.append(DocumentOut(
            doc_id=name,
            name=rec.name,
            chars=rec.chars,
            chunks=rec.chunks,
            timestamp=rec.timestamp,
        ))

    return DocumentListResponse(
        documents=docs_out,
        total=total,
        offset=offset,
        limit=limit,
    )


@app.get("/api/documents/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: str):
    """Get a single document's metadata."""
    engine = _engine()
    rec = engine.get_document(doc_id)
    if rec is None:
        raise HTTPException(404, f"Document '{doc_id}' not found")
    return DocumentOut(
        doc_id=doc_id,
        name=rec.name,
        chars=rec.chars,
        chunks=rec.chunks,
        timestamp=rec.timestamp,
    )


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Remove a document and all its chunks from the engine."""
    engine = _engine()
    if not engine.delete_document(doc_id):
        raise HTTPException(404, f"Document '{doc_id}' not found")

    if _prometheus_available:
        RAGINE_METRICS._ensure()
        RAGINE_METRICS.doc_delete_count.inc()

    return DeleteResponse(deleted=doc_id, remaining=engine.doc_count)


@app.get("/api/stats")
async def stats():
    """Get evaluation metrics report."""
    engine = _engine()
    if engine.collector is None:
        return {"queries": 0, "message": "Eval not enabled"}
    return {
        "documents": engine.doc_count,
        "chunks": engine.chunk_count,
        "metrics": engine.collector.report().to_dict(),
        "report": engine.metrics_report(),
    }


# ── eval API ─────────────────────────────────────────

@app.post("/api/eval/run")
async def run_eval():
    """Run golden-based evaluation (synchronous subprocess)."""
    import subprocess
    script = Path(__file__).resolve().parent.parent / "scripts" / "run_full_eval.py"
    if not script.exists():
        raise HTTPException(404, f"eval script not found: {script}")
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True, text=True, timeout=300,
            cwd=script.parent.parent,
        )
        reports_dir = script.parent.parent / "ragine_data" / "eval_reports"
        idx_path = reports_dir / "index.json"
        latest_report = {}
        if idx_path.exists():
            idx = json.loads(idx_path.read_text())
            if idx:
                latest_id = idx[-1]["id"]
                rp = reports_dir / f"report_{latest_id}.json"
                if rp.exists():
                    latest_report = json.loads(rp.read_text())
        return {
            "status": "ok" if result.returncode == 0 else "error",
            "returncode": result.returncode,
            "stdout": result.stdout[-2000:],
            "stderr": result.stderr[-1000:],
            "report": latest_report,
        }
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Eval script timed out (300s)")
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/eval/reports")
async def list_eval_reports():
    """List all historical eval reports (from index)."""
    from pathlib import Path
    idx = Path(__file__).resolve().parent.parent / "ragine_data" / "eval_reports" / "index.json"
    if not idx.exists():
        return {"reports": [], "total": 0}
    try:
        reports = json.loads(idx.read_text())
        return {"reports": reports[::-1], "total": len(reports)}
    except Exception as e:
        return {"reports": [], "total": 0, "error": str(e)}


@app.get("/api/eval/report")
@app.get("/api/eval/report/{report_id}")
async def get_eval_report(report_id: str = None):
    """Get a specific eval report by id, or latest if no id given."""
    from pathlib import Path
    reports_dir = Path(__file__).resolve().parent.parent / "ragine_data" / "eval_reports"
    if report_id:
        rp = reports_dir / f"report_{report_id}.json"
    else:
        # Latest
        idx = reports_dir / "index.json"
        if idx.exists():
            idx_data = json.loads(idx.read_text())
            if idx_data:
                rp = reports_dir / f"report_{idx_data[-1]['id']}.json"
            else:
                rp = None
        else:
            rp = None
    if not rp or not rp.exists():
        return {"status": "no_report", "message": "No eval report found."}
    return json.loads(rp.read_text())





# ── trace API ─────────────────────────────────────────

@app.get("/api/traces")
async def list_recent_traces(limit: int = Query(default=20, ge=1, le=100)):
    """Get most recent query traces."""
    engine = _engine()
    if engine.trace_store is None:
        return {"traces": [], "total": 0, "message": "Tracing not enabled"}
    traces = engine.trace_store.load_latest(limit=limit)
    return {"traces": traces, "total": len(traces)}


@app.get("/api/traces/{query_id}")
async def get_trace(query_id: str):
    """Get a single trace by query_id."""
    engine = _engine()
    if engine.trace_store is None:
        raise HTTPException(400, "Tracing not enabled")
    traces = engine.trace_store.load_latest(limit=200)
    for t in traces:
        if t.get("query_id") == query_id:
            return t
    raise HTTPException(404, f"Trace '{query_id}' not found")


@app.get("/api/traces/date/{date}")
async def list_traces_by_date(date: str, limit: int = Query(default=50, ge=1, le=200)):
    """Get traces from a specific date (YYYY-MM-DD)."""
    engine = _engine()
    if engine.trace_store is None:
        return {"traces": [], "total": 0, "message": "Tracing not enabled"}
    traces = engine.trace_store.load(date, limit=limit)
    return {"traces": traces, "total": len(traces)}


@app.get("/api/traces/date/list")
async def list_trace_dates():
    """List available trace date files."""
    engine = _engine()
    if engine.trace_store is None:
        return {"dates": []}
    return {"dates": engine.trace_store.list_dates()}


# ── frontend ────────────────────────────────────────────

def _serve_html(filename: str) -> HTMLResponse:
    """Serve an HTML file from frontend/ (try dist/ first, then dev)."""
    dist_path = FRONTEND_DIR / "dist" / filename
    if dist_path.exists():
        return HTMLResponse(dist_path.read_text())
    dev_path = FRONTEND_DIR / filename
    if dev_path.exists():
        return HTMLResponse(dev_path.read_text())
    return HTMLResponse(f"<h1>{filename} not found</h1>")


def _serve_static(filename: str, media_type: str):
    """Serve a non-HTML static file from frontend/ (try dist/ first, then dev)."""
    dist_path = FRONTEND_DIR / "dist" / filename
    if dist_path.exists():
        return Response(dist_path.read_bytes(), media_type=media_type)
    dev_path = FRONTEND_DIR / filename
    if dev_path.exists():
        return Response(dev_path.read_bytes(), media_type=media_type)
    return Response(f"{filename} not found", status_code=404)


@app.get("/", response_class=HTMLResponse)
async def index():
    """使用端 — 纯问答界面."""
    return _serve_html("index.html")


@app.get("/admin", response_class=HTMLResponse)
async def admin():
    """管理端 — 文档上传、管理与评估."""
    return _serve_html("admin.html")


@app.get("/admin.css")
async def admin_css():
    return _serve_static("admin.css", "text/css")


@app.get("/admin.js")
async def admin_js():
    return _serve_static("admin.js", "application/javascript")


@app.get("/vue.global.js")
async def vue_js():
    return _serve_static("vue.global.js", "application/javascript")


@app.post("/api/query/stream")
async def query_stream(req: QueryRequest):
    """Streaming query — SSE (Server-Sent Events) endpoint.

    Returns text/event-stream with events:
      - data: {"type":"token","content":"..."}  (incremental tokens)
      - data: {"type":"done","content":"...","sources":[...],"confidence":...}  (final)
    """
    from fastapi.responses import StreamingResponse

    engine = _engine()
    if engine.doc_count == 0:
        raise HTTPException(400, "No documents ingested yet.")

    async def event_generator():
        try:
            async for event in engine.query_stream(req.question, top_k=req.top_k,
                                                     conversation_id=req.conversation_id,
                                                     doc_name=req.doc_name):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as e:
            loguru_logger.opt(exception=True).error("Stream error: {}", e)
            err = {"type": "error", "content": str(e)}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


@app.get("/health")
async def health():
    engine = _engine()
    return {
        "status": "ok",
        "keyword_backend": engine._retriever.keyword_backend,
        "docs": engine.doc_count,
        "chunks": engine.chunk_count,
    }


# ── entry ───────────────────────────────────────────────

# Entry point: run `uvicorn ragine.server:app` or use the `ragine server` CLI command.
# For development with auto-reload: uvicorn ragine.server:app --reload --log-level error


