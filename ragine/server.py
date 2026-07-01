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
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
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
        loguru_logger.info("RAGine ready — Elasticsearch connected")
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
    """Upload a file to ingest (.txt, .md, .json, .pdf, .docx)."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    ext = Path(file.filename).suffix.lower()
    allowed = (".txt", ".md", ".json", ".py", ".csv", ".log", ".yaml", ".yml", ".pdf", ".docx")
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    content = (await file.read()).decode("utf-8", errors="replace")
    if not content.strip():
        raise HTTPException(400, "File is empty")

    engine = _engine()
    try:
        chunks = await engine.ingest_text(content, doc_name=file.filename)
    except Exception as e:
        raise HTTPException(500, str(e))

    if _prometheus_available:
        RAGINE_METRICS._ensure()
        RAGINE_METRICS.ingest_count.labels(type=ext.lstrip(".")).inc()

    return {
        "filename": file.filename,
        "chunks": len(chunks),
        "size_chars": len(content),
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
        answer = await engine.query(req.question, top_k=req.top_k)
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


# ── eval API ────────────────────────────────────────────
# 最小可用版：一个文件 + 两条 API，搜索走 retriever.search(mode=...)

import math
import json
import time as time_module
from pathlib import Path
from dataclasses import dataclass, asdict

# ── 指标计算 ────────────────────────────────────────

def _precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / k

def _recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / len(relevant)

def _mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return 1.0 / i
    return 0.0

def _ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    dcg = sum(1.0 / math.log2(i + 1) for i, cid in enumerate(top, 1) if cid in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

def _search_for_eval(retriever, query: str, mode_label: str) -> list[str]:
    """走 retriever.search() 公开接口，mode_label → mode 参数"""
    if mode_label == "vector_only":
        mode = "vector_only"
    elif mode_label == "keyword_only":
        mode = "keyword_only"
    else:
        mode = "hybrid"
    results = retriever.search(query, top_k=20, mode=mode)
    return [r.chunk.id for r in results]

# ── 类型 ─────────────────────────────────────────────

@dataclass
class ModeMetrics:
    P3: float = 0.0
    P5: float = 0.0
    R5: float = 0.0
    R10: float = 0.0
    MRR: float = 0.0
    NDCG5: float = 0.0
    zero_hit_count: int = 0
    avg_first_rank: float = 0.0

    def to_dict(self) -> dict:
        return {
            "P@3": round(self.P3, 4),
            "P@5": round(self.P5, 4),
            "R@5": round(self.R5, 4),
            "R@10": round(self.R10, 4),
            "MRR": round(self.MRR, 4),
            "nDCG@5": round(self.NDCG5, 4),
            "zero_hit_count": self.zero_hit_count,
            "avg_first_rank": round(self.avg_first_rank, 2),
        }

@dataclass
class QueryResult:
    qid: str
    query: str
    source_doc: str
    P3: float
    MRR: float
    R5: float
    first_rank: int
    relevant_count: int

# ── 核心函数 ─────────────────────────────────────────

def run_eval(retriever, golden_path: str, modes: list[str] = None) -> dict:
    """运⾏评测，返回 { mode_name: ModeMetrics, per_query: [...] } 和概要"""
    if modes is None:
        modes = ["vector_only", "keyword_only", "hybrid"]

    with open(golden_path, encoding="utf-8") as f:
        golden = json.load(f)

    all_chunk_ids = set(retriever._chunk_ids)

    # 筛选有相关 chunk 的 query
    queries = []
    for entry in golden:
        relevant = set(entry.get("refined_chunk_ids", entry.get("relevant_chunk_ids", []))) & all_chunk_ids
        if not relevant:
            continue
        queries.append({
            "qid": entry["id"],
            "query": entry["query"],
            "source_doc": entry.get("source_doc", ""),
            "relevant": relevant,
        })

    t_start = time_module.perf_counter()
    results = {}
    n = len(queries)

    for mode_label in modes:
        per_q = []
        for q in queries:
            retrieved = _search_for_eval(retriever, q["query"], mode_label)
            rel = q["relevant"]

            p3 = _precision_at_k(retrieved, rel, 3)
            p5 = _precision_at_k(retrieved, rel, 5)
            r5 = _recall_at_k(retrieved, rel, 5)
            r10 = _recall_at_k(retrieved, rel, 10)
            mrr_val = _mrr(retrieved, rel)
            ndcg = _ndcg_at_k(retrieved, rel, 5)

            first_rank = 0
            for i, cid in enumerate(retrieved, 1):
                if cid in rel:
                    first_rank = i
                    break

            per_q.append({
                "qid": q["qid"],
                "query": q["query"][:80],
                "source_doc": q["source_doc"],
                "P@3": p3, "P@5": p5, "R@5": r5, "R@10": r10,
                "MRR": mrr_val, "nDCG@5": ndcg,
                "first_rank": first_rank,
                "relevant_count": len(rel),
                "zero_hit": p3 == 0,
            })

        if not per_q:
            results[mode_label] = {"metrics": ModeMetrics().to_dict(), "queries": []}
            continue

        metrics = ModeMetrics(
            P3=sum(q["P@3"] for q in per_q) / n,
            P5=sum(q["P@5"] for q in per_q) / n,
            R5=sum(q["R@5"] for q in per_q) / n,
            R10=sum(q["R@10"] for q in per_q) / n,
            MRR=sum(q["MRR"] for q in per_q) / n,
            NDCG5=sum(q["nDCG@5"] for q in per_q) / n,
            zero_hit_count=sum(1 for q in per_q if q["zero_hit"]),
            avg_first_rank=sum(q["first_rank"] for q in per_q) / n,
        )

        results[mode_label] = {
            "metrics": metrics.to_dict(),
            "queries": per_q,
        }

    duration = time_module.perf_counter() - t_start

    return {
        "run_id": f"eval_{time_module.strftime('%Y%m%d_%H%M%S')}",
        "timestamp": time_module.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "query_count": n,
        "duration_seconds": round(duration, 1),
        "modes": {k: v["metrics"] for k, v in results.items()},
    }


# ── 简单历史：单文件追加式 jsonl ─────────────────────

_EVAL_HISTORY_PATH = Path("ragine_data") / "eval_history.jsonl"


def _load_eval_history(limit: int = 50) -> list[dict]:
    if not _EVAL_HISTORY_PATH.exists():
        return []
    entries = []
    with open(_EVAL_HISTORY_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    entries.reverse()
    return entries[:limit]


def _save_eval_result(result: dict) -> None:
    _EVAL_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_EVAL_HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


# ── API 路由 ────────────────────────────────────────

class EvalRunRequest(BaseModel):
    modes: list[str] = []  # 空则全跑


@app.get("/api/eval/history")
async def eval_history(limit: int = Query(default=50, ge=1, le=200)):
    return {"runs": _load_eval_history(limit=limit)}


@app.post("/api/eval/run")
async def eval_run(req: EvalRunRequest):
    from .retriever import Retriever

    retriever = Retriever()
    golden_path = Path("ragine_data") / "golden.json"
    if not golden_path.exists():
        raise HTTPException(400, f"golden.json not found at {golden_path}")

    modes = req.modes or ["vector_only", "keyword_only", "hybrid"]
    for m in modes:
        if m not in ("vector_only", "keyword_only", "hybrid"):
            raise HTTPException(400, f"Unknown mode: {m}")

    try:
        result = run_eval(retriever, str(golden_path), modes)
    except Exception as e:
        raise HTTPException(500, f"Eval failed: {e}")

    _save_eval_result(result)
    return result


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


@app.get("/", response_class=HTMLResponse)
async def index():
    """使用端 — 纯问答界面."""
    return _serve_html("index.html")


@app.get("/admin", response_class=HTMLResponse)
async def admin():
    """管理端 — 文档上传、管理与评估."""
    return _serve_html("admin.html")


@app.get("/health")
async def health():
    engine = _engine()
    return {
        "status": "ok",
        "docs": engine.doc_count,
        "chunks": engine.chunk_count,
    }


# ── entry ───────────────────────────────────────────────

# Entry point: run `uvicorn ragine.server:app` or use the `ragine server` CLI command.
# For development with auto-reload: uvicorn ragine.server:app --reload --log-level error


