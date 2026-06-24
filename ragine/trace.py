"""Full-pipeline query tracing for RAG evaluation.

Records: semantic retrieval → keyword retrieval → fusion → rerank → generation.
Stored as JSONL files for later analysis and evaluation.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class SemanticHit:
    """A single hit from a ChromaDB collection search."""
    chunk_id: str
    content_preview: str  # first 200 chars
    doc_name: str
    distance: float
    similarity: float  # 1/(1+distance)


@dataclass
class SemanticDetail:
    """Semantic search: per-collection results before fusion."""
    content_hits: list[SemanticHit] = field(default_factory=list)
    question_hits: list[SemanticHit] = field(default_factory=list)
    keyword_hits: list[SemanticHit] = field(default_factory=list)
    n_results: int = 0


@dataclass
class KeywordHit:
    """A single hit from ES or BM25 keyword search."""
    chunk_id: str
    content_preview: str
    doc_name: str
    es_score: Optional[float] = None
    bm25_content: float = 0.0
    bm25_questions: float = 0.0
    bm25_keywords: float = 0.0
    bm25_fused: float = 0.0


@dataclass
class KeywordDetail:
    """Keyword search: ES or BM25 results before fusion."""
    backend: str  # "elasticsearch" or "bm25"
    hits: list[KeywordHit] = field(default_factory=list)
    n_es_hits: int = 0
    n_bm25_hits: int = 0


@dataclass
class FusionHit:
    """A fused result after vector+keyword weighted merging."""
    chunk_id: str
    content_preview: str
    doc_name: str
    vector_score: float
    keyword_score: float
    fused_score: float
    rank: int = 0


@dataclass
class RerankHit:
    """Top result after reranking."""
    chunk_id: str
    content_preview: str
    doc_name: str
    score_before: float
    score_after: float
    rank: int = 0


@dataclass
class GenerationDetail:
    """Generated answer with citations."""
    answer: str
    answer_length: int
    confidence: float
    citations: list[dict] = field(default_factory=list)
    # {chunk_id, doc_name, excerpt, position}
    total_cited: int = 0
    total_context_chunks: int = 0


@dataclass
class QueryTrace:
    """Complete trace of one query through the RAG pipeline."""

    query_id: str
    question: str
    timestamp: str

    # ═══ stage latencies ═══
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0

    # ═══ detailed results ═══
    semantic: Optional[SemanticDetail] = None
    keyword: Optional[KeywordDetail] = None
    fusion: list[FusionHit] = field(default_factory=list)
    rerank_top5: list[RerankHit] = field(default_factory=list)
    generation: Optional[GenerationDetail] = None

    # ═══ metadata ═══
    vector_weight: float = 0.0
    keyword_weight: float = 0.0
    top_k: int = 5
    total_chunks_in_engine: int = 0
    success: bool = True
    error: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        # Flatten nested dataclasses for JSON
        if self.semantic:
            d["semantic"] = asdict(self.semantic)
            c_hits = d["semantic"]["content_hits"]
            d["semantic"]["content_hits"] = c_hits[:10]  # cap at 10
            d["semantic"]["question_hits"] = d["semantic"]["question_hits"][:10]
            d["semantic"]["keyword_hits"] = d["semantic"]["keyword_hits"][:10]
        if self.keyword:
            kw = asdict(self.keyword)
            kw["hits"] = kw["hits"][:20]
            d["keyword"] = kw
        return d


class TraceStore:
    """Append-only JSONL trace storage, one file per day."""

    def __init__(self, log_dir: str | Path = None):
        self._dir = Path(log_dir) if log_dir else Path(__file__).parent.parent / "ragine_data" / "traces"
        self._dir.mkdir(parents=True, exist_ok=True)

    def save(self, trace: QueryTrace) -> Path:
        """Append one trace to today's JSONL file."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        path = self._dir / f"{today}.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
        return path

    def list_dates(self, limit: int = 30) -> list[str]:
        """List available trace date files (newest first)."""
        files = sorted(self._dir.glob("*.jsonl"), reverse=True)
        return [f.stem for f in files[:limit]]

    def load(self, date: str, limit: int = 50) -> list[dict]:
        """Load traces from a specific date file."""
        path = self._dir / f"{date}.jsonl"
        if not path.exists():
            return []
        traces = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if len(traces) >= limit:
                    break
                try:
                    traces.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return traces

    def load_latest(self, limit: int = 20) -> list[dict]:
        """Load most recent traces across all date files."""
        files = sorted(self._dir.glob("*.jsonl"), reverse=True)
        traces = []
        for fp in files:
            if len(traces) >= limit:
                break
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    if len(traces) >= limit:
                        break
                    try:
                        traces.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return traces

    def latest_date(self) -> str | None:
        """Get most recent date with trace data."""
        dates = self.list_dates(limit=1)
        return dates[0] if dates else None
