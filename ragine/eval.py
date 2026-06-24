"""Pipeline evaluation & metrics — Agent 效果评估体系.

Tracks per-query timing, accuracy, and error metrics for RAGine.
数据驱动优化：每次查询产生量化指标，聚合后识别瓶颈。

数据维度:
  1. 任务完成率 — success / total
  2. 组件准确率 — recall@k, precision@k, 引用命中率
  3. 路径长度 — pipeline steps, LLM calls per query
  4. 平均耗时 — 每个环节的毫秒计时
  5. 异常率 — component errors / LLM failures

Usage:
    from ragine.eval import MetricsCollector, Timer

    collector = MetricsCollector()
    with Timer() as t:
        results = engine.retriever.search(q, top_k=5)
    collector.record_stage("retrieve", t.ms)

    report = collector.report()
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ── data structures ──────────────────────────────────────

@dataclass
class StageMetrics:
    """Timing + status for a single pipeline stage."""
    stage: str
    duration_ms: float = 0.0
    success: bool = True
    error: str = ""
    items_in: int = 0
    items_out: int = 0

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "duration_ms": round(self.duration_ms, 2),
            "success": self.success,
            "error": self.error,
            "items_in": self.items_in,
            "items_out": self.items_out,
        }


@dataclass
class QueryMetrics:
    """Full per-query metrics snapshot."""
    query_id: str
    query_text: str
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    # outcome
    success: bool = True
    error_message: str = ""

    # pipeline stages (ordered)
    stages: list[StageMetrics] = field(default_factory=list)

    # retrieval quality
    chunks_retrieved: int = 0
    chunks_reranked: int = 0
    chunks_cited: int = 0
    top_retrieval_score: float = 0.0
    top_reranked_score: float = 0.0
    mean_score: float = 0.0

    # path length
    llm_calls: int = 0
    llm_errors: int = 0

    # answer quality
    answer_length: int = 0
    confidence: float = 0.0
    citations_used: int = 0

    @property
    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.stages)

    @property
    def stage_count(self) -> int:
        return len(self.stages)

    @property
    def failed_stages(self) -> int:
        return sum(1 for s in self.stages if not s.success)

    def to_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "query_text": self.query_text[:200],
            "timestamp": self.timestamp,
            "success": self.success,
            "error_message": self.error_message,
            "total_ms": round(self.total_ms, 2),
            "stages": [s.to_dict() for s in self.stages],
            "chunks_retrieved": self.chunks_retrieved,
            "chunks_reranked": self.chunks_reranked,
            "chunks_cited": self.chunks_cited,
            "top_retrieval_score": round(self.top_retrieval_score, 4),
            "top_reranked_score": round(self.top_reranked_score, 4),
            "mean_score": round(self.mean_score, 4),
            "llm_calls": self.llm_calls,
            "llm_errors": self.llm_errors,
            "answer_length": self.answer_length,
            "confidence": round(self.confidence, 4),
            "citations_used": self.citations_used,
        }


# ── timer utility ────────────────────────────────────────

class Timer:
    """Context manager for measuring stage duration."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()

    @property
    def ms(self) -> float:
        return (self.end - self.start) * 1000


# ── collector ────────────────────────────────────────────

class MetricsCollector:
    """Collects per-query metrics and produces aggregated reports.

    Thread-safe for single-session use (not multi-process safe).

    Usage:
        collector = MetricsCollector()
        collector.start_query("什么是RAG？")

        with Timer() as t:
            results = retriever.search(q, top_k=20)
        collector.record_stage("retrieve", t.ms, items_in=1, items_out=len(results))

        # ... more stages ...

        collector.finish_query(success=True, answer_len=500)
        report = collector.report()
    """

    def __init__(self, log_dir: str | Path | None = None):
        self._queries: list[QueryMetrics] = []
        self._current: Optional[QueryMetrics] = None
        self._seq = 0
        self._log_dir = Path(log_dir) if log_dir else None
        self._llm_calls = 0
        self._llm_errors = 0
        # session-level ingest metrics
        self._ingest_count: int = 0
        self._ingest_total_ms: float = 0.0
        self._ingest_total_chunks: int = 0

    # ── query lifecycle ────────────────────────────────

    def start_query(self, text: str) -> QueryMetrics:
        """Begin tracking a new query."""
        self._seq += 1
        self._current = QueryMetrics(
            query_id=f"q{self._seq:04d}",
            query_text=text,
        )
        self._llm_calls = 0
        self._llm_errors = 0
        return self._current

    def record_stage(
        self,
        stage: str,
        duration_ms: float,
        *,
        success: bool = True,
        error: str = "",
        items_in: int = 0,
        items_out: int = 0,
    ) -> None:
        """Record timing and outcome for one pipeline stage."""
        if self._current is None:
            return
        self._current.stages.append(StageMetrics(
            stage=stage,
            duration_ms=duration_ms,
            success=success,
            error=error,
            items_in=items_in,
            items_out=items_out,
        ))

        # track LLM calls for rerank/generate stages
        if stage in ("rerank", "generate"):
            self._llm_calls += 1

    def record_ingest(self, duration_ms: float, chunks: int) -> None:
        """Record a document ingestion (session-level, not per-query)."""
        self._ingest_count += 1
        self._ingest_total_ms += duration_ms
        self._ingest_total_chunks += chunks

    def count_llm_call(self) -> None:
        self._llm_calls += 1

    def count_llm_error(self) -> None:
        self._llm_errors += 1

    def finish_query(
        self,
        *,
        success: bool = True,
        error: str = "",
        answer_length: int = 0,
        confidence: float = 0.0,
        citations_used: int = 0,
    ) -> QueryMetrics | None:
        """Finalize the current query metrics."""
        if self._current is None:
            return None
        q = self._current
        q.success = success
        q.error_message = error
        q.answer_length = answer_length
        q.confidence = confidence
        q.citations_used = citations_used
        q.llm_calls = self._llm_calls
        q.llm_errors = self._llm_errors

        self._queries.append(q)
        if self._log_dir:
            self._flush_one(q)
        self._current = None
        return q

    def _flush_one(self, q: QueryMetrics) -> None:
        """Append one query metric to JSONL log."""
        if self._log_dir:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            log_file = self._log_dir / f"metrics-{time.strftime('%Y-%m-%d')}.jsonl"
            with open(log_file, "a") as f:
                f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")

    # ── reporting ────────────────────────────────────────

    def report(self, since: Optional[int] = None) -> "MetricsReport":
        """Generate aggregated report.

        Args:
            since: Only include queries after this index (0-based).
        """
        queries = self._queries[since:] if since is not None else self._queries
        return MetricsReport.from_queries(
            queries,
            ingest_count=self._ingest_count,
            ingest_total_ms=self._ingest_total_ms,
            ingest_total_chunks=self._ingest_total_chunks,
        )

    def report_string(self, since: Optional[int] = None) -> str:
        return self.report(since).format()

    @property
    def query_count(self) -> int:
        return len(self._queries)

    @property
    def last_query(self) -> Optional[QueryMetrics]:
        return self._queries[-1] if self._queries else None


# ── report ───────────────────────────────────────────────

@dataclass
class StageSummary:
    stage: str
    count: int = 0
    errors: int = 0
    avg_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.count if self.count > 0 else 0.0


@dataclass
class MetricsReport:
    """Aggregated report over N queries."""

    total_queries: int
    success_count: int
    error_count: int

    avg_total_ms: float
    min_total_ms: float
    max_total_ms: float
    p95_total_ms: float

    avg_llm_calls: float
    total_llm_errors: int

    avg_chunks_retrieved: float
    avg_chunks_reranked: float
    avg_chunks_cited: float
    avg_citations: float
    avg_confidence: float

    # session-level ingest
    ingest_count: int = 0
    ingest_total_ms: float = 0.0
    ingest_total_chunks: int = 0

    stage_summaries: list[StageSummary] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return self.success_count / self.total_queries if self.total_queries > 0 else 1.0

    @property
    def error_rate(self) -> float:
        return 1.0 - self.success_rate

    @classmethod
    def from_queries(
        cls,
        queries: list[QueryMetrics],
        *,
        ingest_count: int = 0,
        ingest_total_ms: float = 0.0,
        ingest_total_chunks: int = 0,
    ) -> "MetricsReport":
        if not queries:
            return cls._empty(
                ingest_count=ingest_count,
                ingest_total_ms=ingest_total_ms,
                ingest_total_chunks=ingest_total_chunks,
            )

        total = len(queries)
        success = sum(1 for q in queries if q.success)
        errors = total - success
        times = sorted(q.total_ms for q in queries)

        # stage aggregation
        stage_map: dict[str, list[float]] = defaultdict(list)
        stage_err: dict[str, int] = defaultdict(int)
        for q in queries:
            for s in q.stages:
                stage_map[s.stage].append(s.duration_ms)
                if not s.success:
                    stage_err[s.stage] += 1

        summaries = []
        for stage in ["retrieve", "rerank", "generate"]:
            vals = stage_map.get(stage, [])
            if vals:
                summaries.append(StageSummary(
                    stage=stage,
                    count=len(vals),
                    errors=stage_err.get(stage, 0),
                    avg_ms=sum(vals) / len(vals),
                    min_ms=min(vals),
                    max_ms=max(vals),
                ))

        return cls(
            total_queries=total,
            success_count=success,
            error_count=errors,
            avg_total_ms=sum(times) / total,
            min_total_ms=min(times),
            max_total_ms=max(times),
            p95_total_ms=_percentile(times, 95),
            avg_llm_calls=sum(q.llm_calls for q in queries) / total,
            total_llm_errors=sum(q.llm_errors for q in queries),
            avg_chunks_retrieved=sum(q.chunks_retrieved for q in queries) / total,
            avg_chunks_reranked=sum(q.chunks_reranked for q in queries) / total,
            avg_chunks_cited=sum(q.chunks_cited for q in queries) / total,
            avg_citations=sum(q.citations_used for q in queries) / total,
            avg_confidence=sum(q.confidence for q in queries) / total,
            ingest_count=ingest_count,
            ingest_total_ms=ingest_total_ms,
            ingest_total_chunks=ingest_total_chunks,
            stage_summaries=summaries,
        )

    @classmethod
    def _empty(
        cls,
        *,
        ingest_count: int = 0,
        ingest_total_ms: float = 0.0,
        ingest_total_chunks: int = 0,
    ) -> "MetricsReport":
        return cls(
            total_queries=0, success_count=0, error_count=0,
            avg_total_ms=0.0, min_total_ms=0.0, max_total_ms=0.0, p95_total_ms=0.0,
            avg_llm_calls=0.0, total_llm_errors=0,
            avg_chunks_retrieved=0.0, avg_chunks_reranked=0.0, avg_chunks_cited=0.0,
            avg_citations=0.0, avg_confidence=0.0,
            ingest_count=ingest_count,
            ingest_total_ms=ingest_total_ms,
            ingest_total_chunks=ingest_total_chunks,
            stage_summaries=[],
        )

    def format(self) -> str:
        if self.total_queries == 0:
            return "No queries recorded yet."

        lines = [
            "═" * 60,
            "  RAGine Pipeline Metrics Report",
            "═" * 60,
            "",
            "── Query Outcomes ──",
            f"  Total queries:     {self.total_queries}",
            f"  Success:           {self.success_count} ({self.success_rate:.1%})",
            f"  Errors:            {self.error_count} ({self.error_rate:.1%})",
            "",
            "── End-to-End Latency (ms) ──",
            f"  Average:           {self.avg_total_ms:.0f}",
            f"  Min / Max:         {self.min_total_ms:.0f} / {self.max_total_ms:.0f}",
            f"  P95:               {self.p95_total_ms:.0f}",
            "",
            "── Per-Stage Breakdown ──",
        ]

        if self.stage_summaries:
            header = f"  {'Stage':<18} {'Count':>5} {'Avg(ms)':>8} {'Min(ms)':>8} {'Max(ms)':>8} {'Err%':>6}"
            lines.append(header)
            lines.append("  " + "-" * (len(header) - 2))
            for s in self.stage_summaries:
                lines.append(
                    f"  {s.stage:<18} {s.count:>5} {s.avg_ms:>8.0f} {s.min_ms:>8.0f} {s.max_ms:>8.0f} {s.error_rate:>5.1%}"
                )

        lines.extend([
            "",
            "── Retrieval Quality ──",
            f"  Avg chunks retrieved: {self.avg_chunks_retrieved:.1f}",
            f"  Avg chunks reranked:  {self.avg_chunks_reranked:.1f}",
            f"  Avg chunks cited:     {self.avg_chunks_cited:.1f}",
            f"  Avg citations/answer: {self.avg_citations:.1f}",
            f"  Avg confidence:       {self.avg_confidence:.3f}",
            "",
            "── LLM Usage ──",
            f"  Avg LLM calls/query:  {self.avg_llm_calls:.1f}",
            f"  Total LLM errors:     {self.total_llm_errors}",
        ])

        # session-level ingest
        if self.ingest_count > 0:
            avg_ingest_ms = self.ingest_total_ms / self.ingest_count
            avg_chunks = self.ingest_total_chunks / self.ingest_count
            lines.extend([
                "",
                "── Session Ingest ──",
                f"  Documents ingested:  {self.ingest_count}",
                f"  Total chunks:        {self.ingest_total_chunks}",
                f"  Avg ingest time(ms): {avg_ingest_ms:.0f}",
                f"  Avg chunks/doc:      {avg_chunks:.1f}",
            ])

        lines.append("═" * 60)

        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "total_queries": self.total_queries,
            "success_rate": round(self.success_rate, 4),
            "error_rate": round(self.error_rate, 4),
            "avg_total_ms": round(self.avg_total_ms, 0),
            "p95_total_ms": round(self.p95_total_ms, 0),
            "avg_llm_calls": round(self.avg_llm_calls, 1),
            "total_llm_errors": self.total_llm_errors,
            "avg_chunks_retrieved": round(self.avg_chunks_retrieved, 1),
            "avg_chunks_reranked": round(self.avg_chunks_reranked, 1),
            "avg_citations": round(self.avg_citations, 1),
            "avg_confidence": round(self.avg_confidence, 4),
            "stages": [{
                "stage": s.stage,
                "count": s.count,
                "avg_ms": round(s.avg_ms, 0),
                "min_ms": round(s.min_ms, 0),
                "max_ms": round(s.max_ms, 0),
                "error_rate": round(s.error_rate, 4),
            } for s in self.stage_summaries],
        }


# ── helpers ──────────────────────────────────────────────

def _percentile(sorted_vals: list[float], p: float) -> float:
    """Calculate p-th percentile (0-100)."""
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p / 100.0
    f = int(k)
    c = k - f
    if f + 1 < len(sorted_vals):
        return sorted_vals[f] + c * (sorted_vals[f + 1] - sorted_vals[f])
    return sorted_vals[f]
