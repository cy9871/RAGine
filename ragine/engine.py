"""RAGine engine — the main entry point that orchestrates the full pipeline.

Ingest:  chunk → annotate (questions + keywords) → index (vector + keyword)
Query:   three-way search → weighted fusion → rerank → answer with citations

Agent 效果评估: set eval_mode=True or attach a MetricsCollector to track
pipeline performance across task completion rate, component accuracy,
path length, latency, and error rate.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import config
from .chunker import chunk_document
from .eval import MetricsCollector, MetricsReport, Timer
from .generator import generate, generate_stream
from .models import Answer, Chunk
from .reranker import rerank
from .retriever import Retriever
from .trace import (FusionHit, GenerationDetail, KeywordDetail, QueryTrace,
                     RerankHit, SemanticDetail, TraceStore)

logger = logging.getLogger("ragine.engine")


@dataclass
class DocRecord:
    """Metadata for an ingested document."""
    name: str
    chars: int = 0
    chunks: int = 0
    timestamp: str = ""


class Engine:
    """RAGine — RAG engine with deep document understanding."""

    def __init__(
        self,
        *,
        eval_mode: bool = False,
        trace_mode: bool = False,
        metrics_log_dir: str | Path | None = None,
        trace_log_dir: str | Path | None = None,
    ) -> None:
        self._retriever = Retriever()
        self._docs: dict[str, DocRecord] = {}  # doc_name → DocRecord
        self._persist_dir = Path(self._retriever._chroma._path) if hasattr(self._retriever._chroma, '_path') else Path(config.CHROMA_PATH)

        # evaluation
        self._collector = MetricsCollector(log_dir=metrics_log_dir) if eval_mode else None

        # tracing
        self._trace_store = TraceStore(log_dir=trace_log_dir) if trace_mode else None

        # Restore doc registry from disk
        self._restore_docs()

        # conversation history: {conversation_id: [(Q,A), ...]}
        self._conversations: dict[str, list[dict[str, str]]] = {}
        self._max_turns = config.CONVERSATION_TURNS
        self._max_conversations = config.MAX_CONVERSATIONS

    # ── metrics API ─────────────────────────────────────

    @property
    def collector(self) -> Optional[MetricsCollector]:
        return self._collector

    @property
    def trace_store(self) -> Optional[TraceStore]:
        return self._trace_store

    def enable_eval(self, log_dir: str | Path | None = None) -> MetricsCollector:
        """Enable per-query metrics collection."""
        if self._collector is None:
            self._collector = MetricsCollector(log_dir=log_dir)
        return self._collector

    def enable_trace(self, log_dir: str | Path | None = None) -> TraceStore:
        """Enable per-query full-pipeline tracing."""
        if self._trace_store is None:
            self._trace_store = TraceStore(log_dir=log_dir)
        return self._trace_store

    def metrics_report(self) -> str:
        """Get formatted evaluation report."""
        if self._collector is None:
            return "Evaluation not enabled. Use enable_eval() first."
        return self._collector.report_string()

    def metrics_json(self) -> dict:
        """Get evaluation report as dict."""
        if self._collector is None:
            return {"error": "Evaluation not enabled."}
        return self._collector.report().to_dict()

    # ── ingest ──────────────────────────────────────────

    async def ingest_text(self, content: str, doc_name: str, *, annotate: bool = True) -> list[Chunk]:
        """Ingest a text document.

        Pipeline: chunk → generate questions & keywords → index.
        If a document with the same name already exists, it is replaced.
        """
        t0 = time.perf_counter()

        # Replace existing document: delete old chunks first
        if doc_name in self._docs:
            logger.info("Replacing existing document '%s'", doc_name)
            self._retriever.delete_by_doc_name(doc_name)

        chunks = await chunk_document(content, doc_name, annotate=annotate)
        self._retriever.index_chunks(chunks)

        # Update doc registry with metadata
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._docs[doc_name] = DocRecord(
            name=doc_name,
            chars=len(content),
            chunks=len(chunks),
            timestamp=now,
        )
        self._save_docs()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if self._collector is not None:
            self._collector.record_ingest(elapsed_ms, len(chunks))

        logger.info("Ingested '%s': %d chars → %d chunks (%.0fms)", doc_name, len(content), len(chunks), elapsed_ms)
        return chunks

    async def ingest_file(self, path: str | Path, *, annotate: bool = True) -> list[Chunk]:
        """Ingest a file (txt, md, pdf, docx)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix in (".txt", ".md", ".py", ".json", ".yaml", ".yml", ".csv"):
            content = path.read_text(encoding="utf-8")
        elif path.suffix == ".pdf":
            content = self._read_pdf(path)
        elif path.suffix == ".docx":
            content = self._read_docx(path)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        return await self.ingest_text(content, path.name, annotate=annotate)

    def _read_pdf(self, path: Path) -> str:
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError("pypdf required for PDF support. Run: pip install pypdf")

    def _read_docx(self, path: Path) -> str:
        try:
            from docx import Document
            doc = Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs)
        except ImportError:
            raise ImportError("python-docx required for DOCX support. Run: pip install python-docx")

    # ── document management ────────────────────────────

    def delete_document(self, doc_name: str) -> bool:
        """Delete a document and all its chunks from the engine.

        Returns True if the document was deleted, False if not found.
        """
        if doc_name not in self._docs:
            logger.warning("Document '%s' not found for deletion", doc_name)
            return False

        deleted = self._retriever.delete_by_doc_name(doc_name)
        del self._docs[doc_name]
        self._save_docs()
        logger.info("Deleted document '%s' (%d chunks)", doc_name, deleted)
        return True

    def list_documents(self) -> dict[str, DocRecord]:
        """Return all document records (name → metadata)."""
        return dict(self._docs)

    def get_document(self, doc_name: str) -> Optional[DocRecord]:
        """Get a single document record by name."""
        return self._docs.get(doc_name)

    # ── query ───────────────────────────────────────────

    async def query(self, question: str, top_k: int = 5, conversation_id: str | None = None, doc_name: str | None = None) -> Answer:
        """Ask a question.

        Pipeline: search (vector + keyword) → weighted fusion → rerank → answer.
        When eval/trace is enabled, data is collected automatically.

        Args:
            conversation_id: if provided, inject recent conversation history
                into the generator prompt.
        """
        import uuid
        from datetime import datetime, timezone

        query_id = uuid.uuid4().hex[:12]
        query_total_start = time.perf_counter()

        if self._collector is not None:
            self._collector.start_query(question)

        # ── init trace ──
        trace = QueryTrace(
            query_id=query_id,
            question=question,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            vector_weight=config.VECTOR_WEIGHT,
            keyword_weight=1.0 - config.VECTOR_WEIGHT,
            top_k=top_k,
            total_chunks_in_engine=len(self._retriever),
        )

        try:
            # 0) query rewriting (for search, not generation)
            search_query = question
            if config.QUERY_REWRITE_ENABLED:
                history = self._get_history(conversation_id)
                search_query = await self._rewrite_query(question, history)
                trace.rewritten_query = search_query

            # 1) hybrid search with tracing
            t0 = time.perf_counter()
            results, detail = self._retriever.search_traced(search_query, top_k=max(top_k * 4, 20), doc_name=doc_name)
            retrieve_ms = (time.perf_counter() - t0) * 1000

            trace.retrieve_ms = retrieve_ms
            trace.semantic = detail.get("semantic")
            trace.keyword = detail.get("keyword")
            trace.fusion = detail.get("fusion", [])

            n_retrieved = len(results)
            top_retrieval = results[0].score if results else 0.0

            # 2) rerank
            t0 = time.perf_counter()
            results = await rerank(question, results, top_n=top_k)
            rerank_ms = (time.perf_counter() - t0) * 1000
            trace.rerank_ms = rerank_ms

            # Record rerank top-5 with score changes
            for i, r in enumerate(results[:top_k]):
                # Find original fused score from trace.fusion
                orig_score = 0.0
                for fh in trace.fusion:
                    if fh.chunk_id == r.chunk.id:
                        orig_score = fh.fused_score
                        break
                trace.rerank_top5.append(RerankHit(
                    chunk_id=r.chunk.id,
                    content_preview=r.chunk.content[:200],
                    doc_name=r.chunk.doc_name,
                    score_before=orig_score,
                    score_after=r.score,
                    rank=i + 1,
                ))

            n_reranked = min(len(results), top_k)
            top_reranked = results[0].score if results else 0.0
            mean_score = sum(r.score for r in results[:top_k]) / max(len(results[:top_k]), 1)

            # 3) generate answer with citations
            t0 = time.perf_counter()
            history = self._get_history(conversation_id)
            answer = await generate(question, results[:top_k], history)
            answer.query_id = query_id

            # Store this turn in conversation history
            if conversation_id:
                self._append_turn(conversation_id, question, answer.content)
            generate_ms = (time.perf_counter() - t0) * 1000
            trace.generate_ms = generate_ms

            trace.generation = GenerationDetail(
                answer=answer.content,
                answer_length=len(answer.content),
                confidence=answer.confidence,
                citations=[
                    {"chunk_id": c.chunk_id, "doc_name": c.doc_name,
                     "excerpt": c.excerpt, "position": c.position}
                    for c in answer.sources
                ],
                total_cited=len(answer.sources),
                total_context_chunks=min(len(results), top_k),
            )

            trace.total_ms = retrieve_ms + rerank_ms + generate_ms
            trace.success = True

            # ── record metrics ──
            if self._collector is not None:
                self._collector.record_stage(
                    "retrieve", retrieve_ms,
                    items_in=1, items_out=n_retrieved,
                )
                self._collector.record_stage(
                    "rerank", rerank_ms,
                    items_in=n_retrieved, items_out=n_reranked,
                )
                self._collector.record_stage(
                    "generate", generate_ms,
                    items_in=n_reranked, items_out=len(answer.sources),
                )

                c = self._collector._current
                if c is not None:
                    c.chunks_retrieved = n_retrieved
                    c.chunks_reranked = n_reranked
                    c.chunks_cited = len(answer.sources)
                    c.top_retrieval_score = top_retrieval
                    c.top_reranked_score = top_reranked
                    c.mean_score = mean_score

                self._collector.finish_query(
                    success=True,
                    answer_length=len(answer.content),
                    confidence=answer.confidence,
                    citations_used=len(answer.sources),
                )

            # ── save trace ──
            if self._trace_store is not None:
                self._trace_store.save(trace)

            return answer

        except Exception as exc:
            trace.success = False
            trace.error = str(exc)
            trace.total_ms = (time.perf_counter() - query_total_start) * 1000
            if self._trace_store is not None:
                self._trace_store.save(trace)

            if self._collector is not None:
                self._collector.finish_query(
                    success=False,
                    error=str(exc),
                )
            raise

    async def query_stream(self, question: str, top_k: int = 5, conversation_id: str | None = None, doc_name: str | None = None):
        """Streaming query: search → fusion → rerank → stream tokens.

        Yields SSE-style dicts from generate_stream().
        """
        if self.doc_count == 0:
            yield {"type": "token", "content": "No documents ingested yet."}
            yield {"type": "done", "content": "No documents ingested yet.",
                   "sources": [], "confidence": 0.0}
            return

        # 0) query rewriting (for search, not generation)
        search_query = question
        if config.QUERY_REWRITE_ENABLED:
            history = self._get_history(conversation_id)
            search_query = await self._rewrite_query(question, history)

        # 1) search
        results = self._retriever.search(search_query, top_k=max(top_k * 4, 20), doc_name=doc_name)

        # 2) rerank
        if len(results) > top_k:
            results = await rerank(question, results, top_n=top_k)
        else:
            results = results[:top_k]

        # 3) stream generate with conversation history
        history = self._get_history(conversation_id)
        full_content = ""
        async for event in generate_stream(question, results[:top_k], history):
            if event.get("type") == "token":
                full_content += event.get("content", "")
            elif event.get("type") == "done":
                full_content = event.get("content", full_content)
            yield event

        # Store this turn in conversation history
        if conversation_id:
            self._append_turn(conversation_id, question, full_content)

    # ── query rewriting ─────────────────────────────────

    async def _rewrite_query(self, question: str, history: list[dict[str, str]] | None) -> str:
        """Rewrite a user query into a standalone, concrete search query.

        Uses conversation history to expand pronouns ("it", "this", "he")
        and vague references into specific terms.
        """
        from .llm import get_client, get_model

        client = get_client()
        history_text = ""
        if history:
            lines = ["Recent conversation:"]
            for turn in history:
                lines.append(f"User: {turn['user']}")
                lines.append(f"Assistant: {turn['assistant']}")
            history_text = "\n".join(lines)

        resp = await client.chat.completions.create(
            model=get_model(),
            messages=[
                {"role": "system", "content": (
                    "Rewrite the user's question into a standalone, keyword-rich search query.\n"
                    "Rules:\n"
                    "- Expand vague pronouns (\"it\", \"this\", \"those\", \"he\", \"she\") using conversation history\n"
                    "- Add relevant technical terms and synonyms\n"
                    "- Keep it short (1-2 sentences)\n"
                    "- Output ONLY the rewritten query, no explanations, no prefixes\n"
                    f"{history_text}"
                )},
                {"role": "user", "content": question},
            ],
            temperature=0.1,
            max_tokens=200,
        )
        rewritten = (resp.choices[0].message.content or "").strip()
        if not rewritten:
            return question
        logger.debug("Query rewritten: %r → %r", question, rewritten)
        return rewritten

    # ── conversation history ───────────────────────────

    def _get_history(self, conversation_id: str | None) -> list[dict[str, str]] | None:
        if not conversation_id or self._max_turns <= 0:
            return None
        conv = self._conversations.get(conversation_id)
        if not conv:
            return None
        return conv[-self._max_turns:]

    def _append_turn(self, conversation_id: str, question: str, answer: str) -> None:
        if not conversation_id:
            return
        conv = self._conversations.setdefault(conversation_id, [])
        conv.append({"user": question, "assistant": answer})
        # Keep only the most recent N turns per conversation
        if len(conv) > self._max_turns:
            self._conversations[conversation_id] = conv[-self._max_turns:]
        # Evict oldest conversation if total count exceeds cap
        if len(self._conversations) > self._max_conversations:
            oldest_id = next(iter(self._conversations))
            del self._conversations[oldest_id]

    # ── stats ───────────────────────────────────────────

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    @property
    def chunk_count(self) -> int:
        return len(self._retriever)

    # ── persistence ───────────────────────────────────

    def _restore_docs(self) -> None:
        """Recover doc registry from disk."""
        docs_file = self._persist_dir / "docs.json"
        if docs_file.exists():
            try:
                data = json.loads(docs_file.read_text(encoding="utf-8"))
                # Handle migration from old format: {name: text}
                if data and isinstance(next(iter(data.values())), str):
                    self._docs = {
                        k: DocRecord(name=k, chars=len(v), chunks=0, timestamp="")
                        for k, v in data.items()
                    }
                    logger.info("Migrated doc registry from old format (%d docs)", len(self._docs))
                else:
                    self._docs = {
                        k: DocRecord(**v) for k, v in data.items()
                    }
            except Exception as e:
                logger.warning("Failed to restore docs from disk: %s", e)

    def _save_docs(self) -> None:
        """Write doc registry to disk."""
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        (self._persist_dir / "docs.json").write_text(
            json.dumps(
                {k: {"name": v.name, "chars": v.chars, "chunks": v.chunks, "timestamp": v.timestamp}
                 for k, v in self._docs.items()},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

    def save(self, path: str | Path) -> None:
        """Save engine state to disk.

        Writes document metadata to a JSON file. ChromaDB vector data and
        chunk metadata are auto-persisted via PersistentClient.
        ES indices survive restarts independently.

        Use load() and Engine.__init__ auto-recovers from ChromaDB persistence.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        state = {
            "docs": {k: {"name": v.name, "chars": v.chars, "chunks": v.chunks, "timestamp": v.timestamp}
                     for k, v in self._docs.items()},
            "chunk_count": len(self._retriever),
            "keyword_backend": self._retriever.keyword_backend,
        }
        with open(path / "state.json", "w") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Engine":
        """Load engine from disk.

        ChromaDB persistence auto-recovers vector index and chunk metadata.
        Document registry recovers from the persist directory.
        """
        path = Path(path)
        engine = cls()
        state_file = path / "state.json"
        if state_file.exists():
            with open(state_file) as f:
                state = json.load(f)
            raw_docs = state.get("docs", {})
            engine._docs = {
                k: DocRecord(**v) for k, v in raw_docs.items()
            }
        return engine


# ── singleton ────────────────────────────────────────────
_engine: Optional[Engine] = None


def get_engine(eval_mode: bool = False, trace_mode: bool = False) -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(eval_mode=eval_mode, trace_mode=trace_mode)
    elif trace_mode and _engine._trace_store is None:
        _engine.enable_trace()
    elif eval_mode and _engine._collector is None:
        _engine.enable_eval()
    return _engine
