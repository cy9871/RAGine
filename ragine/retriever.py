"""Hybrid retrieval — vector + keyword dual-path with three-way scoring.

Vector search:  BGE embeddings (content / questions / keywords), ChromaDB persistent.
Keyword search: Elasticsearch (primary) → in-memory BM25 (fallback).
Each signal scored independently, then fused with configurable weights.

Architecture:
  ┌─────────────────────────────────────────────────────┐
  │                    Query                            │
  ├──────────────────┬──────────────────────────────────┤
  │  Vector Path     │  Keyword Path                    │
  │  (ChromaDB ×3)   │  (ES multi_match ×3 fields)     │
  │  BGE embedding   │  OR BM25 ×3 (fallback)           │
  ├──────────────────┴──────────────────────────────────┤
  │           Weighted Fusion (VECTOR_W × KW_W)         │
  └─────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from typing import Optional

import chromadb

from . import config
from .embedder import get_embedder
from .models import Chunk, SearchResult

logger = logging.getLogger("ragine.retriever")

# ── tokenizer ─────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", text.lower())


# ═══════════════════════════════════════════════════════════
# ES Keyword Backend
# ═══════════════════════════════════════════════════════════

class ESKeywordBackend:
    """Elasticsearch keyword search with three-field multi_match."""

    def __init__(self, host: str = None, index: str = None, timeout: int = None):
        self._host = host or config.ES_HOST
        self._index = index or config.ES_INDEX
        self._timeout = timeout or config.ES_TIMEOUT
        self._client = None
        self._available = False
        self._connect()

    def _connect(self) -> None:
        try:
            from elasticsearch import Elasticsearch
            self._client = Elasticsearch(
                hosts=[self._host],
                request_timeout=self._timeout,
                max_retries=1,
                retry_on_timeout=False,
            )
            if self._client.ping():
                self._available = True
                logger.info("Elasticsearch connected: %s", self._host)
            else:
                raise ConnectionError(f"Elasticsearch ping failed at {self._host}")
        except Exception as e:
            if config.ES_ENABLED:
                raise ConnectionError(
                    f"Elasticsearch is required but unreachable at {self._host}. "
                    f"Start ES with: docker run -d --name ragine-es -p 9200:9200 "
                    f"-e discovery.type=single-node -e xpack.security.enabled=false "
                    f"elasticsearch:8.17.0\n"
                    f"Or set RAGINE_ES_ENABLED=false for dev mode (BM25).\n"
                    f"Error: {e}"
                ) from e
            logger.warning("Elasticsearch unavailable (%s), using BM25 (dev mode)", e)
            self._client = None
            self._available = False

    @property
    def available(self) -> bool:
        return self._available and self._client is not None

    def index_chunks(self, chunks: list[Chunk]) -> None:
        if not self.available:
            return
        if self._client.indices.exists(index=self._index):
            self._client.indices.delete(index=self._index)

        body = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {"analyzer": {"ragine_analyzer": {"type": "standard"}}},
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "content": {"type": "text", "analyzer": "ragine_analyzer"},
                    "questions": {"type": "text", "analyzer": "ragine_analyzer"},
                    "keywords": {"type": "text", "analyzer": "ragine_analyzer"},
                }
            },
        }
        self._client.indices.create(index=self._index, body=body)

        from elasticsearch.helpers import bulk
        actions = [
            {
                "_index": self._index,
                "_id": c.id,
                "_source": {
                    "chunk_id": c.id,
                    "content": c.content,
                    "questions": " ".join(c.questions),
                    "keywords": " ".join(c.keywords),
                },
            }
            for c in chunks
        ]
        success, errors = bulk(self._client, actions, refresh=True)
        if errors:
            logger.warning("ES bulk index: %d success, %d errors", success, len(errors))
        else:
            logger.info("ES indexed %d chunks", success)

    def search(self, query: str, chunk_ids: list[str]) -> dict[str, float]:
        """Return {chunk_id: ES_score} for matching chunks."""
        if not self.available or not chunk_ids:
            return {}

        wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
        try:
            resp = self._client.search(
                index=self._index,
                body={
                    "size": max(len(chunk_ids), 100),
                    "query": {
                        "bool": {
                            "must": [{
                                "multi_match": {
                                    "query": query,
                                    "fields": [
                                        f"content^{wc * 10:.1f}",
                                        f"questions^{wq * 10:.1f}",
                                        f"keywords^{wk * 10:.1f}",
                                    ],
                                    "type": "most_fields",
                                }
                            }],
                            "filter": [{"terms": {"chunk_id": chunk_ids}}],
                        }
                    },
                },
                request_timeout=self._timeout,
            )
            hits = resp["hits"]["hits"]
            if not hits:
                return {}
            max_score = hits[0]["_score"]
            if max_score <= 0:
                return {}
            return {h["_id"]: h["_score"] / max_score for h in hits}
        except Exception as e:
            logger.warning("ES search failed (%s), falling back to BM25", e)
            return {}

    def delete_chunks(self, chunk_ids: list[str]) -> int:
        if not self.available or not chunk_ids:
            return 0
        try:
            resp = self._client.delete_by_query(
                index=self._index,
                body={"query": {"terms": {"chunk_id": chunk_ids}}},
                refresh=True,
                wait_for_completion=False,
            )
            import time
            time.sleep(0.5)
            return resp.get("deleted", 0)
        except Exception as e:
            logger.warning("ES delete failed: %s", e)
            return 0

    def clear(self) -> None:
        if self.available and self._client.indices.exists(index=self._index):
            self._client.indices.delete(index=self._index)


# ═══════════════════════════════════════════════════════════
# BM25 Fallback
# ═══════════════════════════════════════════════════════════

class BM25Index:
    """BM25 scorer for a single text field."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[list[str]] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 0.0
        self.df: Counter = Counter()
        self.N: int = 0

    def index(self, documents: list[str]) -> None:
        self.corpus = [_tokenize(d) for d in documents]
        self.doc_lens = [len(t) for t in self.corpus]
        self.N = len(self.corpus)
        self.avgdl = sum(self.doc_lens) / max(self.N, 1)
        self.df.clear()
        for tokens in self.corpus:
            for term in set(tokens):
                self.df[term] += 1

    def score_all(self, query: str) -> list[float]:
        query_tokens = _tokenize(query)
        scores = [0.0] * self.N
        for term in query_tokens:
            df_t = self.df.get(term, 0)
            if df_t == 0:
                continue
            idf = math.log((self.N - df_t + 0.5) / (df_t + 0.5) + 1.0)
            for i, tokens in enumerate(self.corpus):
                tf = tokens.count(term)
                if tf == 0:
                    continue
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                scores[i] += idf * numerator / denominator
        return scores


class ThreeWayBM25:
    """Three BM25 indices — one per signal."""

    def __init__(self):
        self.content = BM25Index()
        self.questions = BM25Index()
        self.keywords = BM25Index()

    def index(self, chunks: list[Chunk]) -> None:
        self.content.index([c.content for c in chunks])
        self.questions.index([" ".join(c.questions) for c in chunks])
        self.keywords.index([" ".join(c.keywords) for c in chunks])

    def search(self, query: str) -> list[float]:
        cs = self.content.score_all(query)
        qs = self.questions.score_all(query)
        ks = self.keywords.score_all(query)
        wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
        fused = [0.0] * len(cs)
        for i in range(len(cs)):
            fused[i] = wc * cs[i] + wq * qs[i] + wk * ks[i]
        return fused

    def per_field_scores(self, query: str) -> tuple[list[float], list[float], list[float]]:
        """Return (content_scores, question_scores, keyword_scores) for tracing."""
        return self.content.score_all(query), self.questions.score_all(query), self.keywords.score_all(query)


# ═══════════════════════════════════════════════════════════
# Retriever — ES/BM25 keyword + ChromaDB vector → fusion
# ═══════════════════════════════════════════════════════════

class Retriever:
    """Hybrid search with persistent ChromaDB and optional ES keyword backend.

    Keyword path: ES multi_match (primary) → ThreeWayBM25 (fallback).
    Vector path: 3 ChromaDB collections (persistent on disk).
    """

    def __init__(self, persist_dir: str = None) -> None:
        persist_dir = persist_dir or config.CHROMA_PATH

        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._col_content = self._chroma.get_or_create_collection("ragine_content")
        self._col_questions = self._chroma.get_or_create_collection("ragine_questions")
        self._col_keywords = self._chroma.get_or_create_collection("ragine_keywords")

        self._es = ESKeywordBackend() if config.ES_ENABLED else None
        self._bm25 = ThreeWayBM25()
        self._es_available = self._es is not None and self._es.available

        self._chunks: dict[str, Chunk] = {}
        self._chunk_ids: list[str] = []
        self._embedder, self._embed_dim = get_embedder()

        self._restore_from_disk()

    @property
    def keyword_backend(self) -> str:
        return "elasticsearch" if self._es_available else "bm25"

    # ── persistence ────────────────────────────────────

    def _restore_from_disk(self) -> None:
        if self._chunks:
            return
        try:
            existing = self._col_content.get(include=["documents", "metadatas"])
            if not existing or not existing["ids"]:
                return
            ids = existing["ids"]
            metadatas = existing.get("metadatas") or [{}] * len(ids)
            documents = existing.get("documents") or [""] * len(ids)
            chunks = []
            for i, cid in enumerate(ids):
                meta = metadatas[i] if i < len(metadatas) else {}
                doc = documents[i] if i < len(documents) else ""
                chunk = Chunk(
                    id=cid,
                    doc_name=meta.get("doc_name", "unknown"),
                    content=doc,
                    questions=json.loads(meta.get("questions", "[]")),
                    keywords=json.loads(meta.get("keywords", "[]")),
                    position=meta.get("position", i),
                )
                self._chunks[cid] = chunk
                self._chunk_ids.append(cid)
                chunks.append(chunk)
            if chunks:
                self._bm25.index(chunks)
            logger.info("Restored %d chunks from disk", len(chunks))
        except Exception as e:
            logger.warning("Failed to restore chunks from disk: %s", e)

    def _chunk_metadata(self, chunk: Chunk) -> dict:
        return {
            "doc_name": chunk.doc_name,
            "questions": json.dumps(chunk.questions, ensure_ascii=False),
            "keywords": json.dumps(chunk.keywords, ensure_ascii=False),
            "position": chunk.position,
        }

    # ── index ───────────────────────────────────────────

    def index_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        ids = [c.id for c in chunks]
        contents = [c.content for c in chunks]
        questions = [" ".join(c.questions) for c in chunks]
        keywords = [" ".join(c.keywords) for c in chunks]

        self._bm25.index(chunks)
        if self._es_available:
            self._es.index_chunks(chunks)

        emb_cont = self._embedder(contents)
        emb_ques = self._embedder(questions)
        emb_keys = self._embedder(keywords)
        metadatas = [self._chunk_metadata(c) for c in chunks]

        self._col_content.add(ids=ids, documents=contents, embeddings=emb_cont, metadatas=metadatas)
        self._col_questions.add(ids=ids, documents=questions, embeddings=emb_ques, metadatas=metadatas)
        self._col_keywords.add(ids=ids, documents=keywords, embeddings=emb_keys, metadatas=metadatas)

        for c in chunks:
            self._chunks[c.id] = c
            if c.id not in self._chunk_ids:
                self._chunk_ids.append(c.id)

    # ── delete ──────────────────────────────────────────

    def delete_by_doc_name(self, doc_name: str) -> int:
        chunk_ids = [cid for cid, c in self._chunks.items() if c.doc_name == doc_name]
        if not chunk_ids:
            return 0
        logger.info("Deleting %d chunks for doc '%s'", len(chunk_ids), doc_name)
        self._col_content.delete(ids=chunk_ids)
        self._col_questions.delete(ids=chunk_ids)
        self._col_keywords.delete(ids=chunk_ids)
        if self._es_available:
            self._es.delete_chunks(chunk_ids)
        for cid in chunk_ids:
            self._chunks.pop(cid, None)
        self._chunk_ids = [cid for cid in self._chunk_ids if cid not in chunk_ids]
        remaining = [self._chunks[cid] for cid in self._chunk_ids]
        self._bm25.index(remaining)
        return len(chunk_ids)

    # ── search helpers (shared by search / search_traced) ──

    def _keyword_search(self, query: str) -> dict[str, float]:
        """Keyword path: ES → BM25 fallback → normalized {chunk_id: score}.

        Also stores raw BM25 per-field scores on self._kw_raw for tracing.
        """
        wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
        n = len(self._chunk_ids)

        self._es_raw: dict[str, float] = {}
        self._kw_raw: dict[str, float] = {}

        if self._es_available:
            self._es_raw = self._es.search(query, self._chunk_ids)
            if self._es_raw:
                return {cid: self._es_raw.get(cid, 0.0) for cid in self._chunk_ids}
            # ES returned empty → fall through to BM25

        # BM25 path (fallback or dev mode)
        kw_fused = self._bm25.search(query)
        kw_max = max(kw_fused) if max(kw_fused) > 0 else 1.0
        for i, cid in enumerate(self._chunk_ids):
            self._kw_raw[cid] = kw_fused[i]
        return {self._chunk_ids[i]: kw_fused[i] / kw_max for i in range(n)}

    def _vector_search(self, query: str) -> dict[str, float]:
        """Vector path: three ChromaDB queries → weighted {chunk_id: similarity}.

        Also stores raw collection results on self._v_raw for tracing.
        """
        wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
        n = len(self._chunk_ids)
        q_emb = self._embedder([query])
        k = min(config.TOP_K_VECTOR, n)

        self._v_content = self._col_content.query(query_embeddings=q_emb, n_results=k)
        self._v_questions = self._col_questions.query(query_embeddings=q_emb, n_results=k)
        self._v_keywords = self._col_keywords.query(query_embeddings=q_emb, n_results=k)

        vsim: dict[str, float] = {}
        for col_result, w in [(self._v_content, wc), (self._v_questions, wq), (self._v_keywords, wk)]:
            for j, cid in enumerate(col_result["ids"][0]):
                dist = col_result["distances"][0][j]
                sim = 1.0 / (1.0 + dist)
                vsim[cid] = vsim.get(cid, 0.0) + sim * w
        return vsim

    def _fuse(self, vsim: dict[str, float], kw_score_map: dict[str, float], top_k: int) -> list[SearchResult]:
        """Fuse vector + keyword scores into ranked SearchResults."""
        vw = config.VECTOR_WEIGHT
        kw_weight = 1.0 - vw

        scores: dict[str, SearchResult] = {}
        for i, cid in enumerate(self._chunk_ids):
            chunk = self._chunks[cid]
            vs = vsim.get(cid, 0.0) * vw
            ks = kw_score_map.get(cid, 0.0) * kw_weight
            total = vs + ks
            if total > 0:
                scores[cid] = SearchResult(
                    chunk=chunk,
                    score=total,
                    vector_score=vs / vw if vw > 0 else 0.0,
                    keyword_score=ks / kw_weight if kw_weight > 0 else 0.0,
                )
        ranked = sorted(scores.values(), key=lambda x: x.score, reverse=True)
        return ranked[:top_k]

    # ── public search API ──────────────────────────────

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Hybrid search: vector + keyword → weighted fusion.

        Calls _keyword_search → _vector_search → _fuse.
        """
        if not self._chunk_ids:
            return []
        kw_score_map = self._keyword_search(query)
        vsim = self._vector_search(query)
        return self._fuse(vsim, kw_score_map, top_k)

    def search_traced(self, query: str, top_k: int = 10) -> tuple[list[SearchResult], dict]:
        """Same as search() but returns detailed trace data for observability."""
        from .trace import (FusionHit, KeywordDetail, KeywordHit, SemanticDetail,
                             SemanticHit)

        if not self._chunk_ids:
            return [], {"semantic": None, "keyword": None, "fusion": []}

        kw_score_map = self._keyword_search(query)
        vsim = self._vector_search(query)
        results = self._fuse(vsim, kw_score_map, top_k)

        # ── build keyword detail ──
        kw_detail = KeywordDetail(backend=self.keyword_backend)
        if self._es_available and self._es_raw:
            kw_detail.n_es_hits = len([s for s in self._es_raw.values() if s > 0])
            sorted_es = sorted(self._es_raw.items(), key=lambda x: x[1], reverse=True)
            for cid, score in sorted_es[:20]:
                if score <= 0:
                    continue
                c = self._chunks.get(cid)
                if not c:
                    continue
                kw_detail.hits.append(KeywordHit(
                    chunk_id=cid, content_preview=c.content[:200],
                    doc_name=c.doc_name, es_score=score,
                    bm25_fused=self._kw_raw.get(cid, 0.0),
                ))
        elif self._kw_raw:
            kw_detail.n_bm25_hits = len([v for v in self._kw_raw.values() if v > 0])
            bm25_c, bm25_q, bm25_k = self._bm25.per_field_scores(query)
            sorted_kw = sorted(self._kw_raw.items(), key=lambda x: x[1], reverse=True)
            wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
            for cid, score in sorted_kw[:20]:
                c = self._chunks.get(cid)
                if not c:
                    continue
                try:
                    i = self._chunk_ids.index(cid)
                except ValueError:
                    continue
                kw_detail.hits.append(KeywordHit(
                    chunk_id=cid, content_preview=c.content[:200],
                    doc_name=c.doc_name,
                    bm25_content=bm25_c[i] if i < len(bm25_c) else 0.0,
                    bm25_questions=bm25_q[i] if i < len(bm25_q) else 0.0,
                    bm25_keywords=bm25_k[i] if i < len(bm25_k) else 0.0,
                    bm25_fused=score,
                ))

        # ── build semantic detail ──
        def _hits(col, limit=10):
            result = []
            for j, cid in enumerate(col["ids"][0]):
                if j >= limit:
                    break
                dist = col["distances"][0][j]
                sim = 1.0 / (1.0 + dist)
                c = self._chunks.get(cid)
                result.append(SemanticHit(
                    chunk_id=cid,
                    content_preview=c.content[:200] if c else "<gone>",
                    doc_name=c.doc_name if c else "<gone>",
                    distance=dist, similarity=sim,
                ))
            return result

        sem = SemanticDetail(
            content_hits=_hits(self._v_content),
            question_hits=_hits(self._v_questions),
            keyword_hits=_hits(self._v_keywords),
            n_results=min(config.TOP_K_VECTOR, len(self._chunk_ids)),
        )

        # ── build fusion hits ──
        fusion_hits = []
        for rank, r in enumerate(results[:30]):
            fusion_hits.append(FusionHit(
                chunk_id=r.chunk.id, content_preview=r.chunk.content[:200],
                doc_name=r.chunk.doc_name,
                vector_score=r.vector_score, keyword_score=r.keyword_score,
                fused_score=r.score, rank=rank + 1,
            ))

        return results, {"semantic": sem, "keyword": kw_detail, "fusion": fusion_hits}

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        return self._chunks.get(chunk_id)

    def __len__(self) -> int:
        return len(self._chunk_ids)
