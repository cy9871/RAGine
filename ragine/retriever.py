"""Hybrid retrieval — vector + keyword dual-path with three-way scoring.

Vector search:  ChromaDB persistent (content / questions / keywords), fastembed BGE.
Keyword search: Elasticsearch multi_match across 3 fields (required — no fallback).

Architecture:
  ┌─────────────────────────────────────────────────────┐
  │                    Query                            │
  ├──────────────────┬──────────────────────────────────┤
  │  Vector Path     │  Keyword Path                    │
  │  (ChromaDB ×3)   │  (ES multi_match ×3 fields)      │
  │  fastembed       │  required                        │
  ├──────────────────┴──────────────────────────────────┤
  │           Weighted Fusion (VECTOR_W × KW_W)         │
  └─────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import json
import logging
from typing import Optional

import chromadb

from . import config
from .embedder_lc import get_embedder
from .models import Chunk, SearchResult

logger = logging.getLogger("ragine.retriever")


# ═══════════════════════════════════════════════════════════
# ES Keyword Backend (mandatory)
# ═══════════════════════════════════════════════════════════

class ESKeywordBackend:
    """Elasticsearch keyword search with three-field multi_match.

    ES is required — startup fails immediately if unreachable.
    """

    def __init__(self, host: str = None, index: str = None, timeout: int = None):
        self._host = host or config.ES_HOST
        self._index = index or config.ES_INDEX
        self._timeout = timeout or config.ES_TIMEOUT
        self._client = None
        self._connect()

    def _connect(self) -> None:
        from elasticsearch import Elasticsearch
        self._client = Elasticsearch(
            hosts=[self._host],
            request_timeout=self._timeout,
            max_retries=1,
            retry_on_timeout=False,
        )
        if self._client.ping():
            logger.info("Elasticsearch connected: %s", self._host)
        else:
            raise ConnectionError(
                f"Elasticsearch is required but unreachable at {self._host}. "
                f"Start ES with:\n"
                f"  docker run -d --name ragine-es -p 9200:9200 \\\n"
                f"    -e discovery.type=single-node -e xpack.security.enabled=false \\\n"
                f"    elasticsearch:8.17.0"
            )

    @property
    def available(self) -> bool:
        return self._client is not None

    def index_chunks(self, chunks: list[Chunk]) -> None:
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
        """Return {chunk_id: normalized_score (0-1)} for matching chunks."""
        if not chunk_ids:
            return {}

        wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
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

    def delete_chunks(self, chunk_ids: list[str]) -> int:
        if not chunk_ids:
            return 0
        resp = self._client.delete_by_query(
            index=self._index,
            body={"query": {"terms": {"chunk_id": chunk_ids}}},
            refresh=True,
            wait_for_completion=False,
        )
        import time
        time.sleep(0.5)
        return resp.get("deleted", 0)

    def clear(self) -> None:
        if self._client.indices.exists(index=self._index):
            self._client.indices.delete(index=self._index)


# ═══════════════════════════════════════════════════════════
# Retriever — ES keyword × ChromaDB vector → fusion
# ═══════════════════════════════════════════════════════════

class Retriever:
    """Hybrid search with persistent ChromaDB and Elasticsearch keyword backend.

    Keyword path: ES multi_match (mandatory — no fallback).
    Vector path:  3 ChromaDB collections (persistent on disk).
    """

    def __init__(self, persist_dir: str = None) -> None:
        persist_dir = persist_dir or config.CHROMA_PATH

        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._col_content = self._chroma.get_or_create_collection("ragine_content")
        self._col_questions = self._chroma.get_or_create_collection("ragine_questions")
        self._col_keywords = self._chroma.get_or_create_collection("ragine_keywords")

        self._es = ESKeywordBackend()

        self._chunks: dict[str, Chunk] = {}
        self._chunk_ids: list[str] = []
        self._embedder, self._embed_dim = get_embedder()

        self._restore_from_disk()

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
            logger.info("Restored %d chunks from disk", len(ids))

            # Rebuild ES index — it's not persistent across restarts
            all_chunks = list(self._chunks.values())
            self._es.index_chunks(all_chunks)
            logger.info("Rebuilt ES index with %d chunks", len(all_chunks))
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
        self._es.delete_chunks(chunk_ids)
        for cid in chunk_ids:
            self._chunks.pop(cid, None)
        self._chunk_ids = [cid for cid in self._chunk_ids if cid not in chunk_ids]
        return len(chunk_ids)

    # ── search ─────────────────────────────────────────

    def _keyword_search(self, query: str) -> dict[str, float]:
        """ES multi_match → normalized {chunk_id: score}."""
        scores = self._es.search(query, self._chunk_ids)
        return {cid: scores.get(cid, 0.0) for cid in self._chunk_ids}

    def _vector_search(self, query: str) -> dict[str, float]:
        """Three ChromaDB queries → weighted {chunk_id: similarity}."""
        wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
        n = len(self._chunk_ids)
        q_emb = self._embedder([query])
        k = min(config.TOP_K_VECTOR, n)

        v_content = self._col_content.query(query_embeddings=q_emb, n_results=k)
        v_questions = self._col_questions.query(query_embeddings=q_emb, n_results=k)
        v_keywords = self._col_keywords.query(query_embeddings=q_emb, n_results=k)

        vsim: dict[str, float] = {}
        for col_result, w in [(v_content, wc), (v_questions, wq), (v_keywords, wk)]:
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
        for cid in self._chunk_ids:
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

    def search(self, query: str, top_k: int = 10, mode: str = "hybrid",
               _kw_score_map: dict | None = None) -> list[SearchResult]:
        """Search across vector and/or keyword signals.

        mode:
          "hybrid"     — vector + keyword weighted fusion (default)
          "vector_only" — vector search only (content + questions + keywords)
          "keyword_only" — ES/BM25 keyword search only

        _kw_score_map: internal hook — pass pre-computed keyword scores to
                        avoid redundant ES calls in search_traced.
        """
        if not self._chunk_ids:
            return []

        if mode == "vector_only":
            vsim = self._vector_search(query)
            return self._fuse(vsim, {}, top_k)

        if _kw_score_map is None:
            kw_score_map = self._keyword_search(query)
        else:
            kw_score_map = _kw_score_map

        if mode == "keyword_only":
            return self._fuse({}, kw_score_map, top_k)

        # default: hybrid
        vsim = self._vector_search(query)
        return self._fuse(vsim, kw_score_map, top_k)

    def search_traced(self, query: str, top_k: int = 10) -> tuple[list[SearchResult], dict]:
        """Same as search() but returns detailed trace data for observability.

        Calls self._es.search() once; reuses the raw result for both the
        kw_score_map passed into search() and the trace detail dict, so ES
        is never queried twice.
        """
        from .trace import (FusionHit, KeywordDetail, KeywordHit, SemanticDetail,
                             SemanticHit)

        if not self._chunk_ids:
            return [], {"semantic": None, "keyword": None, "fusion": []}

        # One ES call — shared: {chunk_id: raw_score}
        raw_es = self._es.search(query, self._chunk_ids)
        kw_score_map = {cid: raw_es.get(cid, 0.0) for cid in self._chunk_ids}
        results = self.search(query, top_k, mode="hybrid", _kw_score_map=kw_score_map)

        # ── build keyword detail ──
        kw_detail = KeywordDetail(backend="elasticsearch")
        kw_detail.n_es_hits = len([s for s in raw_es.values() if s > 0])
        sorted_es = sorted(raw_es.items(), key=lambda x: x[1], reverse=True)
        for cid, score in sorted_es[:20]:
            if score <= 0:
                continue
            c = self._chunks.get(cid)
            if not c:
                continue
            kw_detail.hits.append(KeywordHit(
                chunk_id=cid, content_preview=c.content[:200],
                doc_name=c.doc_name, es_score=score,
            ))

        # ── build semantic detail ──
        wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W
        q_emb = self._embedder([query])
        k = min(config.TOP_K_VECTOR, len(self._chunk_ids))
        v_content = self._col_content.query(query_embeddings=q_emb, n_results=k)
        v_questions = self._col_questions.query(query_embeddings=q_emb, n_results=k)
        v_keywords = self._col_keywords.query(query_embeddings=q_emb, n_results=k)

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
            content_hits=_hits(v_content),
            question_hits=_hits(v_questions),
            keyword_hits=_hits(v_keywords),
            n_results=k,
        )

        # ── build fusion hits from search() results ──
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
