"""Reranker — relevance scoring for search results.

Uses a local CrossEncoder model (sentence-transformers).
Requires torch and the model to be installed.
"""
from __future__ import annotations

import logging

from . import config
from .models import SearchResult

logger = logging.getLogger("ragine.reranker")

_cross_encoder = None


def _load_cross_encoder():
    """Load the CrossEncoder model. Raises if unavailable."""
    global _cross_encoder
    if _cross_encoder is not None:
        return _cross_encoder
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise RuntimeError(
            "CrossEncoder requires sentence-transformers. "
            "Install it with: pip install sentence-transformers"
        )
    model = config.RERANK_MODEL
    logger.info("Loading CrossEncoder: %s", model)
    _cross_encoder = CrossEncoder(model)
    logger.info("CrossEncoder loaded: %s", model)
    return _cross_encoder


async def rerank(query: str, results: list[SearchResult], top_n: int = None) -> list[SearchResult]:
    """Rerank search results by relevance using CrossEncoder."""
    if not config.RERANK_ENABLED or not results:
        return results

    top_n = top_n or config.RERANK_TOP_N
    to_rerank = results[:min(top_n, len(results))]
    rest = results[len(to_rerank):]

    passages = [r.chunk.content for r in to_rerank]
    ce = _load_cross_encoder()
    pairs = [(query, p[:2000]) for p in passages]
    raw = ce.predict(pairs, show_progress_bar=False)
    if hasattr(raw, 'tolist'):
        raw = raw.tolist()
    scores = [float(s) for s in raw]

    for i, r in enumerate(to_rerank):
        if i < len(scores):
            r.score = scores[i]

    to_rerank.sort(key=lambda x: x.score, reverse=True)
    return to_rerank + rest
