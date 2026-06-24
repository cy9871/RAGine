"""Reranker — relevance scoring for search results.

Primary (always available): LLM-based scoring via QClaw proxy / OpenAI API.
Optional: CrossEncoder model (sentence-transformers) when torch is available.
"""
from __future__ import annotations

import asyncio
import logging
import re

from . import config
from .models import SearchResult

logger = logging.getLogger("ragine.reranker")

_cross_encoder = None

RERANK_PROMPT = """Score how relevant this passage is to answering the question.
Reply with ONLY a number from 0 to 100. 0 = irrelevant, 100 = perfectly answers.

Question: {question}
Passage: {passage}

Relevance score (0-100):"""


def _load_cross_encoder():
    """Try loading a local CrossEncoder model. Returns None if unavailable."""
    global _cross_encoder
    if _cross_encoder is not None:
        return _cross_encoder
    try:
        from sentence_transformers import CrossEncoder
        model = config.RERANK_MODEL
        logger.info("Loading CrossEncoder: %s", model)
        _cross_encoder = CrossEncoder(model)
        logger.info("CrossEncoder loaded: %s", model)
        return _cross_encoder
    except Exception:
        return None


async def _score_with_llm(question: str, passages: list[str]) -> list[float]:
    """LLM-based relevance scoring — default, always works."""
    from .llm import get_client, get_model

    client = get_client()
    tasks = []
    for p in passages:
        tasks.append(client.chat.completions.create(
            model=get_model(),
            messages=[{"role": "user", "content": RERANK_PROMPT.format(question=question, passage=p[:2000])}],
            temperature=0.0,
            max_tokens=10,
        ))

    responses = await asyncio.gather(*tasks, return_exceptions=True)
    scores: list[float] = []
    for resp in responses:
        if isinstance(resp, Exception):
            scores.append(0.5)
            continue
        raw = resp.choices[0].message.content or "0"
        try:
            nums = re.findall(r"\d+", raw)
            scores.append(int(nums[0]) / 100.0 if nums else 0.5)
        except (ValueError, IndexError):
            scores.append(0.5)
    return scores


async def rerank(query: str, results: list[SearchResult], top_n: int = None) -> list[SearchResult]:
    """Rerank search results by relevance.

    Uses CrossEncoder if torch is available, otherwise LLM-based scoring.
    """
    if not config.RERANK_ENABLED or not results:
        return results

    top_n = top_n or config.RERANK_TOP_N
    to_rerank = results[:min(top_n, len(results))]
    rest = results[len(to_rerank):]

    passages = [r.chunk.content for r in to_rerank]

    # Try CrossEncoder, fall back to LLM
    ce = _load_cross_encoder()
    if ce is not None:
        pairs = [(query, p[:2000]) for p in passages]
        raw = ce.predict(pairs, show_progress_bar=False)
        if hasattr(raw, 'tolist'):
            raw = raw.tolist()
        scores = [float(s) for s in raw]
    else:
        scores = await _score_with_llm(query, passages)

    for i, r in enumerate(to_rerank):
        if i < len(scores):
            r.score = scores[i]

    to_rerank.sort(key=lambda x: x.score, reverse=True)
    return to_rerank + rest
