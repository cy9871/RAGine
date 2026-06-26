"""Reranker — relevance scoring for search results.

Primary (always available): LLM-based scoring via QClaw proxy / OpenAI API.
v2: batch all passages into one LLM call (200-char preview per passage),
falling back to per-passage scoring on failure.
"""
from __future__ import annotations

import asyncio
import logging
import re

from . import config
from .models import SearchResult

logger = logging.getLogger("ragine.reranker")

_cross_encoder = None

# Compact batch prompt — short previews so prompt fits in one LLM round-trip
BATCH_RERANK_PROMPT = """Score each passage 0-100 for relevance to: {question}

0-20 irrelevant 21-40 tangential 41-60 partial 61-80 relevant 81-100 perfect

{passages}

Reply ONLY: PASSAGE_0: <score> (one per line)"""

# Per-passage fallback prompt (same as original)
SINGLE_RERANK_PROMPT = """Score how relevant this passage is to answering the question.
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


def _parse_batch_output(raw: str, n: int) -> list[float]:
    """Parse PASSAGE_N: score format. Unscored passages default to 0.5."""
    scores = [0.5] * n
    for line in raw.strip().split("\n"):
        m = re.match(r"PASSAGE_(\d+)\s*[:：]\s*(\d+)", line.strip())
        if m:
            idx = int(m.group(1))
            val = int(m.group(2))
            if 0 <= idx < n:
                scores[idx] = max(0, min(100, val)) / 100.0
    return scores


async def _batch_score_with_llm(question: str, passages: list[str]) -> list[float]:
    """Batch all passages into one LLM call (200-char preview each).

    Falls back to per-passage scoring if batch fails (e.g. prompt too long).
    """
    from .llm import get_client, get_model

    if not passages:
        return []
    if len(passages) == 1:
        return await _score_single(question, passages)

    # Short previews to keep prompt compact
    labeled = "\n".join(
        f"PASSAGE_{i}: {p[:200]}" for i, p in enumerate(passages)
    )
    prompt = BATCH_RERANK_PROMPT.format(question=question, passages=labeled)
    client = get_client()

    try:
        resp = await client.chat.completions.create(
            model=get_model(),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=min(20 * len(passages), 1024),
        )
        raw = resp.choices[0].message.content or ""
        return _parse_batch_output(raw, len(passages))
    except Exception as e:
        logger.warning("Batch rerank failed (%s), falling back to per-passage", e)
        return await _score_per_passage(question, passages)


async def _score_single(question: str, passages: list[str]) -> list[float]:
    """Score a single passage (no batching needed)."""
    return await _score_per_passage(question, passages)


async def _score_per_passage(question: str, passages: list[str]) -> list[float]:
    """Per-passage LLM scoring — fallback when batch fails."""
    from .llm import get_client, get_model

    client = get_client()
    tasks = []
    for p in passages:
        tasks.append(client.chat.completions.create(
            model=get_model(),
            messages=[{"role": "user", "content": SINGLE_RERANK_PROMPT.format(
                question=question, passage=p[:2000])}],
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
            scores.append(min(100, int(nums[0])) / 100.0 if nums else 0.5)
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
    to_rerank = results[:min(top_n * 4, len(results))]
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
        scores = await _batch_score_with_llm(query, passages)

    for i, r in enumerate(to_rerank):
        if i < len(scores):
            r.score = scores[i]

    to_rerank.sort(key=lambda x: x.score, reverse=True)
    return to_rerank[:top_n] + rest
