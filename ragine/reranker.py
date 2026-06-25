"""Reranker — relevance scoring for search results.

Primary (always available): LLM-based batch scoring via QClaw proxy / OpenAI API.
Each chunk scored independently then sorted by relevance 0-100.

v2: batch all passages into one LLM call instead of N separate calls.
"""
from __future__ import annotations

import asyncio
import logging
import re

from . import config
from .models import SearchResult

logger = logging.getLogger("ragine.reranker")

_cross_encoder = None

# Single-call batch prompt — LLM scores all passages in one go
BATCH_RERANK_PROMPT = """You are a relevance scorer for a search engine.
Given a user question and a list of passages, score each passage for how well it answers the question.

Scoring rules:
- 0-20: irrelevant or barely related
- 21-40: tangentially related but doesn't answer
- 41-60: somewhat relevant, partial answer
- 61-80: relevant, answers most of the question
- 81-100: highly relevant, fully answers the question

Question: {question}

Passages to score:
{passages}

Reply with ONLY ONE SCORE PER LINE in this exact format (no extra text):
PASSAGE_0: <score>
PASSAGE_1: <score>
...
"""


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


async def _batch_score_with_llm(question: str, passages: list[str]) -> list[float]:
    """LLM-based batch relevance scoring — one call for all passages."""
    from .llm import get_client, get_model

    if not passages:
        return []

    # Build labeled passages
    labeled = "\n".join(
        f"PASSAGE_{i}: {p[:2000]}" for i, p in enumerate(passages)
    )

    prompt = BATCH_RERANK_PROMPT.format(question=question, passages=labeled)

    client = get_client()
    resp = await client.chat.completions.create(
        model=get_model(),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=min(20 * len(passages), 1024),
    )

    raw = resp.choices[0].message.content or ""

    # Parse "PASSAGE_N: score" lines
    scores: list[float] = [0.5] * len(passages)
    for line in raw.strip().split("\n"):
        m = re.match(r"PASSAGE_(\d+)\s*[:：]\s*(\d+)", line.strip())
        if m:
            idx = int(m.group(1))
            val = int(m.group(2))
            if 0 <= idx < len(passages):
                scores[idx] = val / 100.0

    return scores


async def rerank(query: str, results: list[SearchResult], top_n: int = None) -> list[SearchResult]:
    """Rerank search results by relevance.

    Uses CrossEncoder if torch is available, otherwise batch LLM scoring.
    """
    if not config.RERANK_ENABLED or not results:
        return results

    top_n = top_n or config.RERANK_TOP_N
    to_rerank = results[:min(top_n * 4, len(results))]
    rest = results[len(to_rerank):]

    passages = [r.chunk.content for r in to_rerank]

    # Try CrossEncoder, fall back to batch LLM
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
