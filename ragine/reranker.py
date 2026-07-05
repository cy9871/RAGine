"""Reranker — relevance scoring for search results.

Primary (always available): LLM-based scoring via QClaw proxy / OpenAI API.
Optional: CrossEncoder model (sentence-transformers) when torch is available.
"""
from __future__ import annotations

import logging
import re

from . import config
from .models import SearchResult

logger = logging.getLogger("ragine.reranker")

_cross_encoder = None

RERANK_BATCH_PROMPT = """Score how relevant each passage is to answering the question.
For each passage, reply with its score on a new line in the format "ID=N#score=X".
0 = irrelevant, 100 = perfectly answers. Do NOT explain your scores.

Question: {question}

Passages:
{passages}

Scores (one per line, format ID=N#score=X):"""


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
    """LLM-based relevance scoring — batch scoring with a single API call.

    Batches all passages into one prompt, parsing format "ID=N#score=X" per line.
    Reduces latency from N× to ~1×.
    """
    from .llm import get_client, get_model

    client = get_client()
    # Build one batch prompt with all passages
    passages_text = "\n".join(
        f"ID={i}#passage={p[:2000]}" for i, p in enumerate(passages)
    )
    prompt = RERANK_BATCH_PROMPT.format(question=question, passages=passages_text)

    try:
        resp = await client.chat.completions.create(
            model=get_model(),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=9 + len(passages) * 8,  # ~8 tokens per score line
        )
        raw = resp.choices[0].message.content or ""
    except Exception:
        return [0.5] * len(passages)

    # Parse "ID=N#score=X" per line
    scores = [0.5] * len(passages)
    for line in raw.split("\n"):
        m = re.search(r"ID=(\d+).*?score=(\d+)", line, re.IGNORECASE)
        if m:
            idx = int(m.group(1))
            val = int(m.group(2))
            if 0 <= idx < len(scores):
                scores[idx] = min(max(val, 0), 100) / 100.0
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
