"""Answer generation with citation-level source attribution.

Every claim about data, time, causality, or definitions must cite its source chunk.
"""
from __future__ import annotations

import re
from typing import AsyncGenerator

from . import config
from .llm import get_client, get_model
from .models import Answer, Citation, SearchResult

CITATION_SYSTEM = """You are a precise research assistant. Generate answers based ONLY on the provided passages.

Rules:
1. Every factual claim (data, numbers, dates, causality, definitions) MUST be followed by a citation tag like [1], [2], etc.
2. Use [N] where N matches the passage number provided in the context.
3. Transition sentences and common knowledge do not need citations.
4. If the passages don't contain enough information to answer, say so honestly.
5. Write in the same language as the question.
6. When conversation history is provided, use it to resolve pronouns ("it", "this", "he") and maintain coherence.

Example:
User: 什么是RAG?
Passage [1]: RAG (Retrieval-Augmented Generation) is a technique that combines...
Passage [2]: It was introduced by Lewis et al. in 2020.
Answer: RAG（检索增强生成）是一种结合检索和生成的技术[1]，由Lewis等人在2020年提出[2]。"""


def _build_context(results: list[SearchResult], max_chars: int = 6000) -> tuple[str, dict[int, SearchResult]]:
    """Build numbered context passages for the LLM prompt.

    Returns (context_string, mapping) where mapping is {number: SearchResult}.
    """
    parts: list[str] = []
    mapping: dict[int, SearchResult] = {}
    total = 0
    for i, r in enumerate(results, 1):
        snippet = r.chunk.content[:1500]
        parts.append(f"Passage [{i}] (from {r.chunk.doc_name}):\n{snippet}")
        mapping[i] = r
        total += len(snippet)
        if total > max_chars:
            break
    return "\n\n".join(parts), mapping


def _extract_citations(
    content: str, mapping: dict[int, SearchResult], top_k: int
) -> tuple[list[Citation], float]:
    """Extract citations from generated answer text."""
    cited_nums = set(int(n) for n in re.findall(r"\[(\d+)\]", content))
    sources: list[Citation] = []
    for n in sorted(cited_nums):
        if n in mapping:
            r = mapping[n]
            sources.append(Citation(
                chunk_id=r.chunk.id,
                doc_name=r.chunk.doc_name,
                excerpt=r.chunk.content[:200],
                position=r.chunk.position,
            ))
    confidence = len(cited_nums) / max(top_k, 1) if top_k > 0 else 0.0
    return sources, confidence


def _build_user_message(query: str, ctx: str, history: list[dict[str, str]] | None) -> str:
    """Build the user message with optional conversation history."""
    parts: list[str] = []
    if history:
        parts.append("Recent conversation:")
        for turn in history:
            parts.append(f"User: {turn['user']}")
            parts.append(f"Assistant: {turn['assistant']}")
        parts.append("")  # blank line separator
    parts.append(f"Question: {query}")
    parts.append(f"\n{ctx}")
    parts.append("\nAnswer:")
    return "\n".join(parts)


async def generate(query: str, results: list[SearchResult], history: list[dict[str, str]] | None = None) -> Answer:
    """Generate an answer with source citations.

    Args:
        query: The user's question.
        results: Top search results from retrieval + reranking.

    Returns:
        Answer with content and citations list.
    """
    if not results:
        return Answer(content="No relevant passages found to answer this question.", confidence=0.0)

    ctx, mapping = _build_context(results)
    client = get_client()

    user_content = _build_user_message(query, ctx, history if history else None)

    resp = await client.chat.completions.create(
        model=get_model(),
        messages=[
            {"role": "system", "content": CITATION_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        temperature=0.3,
        max_tokens=config.MAX_ANSWER_TOKENS,
    )
    content = resp.choices[0].message.content or ""

    sources, confidence = _extract_citations(content, mapping, len(results[:5]))

    return Answer(content=content, sources=sources, confidence=confidence)


async def generate_stream(query: str, results: list[SearchResult], history: list[dict[str, str]] | None = None) -> AsyncGenerator[dict, None]:
    """Stream answer tokens via SSE, then emit citations at end.

    Yields dicts: {"type": "token", "content": "..."} then
                   {"type": "done", "content": "...", "sources": [...], "confidence": ...}.

    Args:
        query: The user's question.
        results: Top search results from retrieval + reranking.
    """
    if not results:
        yield {"type": "token", "content": "抱歉，未找到相关文档来回答这个问题。"}
        yield {"type": "done", "content": "抱歉，未找到相关文档来回答这个问题。",
               "sources": [], "confidence": 0.0}
        return

    ctx, mapping = _build_context(results)
    client = get_client()

    user_content = _build_user_message(query, ctx, history if history else None)

    stream = await client.chat.completions.create(
        model=get_model(),
        messages=[
            {"role": "system", "content": CITATION_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        temperature=0.3,
        max_tokens=config.MAX_ANSWER_TOKENS,
        stream=True,
    )

    full_content = ""
    async for chunk in stream:
        token = chunk.choices[0].delta.content or ""
        if token:
            full_content += token
            yield {"type": "token", "content": token}

    sources, confidence = _extract_citations(full_content, mapping, len(results[:5]))

    yield {
        "type": "done",
        "content": full_content,
        "sources": [
            {"chunk_id": s.chunk_id, "doc_name": s.doc_name,
             "excerpt": s.excerpt, "position": s.position}
            for s in sources
        ],
        "confidence": confidence,
    }
