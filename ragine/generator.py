"""Answer generation with citation-level source attribution.

Every claim about data, time, causality, or definitions must cite its source chunk.
"""
from __future__ import annotations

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


async def generate(query: str, results: list[SearchResult]) -> Answer:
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

    resp = await client.chat.completions.create(
        model=get_model(),
        messages=[
            {"role": "system", "content": CITATION_SYSTEM},
            {"role": "user", "content": f"Question: {query}\n\n{ctx}\n\nAnswer:"},
        ],
        temperature=0.3,
        max_tokens=config.MAX_ANSWER_TOKENS,
    )
    content = resp.choices[0].message.content or ""

    # extract citations from answer text
    import re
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

    # crude confidence: fraction of top results cited
    confidence = len(cited_nums) / max(len(results[:5]), 1) if results else 0.0

    return Answer(content=content, sources=sources, confidence=confidence)
