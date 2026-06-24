"""Document chunking + LLM-powered annotation (questions + keywords per chunk).

This is the signature feature of RAGine: every chunk knows what it can answer.
"""
from __future__ import annotations

import asyncio
import re
import hashlib
from typing import AsyncIterator

from . import config
from .llm import get_client, get_model
from .models import Chunk

# ── prompts ────────────────────────────────────────────────
QUESTION_PROMPT = """You are annotating a document chunk for a RAG system.
Read the chunk below and generate {topn} questions that this chunk can reliably answer.

Rules:
- Questions must be answerable from this chunk ALONE (no outside knowledge).
- Questions should be specific, not generic.
- Output ONE question per line. No numbering, no extra text.

Chunk:
{content}

Questions:"""

KEYWORD_PROMPT = """Extract {topn} keyword tags from the chunk below.
Tags should capture the core topics, entities, or concepts.

Rules:
- One tag per line. No numbering, no extra text.
- Prefer concrete terms over vague ones.
- Output in the chunk's original language.

Chunk:
{content}

Tags:"""


def split_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """Simple sentence-aware text splitter."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP

    # split on sentence boundaries
    sentences = re.split(r'(?<=[。！？.!?\n])\s*', text)
    chunks: list[str] = []
    current = ""
    for s in sentences:
        if len(current) + len(s) > chunk_size and current:
            chunks.append(current.strip())
            # keep overlap sentences
            tail = ""
            for prev in reversed(current.split("。")):
                tail = prev + "。" + tail
                if len(tail) >= overlap:
                    break
            current = tail + s
        else:
            current += s
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _make_chunk_id(doc_name: str, position: int) -> str:
    h = hashlib.md5(f"{doc_name}:{position}".encode()).hexdigest()[:12]
    return f"{doc_name}_{position}_{h}"


async def _generate_questions(content: str, topn: int) -> list[str]:
    """Ask LLM what questions this chunk can answer."""
    client = get_client()
    resp = await client.chat.completions.create(
        model=get_model(),
        messages=[{"role": "user", "content": QUESTION_PROMPT.format(content=content, topn=topn)}],
        temperature=0.2,
        max_tokens=200,
    )
    raw = resp.choices[0].message.content or ""
    lines = [l.strip("-•· 1234567890.) ").strip() for l in raw.strip().split("\n") if l.strip()]
    return lines[:topn]


async def _generate_keywords(content: str, topn: int) -> list[str]:
    """Ask LLM to extract keyword tags."""
    client = get_client()
    resp = await client.chat.completions.create(
        model=get_model(),
        messages=[{"role": "user", "content": KEYWORD_PROMPT.format(content=content, topn=topn)}],
        temperature=0.2,
        max_tokens=150,
    )
    raw = resp.choices[0].message.content or ""
    lines = [l.strip("-•· 1234567890.) ").strip() for l in raw.strip().split("\n") if l.strip()]
    return lines[:topn]


async def chunk_document(
    content: str,
    doc_name: str,
    *,
    annotate: bool = True,
) -> list[Chunk]:
    """Split a document into chunks, optionally annotating each with questions + keywords.

    Args:
        content: Raw document text.
        doc_name: Identifier for the document.
        annotate: If True, call LLM to generate questions + keywords per chunk.

    Returns:
        List of Chunk objects ready for indexing.
    """
    texts = split_text(content)
    chunks: list[Chunk] = []

    for i, text in enumerate(texts):
        chunk = Chunk(
            id=_make_chunk_id(doc_name, i),
            content=text,
            doc_name=doc_name,
            position=i,
        )
        chunks.append(chunk)

    if annotate:
        # annotate chunks in parallel
        tasks = []
        for c in chunks:
            tasks.append(_generate_questions(c.content, config.AUTO_QUESTIONS))
            tasks.append(_generate_keywords(c.content, config.AUTO_KEYWORDS))
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, c in enumerate(chunks):
            qi = i * 2
            ki = i * 2 + 1
            if not isinstance(results[qi], Exception):
                c.questions = results[qi]
            if not isinstance(results[ki], Exception):
                c.keywords = results[ki]

    return chunks
