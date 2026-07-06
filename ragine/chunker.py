"""Document chunking + LLM-powered annotation (questions + keywords per chunk).

This is the signature feature of RAGine: every chunk knows what it can answer.
"""
from __future__ import annotations

import asyncio
import re
import hashlib

from . import config
from .llm import get_client, get_model
from .models import Chunk

BATCH_SIZE = 10

# ── batch annotation prompt ─────────────────────────────────
BATCH_ANNOTATION_PROMPT = """You are annotating document chunks for a RAG system.
For each chunk, output questions it can answer and keyword tags.

Rules:
- Questions (up to {q_topn} per chunk): specific, answerable from that chunk ALONE.
- Keywords (up to {k_topn} per chunk): core topics, entities, or concepts.
- Output in the chunk's original language.
- ONE keyword/term per line. Do NOT join keywords with commas or punctuation.
- Output ONLY the format below. No commentary, no extra text.

Format:

[CHUNK_N]
Questions:
question one
question two

Keywords:
keyword one
keyword two

Chunks:
{chunks}"""


def split_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """Simple sentence-aware text splitter."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP

    # split on sentence boundaries
    sentences = re.split(r'(?<=[。！？.!?;；…\n])\s*', text)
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


def _parse_batch_output(raw: str, n_chunks: int, q_topn: int, k_topn: int) -> list[tuple[list[str], list[str]]]:
    """Parse LLM batch output into per-chunk (questions, keywords) pairs."""
    results: list[tuple[list[str], list[str]]] = [([], []) for _ in range(n_chunks)]

    # Split by [CHUNK_N] markers
    blocks = re.split(r'\[CHUNK_(\d+)\]', raw)

    # blocks layout: [text_before, N0, body0, N1, body1, ...]
    for i in range(1, len(blocks), 2):
        try:
            idx = int(blocks[i])
        except ValueError:
            continue
        if idx < 0 or idx >= n_chunks:
            continue

        body = blocks[i + 1] if i + 1 < len(blocks) else ""

        # Split at "Questions:" / "Keywords:" headers (case-insensitive, allow colon variants)
        after_q = re.split(r'Questions?\s*[:：]\s*', body, maxsplit=1, flags=re.IGNORECASE)
        if len(after_q) >= 2:
            q_and_k = after_q[1]
            parts = re.split(r'Keywords?\s*[:：]\s*', q_and_k, maxsplit=1, flags=re.IGNORECASE)
            q_text = parts[0].strip()
            k_text = parts[1].strip() if len(parts) >= 2 else ""

            q_lines = [l.strip("-•· 1234567890.) ").strip() for l in q_text.split("\n") if l.strip()]
            k_lines = [l.strip("-•· 1234567890.) ").strip() for l in k_text.split("\n") if l.strip()]

            # If keywords came as one line with delimiters, split them
            if len(k_lines) <= 1 and k_lines:
                k_lines = re.split(r'[,，、；;]\s*', k_lines[0])
                k_lines = [k.strip() for k in k_lines if k.strip()]

            results[idx] = (q_lines[:q_topn], k_lines[:k_topn])

    return results


def _build_batch_prompt(chunks: list[Chunk], q_topn: int, k_topn: int) -> str:
    """Build the batch annotation prompt for a group of chunks."""
    parts = [f"[CHUNK_{i}]\n{c.content}" for i, c in enumerate(chunks)]
    return BATCH_ANNOTATION_PROMPT.format(
        q_topn=q_topn,
        k_topn=k_topn,
        chunks="\n\n".join(parts),
    )


async def _annotate_batch(chunks: list[Chunk], q_topn: int, k_topn: int) -> None:
    """Annotate a batch of chunks with a single LLM call (questions + keywords)."""
    if not chunks:
        return

    client = get_client()
    prompt = _build_batch_prompt(chunks, q_topn, k_topn)
    # Allow ~100 tokens per chunk for the output lines + header markup
    max_tokens = 100 + len(chunks) * 100

    try:
        resp = await client.chat.completions.create(
            model=get_model(),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        raw = resp.choices[0].message.content or ""
    except Exception:
        return  # chunks left unannotated on failure

    results = _parse_batch_output(raw, len(chunks), q_topn, k_topn)
    for i, (questions, keywords) in enumerate(results):
        chunks[i].questions = questions
        chunks[i].keywords = keywords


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
        annotate: If True, call LLM to generate questions + keywords per chunk (batched).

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
        q_topn = config.AUTO_QUESTIONS
        k_topn = config.AUTO_KEYWORDS

        # Batch annotate: up to BATCH_SIZE chunks per LLM call
        batches = [chunks[i:i + BATCH_SIZE] for i in range(0, len(chunks), BATCH_SIZE)]
        tasks = [_annotate_batch(batch, q_topn, k_topn) for batch in batches]
        await asyncio.gather(*tasks, return_exceptions=True)

    return chunks
