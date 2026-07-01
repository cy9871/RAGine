"""Document chunking + LLM-powered annotation (questions + keywords per chunk).

This is the signature feature of RAGine: every chunk knows what it can answer.
"""
from __future__ import annotations

import asyncio
import re
from typing import Optional
import hashlib
from typing import AsyncIterator

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .llm import get_client, get_model
from .models import Chunk

# ── prompts ────────────────────────────────────────────────
ANNOTATION_PROMPT = """You are annotating a document chunk for a RAG system.
Read the chunk below and output BOTH questions and keywords.

Reply in this exact format:
QUESTIONS:
- question 1
- question 2
- question 3

KEYWORDS:
- keyword 1
- keyword 2
- keyword 3
- keyword 4
- keyword 5

Rules:
- Questions must be answerable from this chunk ALONE (no outside knowledge).
- Questions should be specific, not generic.
- Keywords should capture core topics, entities, or concepts.
- Prefer concrete terms over vague ones.
- Output in the chunk's original language.

Chunk:
{content}

Annotation:"""


def split_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """LangChain RecursiveCharacterTextSplitter — handles Chinese sentence boundaries."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "。", "！", "？", ".!?\n", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


def _make_chunk_id(doc_name: str, position: int) -> str:
    h = hashlib.md5(f"{doc_name}:{position}".encode()).hexdigest()[:12]
    return f"{doc_name}_{position}_{h}"


def _parse_list_output(raw: str, topn: int, *, strip_chars: str = "-•· 1234567890.) ") -> list[str]:
    """Parse LLM list output with defensive handling.

    Handles: bullet lists, numbered lists, plain lines, JSON arrays.
    Filters: empty lines, non-list natural-language responses.
    """
    raw = raw.strip()
    if not raw:
        return []

    # Try JSON array first (e.g. ["q1", "q2"])
    if raw.startswith("["):
        import json as _json
        try:
            items = _json.loads(raw)
            if isinstance(items, list):
                return [str(it).strip() for it in items if str(it).strip()][:topn]
        except Exception:
            pass

    # Line-based parsing with full-width/half-width character stripping
    lines = []
    # Full-width chars → half-width equivalents (must be same length)
    full_width = "\u3000\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19\uff10\uff0e\uff08\uff09"
    half_width = " 1234567890.)("
    trans = str.maketrans(full_width, half_width)
    # Leading bullet chars only (lstrip, not strip — don't eat trailing numbers)
    lead_chars = "-•· "

    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        cleaned = line.translate(trans)
        # Strip leading bullet markers and numbers
        cleaned = cleaned.lstrip(lead_chars)
        # Strip leading numbers (after bullets stripped)
        while cleaned and cleaned[0] in "0123456789.)(":
            cleaned = cleaned[1:]
        cleaned = cleaned.strip()
        if not cleaned:
            continue
        # Skip natural-language responses that look like full sentences
        if cleaned.endswith("\u3002") or cleaned.endswith(".") or len(cleaned) > 80:
            cleaned = cleaned.rstrip("\u3002.")
        if len(cleaned) < 3:
            continue
        lines.append(cleaned)

    return lines[:topn]


# ── annotation semaphore ────────────────────────────────────────
_annotate_sem = asyncio.Semaphore(2)  # max 2 concurrent LLM calls


def _retryable_annotate(content: str, max_retries: int = 2):
    """Wrap chunk annotation with exponential backoff retries.
    Returns a coroutine."""

    async def _run() -> tuple[list[str], list[str]]:
        last_exc = None
        for attempt in range(1 + max_retries):
            try:
                async with _annotate_sem:
                    q, kw = await _annotate_chunk(content)
                # Accept partial results — empty lists are fine
                return q, kw
            except Exception as e:
                last_exc = e
                if attempt < max_retries:
                    wait = 1.0 * (2 ** attempt)
                    logger.warning("Annotate attempt %d failed (%s), retrying in %.1fs",
                                   attempt + 1, e, wait)
                    await asyncio.sleep(wait)
                else:
                    logger.warning("Annotate failed after %d attempts: %s", attempt + 1, e)
        return [], []

    return _run()


async def _annotate_chunk(content: str) -> tuple[list[str], list[str]]:
    """Single LLM call that outputs both questions + keywords."""
    client = get_client()
    resp = await client.chat.completions.create(
        model=get_model(),
        messages=[{"role": "user", "content": ANNOTATION_PROMPT.format(content=content)}],
        temperature=0.2,
        max_tokens=400,
    )
    raw = resp.choices[0].message.content or ""

    questions: list[str] = []
    keywords: list[str] = []
    current_section = None

    for line in raw.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("QUESTION") and ":" in line:
            current_section = "questions"
            continue
        if upper.startswith("KEYWORD") or upper.startswith("TAGS"):
            current_section = "keywords"
            continue

        # Parse as bullet item
        cleaned = line.lstrip("-•· *").strip()
        if not cleaned:
            continue
        if len(cleaned) < 3:
            continue

        if current_section == "questions":
            questions.append(cleaned)
        elif current_section == "keywords":
            keywords.append(cleaned)

    # Fallback: if sections not detected, split in half
    if not questions and not keywords:
        cleaned = _parse_list_output(raw, 100)
        mid = min(len(cleaned) // 2, config.AUTO_QUESTIONS)
        questions = cleaned[:mid]
        keywords = cleaned[mid:mid + config.AUTO_KEYWORDS]

    return questions[:config.AUTO_QUESTIONS], keywords[:config.AUTO_KEYWORDS]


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
        # annotate each chunk with a single LLM call (questions + keywords)
        # Annotate with retry + semaphore (max 2 concurrent)
        tasks = [_retryable_annotate(c.content) for c in chunks]
        results = await asyncio.gather(*tasks, return_exceptions=False)

        for i, c in enumerate(chunks):
            c.questions, c.keywords = results[i]

    return chunks
