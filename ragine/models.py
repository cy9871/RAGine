"""Core data models for RAGine."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    """A document chunk with auto-generated metadata."""
    id: str
    content: str
    questions: list[str] = field(default_factory=list)   # LLM-generated questions this chunk can answer
    keywords: list[str] = field(default_factory=list)     # LLM-generated keyword tags
    doc_id: str = ""
    doc_name: str = ""
    position: int = 0

    @property
    def searchable_text(self) -> str:
        """Three-way concatenation for full-text matching."""
        parts = [self.content]
        parts.extend(self.questions)
        parts.extend(self.keywords)
        return " ".join(parts)


@dataclass
class SearchResult:
    """A single search hit."""
    chunk: Chunk
    score: float          # weighted fusion score (0-1)
    vector_score: float = 0.0
    keyword_score: float = 0.0

    def __repr__(self) -> str:
        return f"SearchResult(chunk={self.chunk.id}, score={self.score:.4f})"


@dataclass
class Answer:
    """Generated answer with source citations."""
    content: str
    sources: list[Citation] = field(default_factory=list)
    confidence: float = 0.0
    query_id: str = ""


@dataclass
class Citation:
    """A citation pointing to a source chunk."""
    chunk_id: str
    doc_name: str
    excerpt: str       # relevant snippet from the chunk
    position: int = 0
