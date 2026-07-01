"""LangChain-compatible embedding wrapper.

Provides:
  1. get_embedder() -> (callable, dim) — delegates to ragine.embedder.get_embedder()
     (ChromaDB default all-MiniLM-L6-v2 / fastembed BGE).
  2. RAGineLangChainEmbeddings — langchain_core Embeddings interface for future
     LangChain VectorStore / retriever chain integration.

This is intentionally lightweight: it wraps RAGine's existing fastembed/ChromaDB
backend into LangChain's Embeddings protocol without pulling in sentence-transformers
(+PyTorch ~1GB).
"""
from __future__ import annotations

import logging
from typing import Callable, Sequence

from langchain_core.embeddings import Embeddings

logger = logging.getLogger("ragine.embedder_lc")

_embed_fn: Callable[[Sequence[str]], list[list[float]]] | None = None
_embed_dim: int | None = None


def get_embedder() -> tuple[Callable[[Sequence[str]], list[list[float]]], int]:
    """Return (callable texts→list[list[float]], dim).

    Delegates to ragine.embedder.get_embedder() which resolves:
      1. fastembed BGE (Chinese+English, ONNX)
      2. ChromaDB default all-MiniLM-L6-v2 (English fallback)

    Cached globally.
    """
    global _embed_fn, _embed_dim
    if _embed_fn is not None and _embed_dim is not None:
        return _embed_fn, _embed_dim

    from .embedder import get_embedder as _inner
    _embed_fn, _embed_dim = _inner()
    return _embed_fn, _embed_dim


class RAGineLangChainEmbeddings(Embeddings):
    """LangChain Embeddings interface — wraps RAGine's existing embedder.

    Enables LangChain components that expect 'Embeddings' to work with
    RAGine's embedding backend.
    """

    def __init__(self):
        self._embed_fn, self._dim = get_embedder()

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_fn(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_fn([text])[0]
