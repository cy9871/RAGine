"""BGE embedding layer — Chinese-friendly semantic embeddings.

Uses fastembed (ONNX-based, no torch required) with BAAI/bge-small-zh-v1.5.
512-dim, good Chinese/English support, zero torch footprint.

Falls back: fastembed BGE → ChromaDB default → error.
"""
from __future__ import annotations

import logging
from typing import Sequence

from . import config

logger = logging.getLogger("ragine.embedder")

_embedder = None


def _fastembed_fn(model_name: str):
    """Return a callable texts → list[list[float]] using fastembed."""
    from fastembed import TextEmbedding
    logger.info("Loading embedding model via fastembed: %s", model_name)
    st = TextEmbedding(model_name=model_name)
    dim = st.embedding_size
    logger.info("Loaded %s (dim=%d)", model_name, dim)

    def fn(texts):
        if isinstance(texts, str):
            texts = [texts]
        result = list(st.embed(list(texts)))
        # fastembed returns list[ndarray], normalize + convert to list[float]
        return [emb.tolist() for emb in result]
    return fn, dim


def _chromadb_default_fn():
    """Fallback: ChromaDB's all-MiniLM-L6-v2 (384-dim, English-only)."""
    from chromadb.utils import embedding_functions
    logger.warning("Using ChromaDB default embedding (English-only, not BGE)")
    ef = embedding_functions.DefaultEmbeddingFunction()
    return lambda texts: ef(list(texts)), 384


def get_embedder():
    """Return (callable texts→list[list[float]], dim)."""
    global _embedder
    if _embedder is not None:
        return _embedder

    model_name = config.EMBEDDING_MODEL

    # 1) fastembed (ONNX, no torch) — BGE models
    try:
        _embedder = _fastembed_fn(model_name)
        return _embedder
    except Exception as e:
        logger.warning("fastembed unavailable (%s), falling back to ChromaDB default", e)

    # 2) ChromaDB default
    try:
        _embedder = _chromadb_default_fn()
        return _embedder
    except Exception as e:
        logger.error("No embedding backend available: %s", e)
        raise RuntimeError("No embedding backend available. Install fastembed or chromadb.") from e
