"""LangChain-powered document loaders — modular, extensible, multi-format.

Replaces ad-hoc pypdf/docx calls in engine.py with LangChain's unified
document loader interface.  Supports:
  - .txt .md .py .json .yaml .yml .csv (text)
  - .pdf (PyPDFLoader)
  - .docx (Docx2txtLoader)
  - .html (BSHTMLLoader — install beautifulsoup4)
  - .epub, .pptx, .xlsx  (langchain_community loaders)

Usage:
    from ragine.loader import load_document
    docs = load_document("/path/to/file.pdf")
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    JSONLoader,
    UnstructuredHTMLLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger("ragine.loader")

# ── registry ──────────────────────────────────────────────

_LOADER_MAP: dict[str, type] = {
    ".txt": TextLoader,
    ".md": TextLoader,
    ".py": TextLoader,
    ".json": JSONLoader,          # JSONLoader needs jq_schema — handled specially
    ".yaml": TextLoader,
    ".yml": TextLoader,
    ".csv": CSVLoader,
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".html": UnstructuredHTMLLoader,
    ".htm": UnstructuredHTMLLoader,
}

# ── public API ────────────────────────────────────────────


def load_document(path: str | Path) -> Sequence[Document]:
    """Load a document file into langchain_core Document objects.

    Args:
        path: File path.

    Returns:
        Sequence of Document objects (one per page/section for PDF, one per text for plain).

    Raises:
        ValueError: Unsupported file type.
        FileNotFoundError: File does not exist.
    """
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in _LOADER_MAP:
        raise ValueError(f"Unsupported file type: {ext} (supported: {', '.join(_LOADER_MAP)})")

    try:
        loader_cls = _LOADER_MAP[ext]

        if ext == ".json":
            # JSONLoader requires jq_schema; use a generic one
            try:
                loader = loader_cls(str(path), jq_schema=".", text_content=False)
            except Exception:
                # Fallback to TextLoader if JSON parsing fails
                loader = TextLoader(str(path), encoding="utf-8")
        elif ext == ".html":
            loader = loader_cls(str(path))
        else:
            loader = loader_cls(str(path))

        docs = loader.load()
        logger.info("Loaded %s → %d document(s), %d chars total",
                     path.name, len(docs),
                     sum(len(d.page_content) for d in docs))
        return docs

    except Exception as e:
        logger.error("Failed to load %s: %s", path, e)
        raise


def register_loader(ext: str, loader_cls: type) -> None:
    """Register a custom loader for a file extension."""
    ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    _LOADER_MAP[ext] = loader_cls
    logger.info("Registered loader %s for %s", loader_cls.__name__, ext)
