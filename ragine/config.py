"""Configuration — everything from environment with sensible defaults."""
from __future__ import annotations

import os

# ── Chunking ──────────────────────────────────────────────
CHUNK_SIZE = int(os.environ.get("RAGINE_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.environ.get("RAGINE_CHUNK_OVERLAP", "150"))

# ── Annotation ────────────────────────────────────────────
AUTO_QUESTIONS = int(os.environ.get("RAGINE_AUTO_QUESTIONS", "3"))   # how many questions per chunk
AUTO_KEYWORDS = int(os.environ.get("RAGINE_AUTO_KEYWORDS", "5"))     # how many keywords per chunk

# ── Retrieval ─────────────────────────────────────────────
TOP_K_VECTOR = int(os.environ.get("RAGINE_TOP_K_VECTOR", "20"))
TOP_K_KEYWORD = int(os.environ.get("RAGINE_TOP_K_KEYWORD", "20"))
VECTOR_WEIGHT = float(os.environ.get("RAGINE_VECTOR_WEIGHT", "0.6"))    # 0-1, keyword weight = 1 - this

# Three-way scoring weights (content / questions / keywords) — must sum to 1.0
THREE_WAY_CONTENT_W = float(os.environ.get("RAGINE_3WAY_CONTENT_W", "0.5"))
THREE_WAY_QUESTION_W = float(os.environ.get("RAGINE_3WAY_QUESTION_W", "0.3"))
THREE_WAY_KEYWORD_W = float(os.environ.get("RAGINE_3WAY_KEYWORD_W", "0.2"))

# ── Reranker ──────────────────────────────────────────────
RERANK_ENABLED = os.environ.get("RAGINE_RERANK_ENABLED", "true").lower() == "true"
RERANK_TOP_N = int(os.environ.get("RAGINE_RERANK_TOP_N", "5"))
RERANK_MODEL = os.environ.get("RAGINE_RERANK_MODEL", "BAAI/bge-reranker-base")

# ── Generation ────────────────────────────────────────────
CITATION_ENABLED = os.environ.get("RAGINE_CITATION_ENABLED", "true").lower() == "true"
MAX_ANSWER_TOKENS = int(os.environ.get("RAGINE_MAX_ANSWER_TOKENS", "1024"))
CONVERSATION_TURNS = int(os.environ.get("RAGINE_CONVERSATION_TURNS", "5"))  # 0=off
MAX_CONVERSATIONS = int(os.environ.get("RAGINE_MAX_CONVERSATIONS", "200"))  # LRU cap on conversation IDs

# ── Query Rewriting ─────────────────────────────────────────
QUERY_REWRITE_ENABLED = os.environ.get("RAGINE_QUERY_REWRITE", "true").lower() == "true"

# ── Embedding ─────────────────────────────────────────────
EMBEDDING_MODEL = os.environ.get("RAGINE_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
EMBEDDING_DIM = int(os.environ.get("RAGINE_EMBEDDING_DIM", "512"))  # auto-detected from model, fallback only

# ── Storage ───────────────────────────────────────────────
CHROMA_PATH = os.environ.get("RAGINE_CHROMA_PATH", "./ragine_data")

# ── Elasticsearch ──────────────────────────────────────────
ES_ENABLED = os.environ.get("RAGINE_ES_ENABLED", "true").lower() == "true"
ES_HOST = os.environ.get("RAGINE_ES_HOST", "http://localhost:9200")
ES_INDEX = os.environ.get("RAGINE_ES_INDEX", "ragine_keyword")
ES_TIMEOUT = int(os.environ.get("RAGINE_ES_TIMEOUT", "10"))
