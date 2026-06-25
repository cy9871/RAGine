"""Shared LLM client for all RAGine components.

Gateway credentials are configured in config.py (auto-detected from openclaw.json).
"""
from __future__ import annotations

from openai import AsyncOpenAI

from . import config

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    """Return shared AsyncOpenAI singleton (lazy init)."""
    global _client
    if _client is None:
        _client = AsyncOpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    return _client


def get_model() -> str:
    return config.LLM_MODEL
