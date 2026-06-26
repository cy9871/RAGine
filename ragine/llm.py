"""Shared LLM client for all RAGine components.

Credentials are resolved by llm_adapter (multi-level priority chain).
"""
from .llm_adapter import get_client, get_model

__all__ = ["get_client", "get_model"]
