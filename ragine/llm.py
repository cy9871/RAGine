"""Shared LLM client for all RAGine components.

Uses OpenClaw gateway v1 API when available (auto-detected from openclaw.json).
Falls back to env vars for other providers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from openai import AsyncOpenAI

_client: AsyncOpenAI | None = None
_model_cache: str | None = None  # cached model name


def _detect_gateway() -> tuple[str, str] | None:
    """Try to auto-detect OpenClaw gateway credentials.

    Returns (base_url, api_key) or None.
    """
    # 1) Explicit env override
    if os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_API_KEY"):
        return os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"]

    # 2) Read gateway token from OpenClaw config
    config_paths = [
        Path(os.environ.get("OPENCLAW_CONFIG_PATH", "")) if os.environ.get("OPENCLAW_CONFIG_PATH") else None,
        Path.home() / ".qclaw" / "openclaw.json",
    ]
    for cp in config_paths:
        if cp and cp.exists():
            try:
                cfg = json.loads(cp.read_text())
                token = cfg.get("gateway", {}).get("auth", {}).get("token", "")
                port = cfg.get("gateway", {}).get("port", 62258)
                if token:
                    return f"http://127.0.0.1:{port}/v1", token
            except (json.JSONDecodeError, KeyError, IOError):
                continue

    return None


def get_client() -> AsyncOpenAI:
    """Return shared AsyncOpenAI singleton (lazy init)."""
    global _client
    if _client is None:
        gw = _detect_gateway()
        if gw:
            base_url, api_key = gw
        else:
            base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:62258/v1")
            api_key = os.environ.get("LLM_API_KEY", "sk-local")

        _client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    return _client


def get_model() -> str:
    global _model_cache
    if _model_cache is None:
        _model_cache = os.environ.get("LLM_MODEL", "openclaw")
    return _model_cache
