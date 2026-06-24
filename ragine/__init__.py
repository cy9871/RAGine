"""RAGine — RAG engine with deep document understanding.

Every chunk knows what it can answer.
"""

from .engine import Engine, get_engine
from .eval import MetricsCollector, MetricsReport, Timer
from .models import Answer, Chunk, Citation, SearchResult

__version__ = "0.2.0"
__all__ = [
    "Engine", "get_engine",
    "Chunk", "SearchResult", "Answer", "Citation",
    "MetricsCollector", "MetricsReport", "Timer",
]
