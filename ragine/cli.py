"""CLI entry point for RAGine."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import typer

app = typer.Typer(help="RAGine — RAG engine with deep document understanding.")


@app.command()
def ingest(
    path: str = typer.Argument(..., help="File path to ingest"),
    no_annotate: bool = typer.Option(False, "--no-annotate", help="Skip LLM question/keyword generation"),
):
    """Ingest a document into the knowledge base."""
    from .engine import get_engine

    async def _run():
        engine = get_engine()
        chunks = await engine.ingest_file(path, annotate=not no_annotate)
        typer.echo(f"Ingested {len(chunks)} chunks from {path}")
        for c in chunks[:5]:
            typer.echo(f"  [{c.id}] questions={c.questions} keywords={c.keywords}")

    asyncio.run(_run())


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(5, help="Number of results to retrieve"),
):
    """Ask a question against the knowledge base."""
    from .engine import get_engine

    async def _run():
        engine = get_engine()
        answer = await engine.query(question, top_k=top_k)
        typer.echo("=" * 60)
        typer.echo(answer.content)
        typer.echo("=" * 60)
        if answer.sources:
            typer.echo(f"\nSources ({len(answer.sources)}):")
            for s in answer.sources:
                typer.echo(f"  [{s.doc_name}:{s.position}] {s.excerpt[:80]}...")
        typer.echo(f"\nConfidence: {answer.confidence:.2f}")

    asyncio.run(_run())


@app.command()
def server(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8090, help="Bind port"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes"),
):
    """Start the FastAPI server (web UI + API)."""
    import uvicorn
    typer.echo(f"Starting RAGine server at http://{host}:{port}")
    uvicorn.run(
        "ragine.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level=os.environ.get("RAGINE_LOG_LEVEL", "info").lower(),
    )


@app.command()
def stats():
    """Show engine + evaluation metrics."""
    from .engine import get_engine

    engine = get_engine()
    typer.echo(f"Documents: {engine.doc_count}")
    typer.echo(f"Chunks: {engine.chunk_count}")

    if engine.collector is not None and engine.collector.query_count > 0:
        typer.echo()
        typer.echo(engine.metrics_report())


def main():
    app()


if __name__ == "__main__":
    main()
