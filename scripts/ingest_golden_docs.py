"""Ingest AI面试知识库 files 1-8 into RAGine (fast mode — no annotation),
then annotate in a second pass so timeouts don't kill us."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine

WIKI_DIR = Path("/Users/cy/Desktop/2615_最新的工作内容架构/06 - Wiki/AI面试知识库")
FILES = [
    "1_大模型原理点.md",
    "2_Python.md",
    "3_提示词.md",
    "4_Langchain.md",
    "5_Rag.md",
    "6_Agent.md",
    "7_企业级Agent解决方案.md",
    "8_Langgraph.md",
]


async def main():
    engine = Engine()

    # Clean up old test doc
    if "test_doc.md" in engine.list_documents():
        engine.delete_document("test_doc.md")

    print(f"Starting: {engine.doc_count} docs, {engine.chunk_count} chunks\n")

    # ── Phase 1: Ingest without annotation (fast) ──
    print("─── Phase 1: Ingest (no annotation) ───")
    for fname in FILES:
        fpath = WIKI_DIR / fname
        if not fpath.exists():
            print(f"  SKIP {fname}: not found")
            continue
        size_kb = fpath.stat().st_size / 1024
        print(f"  Ingesting {fname} ({size_kb:.0f}KB)...", end=" ", flush=True)
        try:
            chunks = await engine.ingest_file(str(fpath), annotate=False)
            print(f"{len(chunks)} chunks")
        except Exception as e:
            print(f"FAILED: {e}")

    print(f"\n  Phase 1 done: {engine.doc_count} docs, {engine.chunk_count} chunks")

    # ── Phase 2: Annotate in batches ──
    print("\n─── Phase 2: Annotate chunks ───")
    from ragine.chunker import _generate_questions, _generate_keywords
    from ragine import config
    from ragine.embedder import get_embedder
    import numpy as np

    embedder, embed_dim = get_embedder()
    total_chunks = len(engine._retriever)

    # Collect all chunks that need annotation
    chunks_to_annotate = []
    for chunk_id in engine._retriever._chunk_ids:
        chunk = engine._retriever._chunks[chunk_id]
        if not chunk.questions:  # needs annotation
            chunks_to_annotate.append(chunk)

    print(f"  Chunks needing annotation: {len(chunks_to_annotate)} / {total_chunks}")

    batch_size = 5  # annotate 5 chunks at a time
    annotated = 0
    for i in range(0, len(chunks_to_annotate), batch_size):
        batch = chunks_to_annotate[i : i + batch_size]
        tasks = []
        for c in batch:
            tasks.append(_generate_questions(c.content, config.AUTO_QUESTIONS))
            tasks.append(_generate_keywords(c.content, config.AUTO_KEYWORDS))
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for j, c in enumerate(batch):
            qi, ki = j * 2, j * 2 + 1
            if not isinstance(results[qi], Exception):
                c.questions = results[qi]
            else:
                c.questions = []
            if not isinstance(results[ki], Exception):
                c.keywords = results[ki]
            else:
                c.keywords = []

            # Re-index in ChromaDB — update metadata
            emb_q = embedder(c.questions) if c.questions else [[0] * embed_dim]
            emb_k = embedder(c.keywords) if c.keywords else [[0] * embed_dim]

            # Update questions collection
            engine._retriever._col_questions.upsert(
                ids=[c.id],
                embeddings=emb_q,
                metadatas=[{"doc_name": c.doc_name, "position": c.position}],
            )
            engine._retriever._col_keywords.upsert(
                ids=[c.id],
                embeddings=emb_k,
                metadatas=[{"doc_name": c.doc_name, "position": c.position}],
            )

            annotated += 1

        print(f"  Annotated {annotated}/{len(chunks_to_annotate)} chunks")

    # ── Phase 3: Report ──
    print(f"\n─── Done ───")
    print(f"  Docs: {engine.doc_count}")
    print(f"  Chunks: {engine.chunk_count}")
    docs = engine.list_documents()
    for name, rec in docs.items():
        print(f"  {name}: {rec.chunks} chunks")


if __name__ == "__main__":
    asyncio.run(main())
