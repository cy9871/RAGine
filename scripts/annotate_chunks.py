"""Phase 2 only: Annotate already-ingested chunks with questions + keywords."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine
from ragine.chunker import _annotate_batch
from ragine import config
from ragine.embedder import get_embedder


async def main():
    engine = Engine()
    embedder, embed_dim = get_embedder()

    total = len(engine._retriever)
    print(f"Total chunks: {total}")

    # Collect un-annotated chunks
    to_annotate = []
    for cid in engine._retriever._chunk_ids:
        c = engine._retriever._chunks[cid]
        if not c.questions:
            to_annotate.append(c)

    print(f"Need annotation: {len(to_annotate)} / {total}")
    if not to_annotate:
        print("All chunks already annotated!")
        return

    # Batch annotate: up to 10 chunks per LLM call
    batch_size = 10
    annotated = 0
    for i in range(0, len(to_annotate), batch_size):
        batch = to_annotate[i : i + batch_size]
        await _annotate_batch(batch, config.AUTO_QUESTIONS, config.AUTO_KEYWORDS)

        # Update ChromaDB for annotated chunks
        for c in batch:
            q_text = "\n".join(c.questions) if c.questions else " "
            k_text = " ".join(c.keywords) if c.keywords else " "
            emb_q = embedder([q_text])
            emb_k = embedder([k_text])

            try:
                engine._retriever._col_questions.delete(ids=[c.id])
            except Exception:
                pass
            try:
                engine._retriever._col_keywords.delete(ids=[c.id])
            except Exception:
                pass

            engine._retriever._col_questions.add(
                ids=[c.id],
                embeddings=emb_q,
                metadatas=[{"doc_name": c.doc_name, "position": c.position}],
            )
            engine._retriever._col_keywords.add(
                ids=[c.id],
                embeddings=emb_k,
                metadatas=[{"doc_name": c.doc_name, "position": c.position}],
            )

            annotated += 1

        print(f"  {annotated}/{len(to_annotate)} ({c.doc_name} batch)")

    # Rebuild ES if available
    if engine._retriever._es_available:
        engine._retriever._es.index_chunks(list(engine._retriever._chunks.values()))

    print(f"\nDone! {annotated} chunks annotated.")


if __name__ == "__main__":
    asyncio.run(main())
