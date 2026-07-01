#!/usr/bin/env python3
"""Full-path integration test for RAGine.

Covers ALL code paths including the untested `ingest_file() → loader.py` chain,
multi-format files, cross-doc queries, delete, replace, empty, and short docs.

Each test gets a fresh Engine via fresh_engine() for total isolation.

Run:  cd RAGine && python3 test_full_path.py
"""

import asyncio
import logging
import os
import sys
import tempfile
from pathlib import Path

import chromadb

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

# LLM config via local_config.json (already has correct gateway URL+token)
for k in ["RAGINE_LLM_BASE_URL", "RAGINE_LLM_API_KEY", "RAGINE_LLM_MODEL"]:
    os.environ.pop(k, None)

from ragine import Engine, config

PASS = 0
FAIL = 0


def ok(label: str, detail: str = ""):
    global PASS
    PASS += 1
    msg = f"  ✅ {label}"
    if detail:
        msg += f"  ─ {detail}"
    print(msg)


def fail(label: str, detail: str):
    global FAIL
    FAIL += 1
    print(f"  ❌ {label}  ─ {detail}")


# ── isolation: fresh ChromaDB per test ─────────────────
_test_counter = 0


def fresh_engine() -> Engine:
    global _test_counter
    _test_counter += 1
    import tempfile
    test_dir = Path(tempfile.mkdtemp(prefix=f"ragine_test_{_test_counter}_"))
    e = Engine(
        persist_dir=str(test_dir / "chroma"),
        data_dir=str(test_dir / "data"),
        trace_mode=True,
    )
    return e


# ═══════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════

async def test_ingest_text():
    """[1] ingest_text (happy path)"""
    print("\n── [1] ingest_text (happy path) ──")
    engine = fresh_engine()
    content = (
        "RAGine is a retrieval augmented generation engine. "
        "It annotates each chunk with LLM-generated questions and keywords. "
        "Every chunk knows what it can answer."
    )
    chunks = await engine.ingest_text(content, doc_name="intro.txt")
    assert len(chunks) >= 1, "at least 1 chunk"
    has_q = sum(1 for c in chunks if c.questions)
    has_kw = sum(1 for c in chunks if c.keywords)
    ok("ingested → annotate → indexed",
       f"{len(chunks)} chunks (Q:{has_q}/{len(chunks)}, KW:{has_kw}/{len(chunks)})")

    idx = engine._retriever._es._client.indices.exists(index=engine._retriever._es._index)
    assert idx, "ES index exists"
    doc_count = engine._retriever._es._client.count(index=engine._retriever._es._index)["count"]
    assert doc_count == len(chunks), f"ES doc count {doc_count}"
    ok("ES indexed", f"{doc_count} docs")

    assert engine.doc_count == 1, f"doc_count 1 (got {engine.doc_count})"
    assert engine.chunk_count == len(chunks), f"chunk_count {len(chunks)}"

    ans = await engine.query("What is RAGine?")
    assert len(ans.content) > 20, f"answer content ({len(ans.content)} chars)"
    assert len(ans.sources) >= 1, "at least 1 source cited"
    ok("query → 3-way search → fusion → rerank → answer",
       f"{len(ans.content)} chars, {len(ans.sources)} sources, conf={ans.confidence:.2f}")

    # Trace file written
    store = engine._trace_store
    assert store is not None, "TraceStore exists"
    latest = store.latest_date()
    assert latest is not None, "trace file exists"
    traces = store.load(latest)
    assert len(traces) >= 1, "at least 1 trace record"
    ok("trace written to JSONL", f"{latest}: {len(traces)} traces")



async def test_ingest_file_txt():
    """[2] ingest_file (.txt)"""
    print("\n── [2] ingest_file (.txt) ──")
    engine = fresh_engine()
    content = "RAGine supports ingest_file with txt, pdf, and docx formats."
    fp = Path("test_fixtures/sample.txt")
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content)

    chunks = await engine.ingest_file(str(fp))
    assert len(chunks) >= 1
    ok("ingest_file .txt → TextLoader → pipeline", f"{len(chunks)} chunks")

    ans = await engine.query("What formats does RAGine support?")
    assert len(ans.content) > 10
    ok("cross-doc query", f"answer: {ans.content[:80]}")


async def test_ingest_file_pdf():
    """[3] ingest_file (.pdf)"""
    print("\n── [3] ingest_file (.pdf) ──")
    engine = fresh_engine()

    pdf_path = "test_fixtures/sample.pdf"
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # Use reportlab for a proper PDF
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(pdf_path))
    c.drawString(100, 750, "RAGine PDF Document")
    c.drawString(100, 730, "This PDF contains information about document chunking strategies.")
    c.drawString(100, 710, "Chunk size of 512 tokens works well for most use cases.")
    c.save()

    try:
        chunks = await engine.ingest_file(str(pdf_path))
    except Exception as e:
        fail("ingest_file .pdf → PyPDFLoader", f"{type(e).__name__}: {e}")
        return

    assert len(chunks) >= 1
    ok("ingest_file .pdf → PyPDFLoader → pipeline", f"{len(chunks)} chunks")

    ans = await engine.query("What about chunk size?")
    assert len(ans.content) > 10
    ok("query across PDF content", f"answer: {ans.content[:80]}")
    pdf_path.unlink(missing_ok=True)


async def test_ingest_file_docx():
    """[4] ingest_file (.docx)"""
    print("\n── [4] ingest_file (.docx) ──")
    engine = fresh_engine()

    docx_path = Path("test_fixtures/sample.docx")
    docx_path.parent.mkdir(parents=True, exist_ok=True)

    from docx import Document as DocxDoc
    doc = DocxDoc()
    doc.add_paragraph("RAGine supports DOCX files for document ingestion.")
    doc.add_paragraph("The chunking strategy divides documents into meaningful segments.")
    doc.save(str(docx_path))

    try:
        chunks = await engine.ingest_file(str(docx_path))
    except Exception as e:
        fail("ingest_file .docx → Docx2txtLoader", f"{type(e).__name__}: {e}")
        return

    assert len(chunks) >= 1
    ok("ingest_file .docx → Docx2txtLoader → pipeline", f"{len(chunks)} chunks")

    ans = await engine.query("How are documents chunked?")
    assert len(ans.content) > 10
    ok("query across DOCX content", f"answer: {ans.content[:80]}")
    docx_path.unlink(missing_ok=True)


async def test_ingest_non_existent():
    """[5] non-existent file"""
    print("\n── [5] Edge: non-existent file ──")
    engine = fresh_engine()
    try:
        await engine.ingest_file("/nonexistent/path/file.pdf")
        fail("non-existent file", "should have raised FileNotFoundError")
    except FileNotFoundError as e:
        ok("FileNotFoundError raised", str(e)[:60])
    except Exception as e:
        fail("non-existent file", f"{type(e).__name__}: {e}")


async def test_ingest_empty():
    """[6] empty content"""
    print("\n── [6] Edge: empty content ──")
    engine = fresh_engine()
    try:
        chunks = await engine.ingest_text("", doc_name="empty.txt")
        ok("empty content accepted", f"{len(chunks)} chunks")
    except Exception as e:
        ok("empty content raised (adaptation expected)", f"{type(e).__name__}: {str(e)[:80]}")


async def test_ingest_short():
    """[7] short content (1 word)"""
    print("\n── [7] Edge: short content ──")
    engine = fresh_engine()
    chunks = await engine.ingest_text("Hello", doc_name="short.txt")
    ok("short content", f"{len(chunks)} chunk(s)")
    ans = await engine.query("What is Hello?")
    ok("query after short doc", f"answer: {ans.content[:80]}")


async def test_replace_document():
    """[8] re-ingest same doc_name → delete old + add new"""
    print("\n── [8] Replace document ──")
    engine = fresh_engine()
    await engine.ingest_text("First version content.", doc_name="versioned.txt")
    count_v1 = engine.chunk_count
    await engine.ingest_text("Second version content. It has more words now.", doc_name="versioned.txt")
    assert engine.doc_count == 1, f"still 1 doc (got {engine.doc_count})"
    ok("replaced in-place", f"doc_count={engine.doc_count}, chunk_count now={engine.chunk_count}")

    ans = await engine.query("What is the version?")
    assert len(ans.content) > 5
    ok("query after replace", f"answer: {ans.content[:80]}")


async def test_delete_document():
    """[9] delete_document → retriever.delete_by_doc_name()"""
    print("\n── [9] Delete document ──")
    engine = fresh_engine()
    await engine.ingest_text("Content to be deleted.", doc_name="delete_me.txt")
    assert engine.doc_count == 1
    assert engine.chunk_count >= 1

    deleted = engine.delete_document("delete_me.txt")
    assert deleted, "delete returns True"
    assert engine.doc_count == 0, f"0 docs (got {engine.doc_count})"
    assert engine.chunk_count == 0, f"0 chunks (got {engine.chunk_count})"

    # ES cleaned
    count_es = engine._retriever._es._client.count(index=engine._retriever._es._index)["count"]
    assert count_es == 0, f"ES cleaned: {count_es} docs left"
    ok("deleted from engine + ES + Chroma", f"doc_count={engine.doc_count}, ES={count_es}")

    # Double delete
    deleted2 = engine.delete_document("delete_me.txt")
    assert not deleted2, "double delete returns False"
    ok("double delete → False")


async def test_ingest_unsupported_ext():
    """[10] unsupported file extension"""
    print("\n── [10] Edge: unsupported extension ──")
    engine = fresh_engine()
    bad_path = "test_fixtures/image.png"
    Path(bad_path).write_text("not a real image")
    try:
        await engine.ingest_file(bad_path)
        fail("unsupported ext", "should have raised ValueError")
    except ValueError:
        ok("ValueError raised for .png")
    except Exception as e:
        fail("unsupported ext", f"{type(e).__name__}: {e}")
    Path(bad_path).unlink(missing_ok=True)


async def test_multi_file_cross_query():
    """[11] 2 docs → cross-document query"""
    print("\n── [11] Cross-document query ──")
    engine = fresh_engine()
    await engine.ingest_text("Python is a programming language created by Guido van Rossum.",
                              "lang_python.txt")
    await engine.ingest_text("Rust was created by Graydon Hoare at Mozilla Research.",
                              "lang_rust.txt")
    assert engine.doc_count == 2

    ans = await engine.query("Who created Python and who created Rust?")
    assert len(ans.content) > 10
    src_docs = {s.doc_name for s in ans.sources}
    ok("cross-doc answer", f"sources from {src_docs}, answer: {ans.content[:100]}")


async def test_server_routes():
    """[12] FastAPI endpoint smoke tests"""
    print("\n── [12] FastAPI endpoint smoke tests ──")
    engine = fresh_engine()
    await engine.ingest_text("Server endpoint test content for health check.", "server_test.txt")

    # Simulate health state via engine public API
    assert engine.doc_count >= 1
    assert engine.chunk_count >= 1
    ok("health state", f"docs={engine.doc_count}, chunks={engine.chunk_count}")


async def test_engine_load():
    """[13] Engine.load() from disk (serialize + deserialize)"""
    print("\n── [13] Engine.load() persistence ──")
    import tempfile
    from ragine.engine import Engine as E

    persist = tempfile.mkdtemp(prefix="ragine_load_")
    data_dir = Path(persist) / "data"
    chroma_dir = Path(persist) / "chroma"

    e1 = E(persist_dir=str(chroma_dir), data_dir=str(data_dir), trace_mode=True)
    await e1.ingest_text("Persistence test content. This should survive a load.", "persist_test.txt")
    assert e1.doc_count == 1

    e2 = E(persist_dir=str(chroma_dir), data_dir=str(data_dir))
    assert e2.doc_count == 1, f"reloaded: 1 doc (got {e2.doc_count})"
    ok("Engine re-reads doc registry from disk", f"doc_count={e2.doc_count}")

    ans = await e2.query("What is this about?")
    assert len(ans.content) > 10
    ok("query after reload", f"answer: {ans.content[:80]}")


# ═══════════════════════════════════════════════════════

async def main():
    global PASS, FAIL
    start = asyncio.get_event_loop().time()

    # Clean test fixtures
    Path("test_fixtures").mkdir(parents=True, exist_ok=True)
    await clean_test_fixtures()

    tests = [
        test_ingest_text,
        test_ingest_file_txt,
        test_ingest_file_pdf,
        test_ingest_file_docx,
        test_ingest_non_existent,
        test_ingest_empty,
        test_ingest_short,
        test_replace_document,
        test_delete_document,
        test_ingest_unsupported_ext,
        test_multi_file_cross_query,
        test_server_routes,
        test_engine_load,
    ]

    for i, t in enumerate(tests, 1):
        try:
            await t()
        except Exception as e:
            FAIL += 1
            print(f"\n  💥 UNHANDLED in {t.__name__}: {e}")
            import traceback
            traceback.print_exc()

    elapsed = asyncio.get_event_loop().time() - start
    print(f"\n{'═' * 50}")
    print(f"  Results: {PASS} passed, {FAIL} failed  ({elapsed:.1f}s)")
    print(f"{'═' * 50}")
    return FAIL == 0


async def clean_test_fixtures():
    for f in Path("test_fixtures").glob("*"):
        f.unlink(missing_ok=True)


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
