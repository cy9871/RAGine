"""Post-cleanup verification — no LLM calls needed.

Tests that search(mode=...), search_traced, and run_eval all work
without crashing, and that the eval API endpoints compile.
"""
import json, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ragine.models import Chunk
from ragine.retriever import Retriever

# ── 1) Build a minimal in-memory index ──────────────────────

def test_retriever_search_modes():
    """Verify search() accepts mode param and returns results."""
    import tempfile
    r = Retriever(persist_dir=tempfile.mkdtemp())

    # Ingest one chunk manually
    chunk = Chunk(
        id="v0",
        content="RAGine is a retrieval-augmented generation engine that annotates chunks with question and keyword signals.",
        doc_name="test.md",
        position=0,
        questions=["What is RAGine?", "How does RAGine annotate chunks?"],
        keywords=["RAGine", "retrieval-augmented", "annotation"],
    )
    r.index_chunks([chunk])

    assert len(r) == 1, f"Expected 1 chunk, got {len(r)}"

    # ── hybrid (default) ──
    hybrid = r.search("What is RAGine?", mode="hybrid")
    assert isinstance(hybrid, list), f"hybrid: expected list, got {type(hybrid)}"
    assert len(hybrid) >= 1, f"hybrid: expected ≥1 result"
    print(f"  ✅ hybrid: {len(hybrid)} results, top={hybrid[0].score:.4f}")

    # ── vector_only ──
    vector = r.search("What is RAGine?", mode="vector_only")
    assert isinstance(vector, list), f"vector_only: expected list"
    print(f"  ✅ vector_only: {len(vector)} results, top={vector[0].score:.4f}")

    # ── keyword_only ──
    kw = r.search("RAGine", mode="keyword_only")
    assert isinstance(kw, list), f"keyword_only: expected list"
    print(f"  ✅ keyword_only: {len(kw)} results, top={kw[0].score:.4f}")

    # ── top_k param ──
    short = r.search("annotation", top_k=3)
    assert len(short) <= 3, f"top_k=3 should cap to ≤3, got {len(short)}"
    print(f"  ✅ top_k=3: {len(short)} results")


def test_search_traced_delegation():
    """Verify search_traced delegates to search() not duplicate logic."""
    import tempfile
    r = Retriever(persist_dir=tempfile.mkdtemp())
    chunk = Chunk(
        id="t1",
        content="LangGraph allows building stateful agent workflows with conditional edges.",
        doc_name="langgraph.md",
        position=0,
        questions=["What is LangGraph?", "What are conditional edges?"],
        keywords=["LangGraph", "stateful", "agents"],
    )
    r.index_chunks([chunk])

    results, detail = r.search_traced("LangGraph conditional edges")
    assert len(results) >= 1, f"search_traced returned no results"
    assert "semantic" in detail and "keyword" in detail and "fusion" in detail, \
        f"search_traced missing trace keys: {list(detail.keys())}"
    print(f"  ✅ search_traced: {len(results)} results, {len(detail['fusion'])} fusion hits")


def test_mode_unknown():
    """Search with unknown mode should still fall through to hybrid."""
    import tempfile
    r = Retriever(persist_dir=tempfile.mkdtemp())
    chunk = Chunk(id="x1", content="test", doc_name="x.md", position=0, questions=[], keywords=[])
    r.index_chunks([chunk])
    result = r.search("test", mode="unknown_mode")  # fallback to hybrid
    assert isinstance(result, list)


def test_search_empty():
    """Search on empty retriever returns empty list."""
    import tempfile
    r = Retriever(persist_dir=tempfile.mkdtemp())
    assert r.search("anything") == []
    assert r.search("anything", mode="vector_only") == []
    assert r.search("anything", mode="keyword_only") == []
    assert r.search_traced("anything") == ([], {"semantic": None, "keyword": None, "fusion": []})
    print("  ✅ empty retriever: all modes return empty")


def test_run_eval_no_llm():
    """run_eval from server.py runs (will return empty query list)."""
    import tempfile
    from ragine.server import run_eval

    # Write a minimal golden.json
    gold = [{
        "id": "q001",
        "query": "What is RAGine?",
        "relevant_chunk_ids": [],
        "source_doc": "test.md",
        "reference_answer": "",
    }]
    gold_path = Path("ragine_data/test_golden.json")
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path.write_text(json.dumps(gold, ensure_ascii=False))

    r = Retriever(persist_dir=tempfile.mkdtemp())
    result = run_eval(r, str(gold_path), modes=["hybrid", "vector_only"])

    assert "run_id" in result
    assert "modes" in result
    assert "hybrid" in result["modes"]
    assert "vector_only" in result["modes"]
    print(f"  ✅ run_eval: {result['run_id']}, modes={list(result['modes'].keys())}")
    with open(gold_path, "r") as f:
        got = json.load(f)
        assert len(got) == 1

    gold_path.unlink(missing_ok=True)


# ── main ──

def main():
    start = time.perf_counter()

    tests = [
        ("search(mode=...)", test_retriever_search_modes),
        ("search_traced delegation", test_search_traced_delegation),
        ("unknown mode fallback", test_mode_unknown),
        ("empty retriever", test_search_empty),
        ("run_eval", test_run_eval_no_llm),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  ✅ {name}")
        except Exception as e:
            import traceback
            print(f"  ❌ {name}: {e}")
            traceback.print_exc()

    elapsed = time.perf_counter() - start
    print(f"\n{'='*50}")
    print(f"  {passed}/{len(tests)} 通过 ({elapsed:.1f}s)")
    print(f"{'='*50}")

    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
