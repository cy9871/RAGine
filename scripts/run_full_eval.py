"""Full RAGine evaluation: retrieval → rerank → generation.

Produces a three-level evaluation report against golden.json:

  Level 1 - Retrieval:        hybrid fusion (vector + keyword)
  Level 2 - Rerank:           CrossEncoder re-scoring
  Level 3 - Generation:       LLM answer with citations

Usage:
  python scripts/run_full_eval.py
"""
from __future__ import annotations

import sys, json, math, asyncio, os
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine
from ragine.reranker import rerank

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "ragine_data" / "golden.json"
REPORTS_DIR = ROOT / "ragine_data" / "eval_reports"
INDEX_PATH = REPORTS_DIR / "index.json"


# ── metric helpers ───────────────────────────────────────────────────────

def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    hits = sum(1 for cid in top if cid in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    hits = sum(1 for cid in top if cid in relevant)
    return hits / len(relevant) if relevant else 0.0


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    dcg = 0.0
    for i, cid in enumerate(top, 1):
        rel = 1.0 if cid in relevant else 0.0
        dcg += rel / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def compute_metrics(retrieved: list[str], relevant: set[str]) -> dict:
    """Return dict of P@3, P@5, R@5, R@10, MRR, nDCG@5."""
    return {
        "P@3":    precision_at_k(retrieved, relevant, 3),
        "P@5":    precision_at_k(retrieved, relevant, 5),
        "R@5":    recall_at_k(retrieved, relevant, 5),
        "R@10":   recall_at_k(retrieved, relevant, 10),
        "MRR":    mrr(retrieved, relevant),
        "nDCG@5": ndcg_at_k(retrieved, relevant, 5),
    }


# ── detail builder (for per-query trace in report) ───────────────────────

def _build_detail(trace, search_results, l2_ids, chunks):
    """Extract key intermediate results from traced search + rerank."""
    detail = {}
    if trace is None:
        return detail

    # ── Helper: safely get attr from dataclass or dict ──
    def _sg(obj, key, default=None):
        if hasattr(obj, key):
            return getattr(obj, key)
        if isinstance(obj, dict):
            return obj.get(key, default)
        return default

    # 1) semantic — three vector columns
    sem = _sg(trace, "semantic")
    if sem:
        detail["semantic"] = {}
        for key in ("content_hits", "question_hits", "keyword_hits"):
            hits_raw = _sg(sem, key, [])
            detail["semantic"][key] = []
            for h in hits_raw:
                detail["semantic"][key].append({
                    "chunk_id": _sg(h, "chunk_id", ""),
                    "similarity": _sg(h, "similarity", 0.0),
                    "content_preview": _sg(h, "content_preview", "")[:120],
                    "doc_name": _sg(h, "doc_name", ""),
                })

    # 2) keyword — ES hits
    kw = _sg(trace, "keyword")
    if kw:
        kw_hits = _sg(kw, "hits", [])
        detail["keyword"] = {
            "backend": _sg(kw, "backend", "?"),
            "hits": []
        }
        for h in kw_hits:
            detail["keyword"]["hits"].append({
                "chunk_id": _sg(h, "chunk_id", ""),
                "es_score": _sg(h, "es_score", 0.0),
                "content_preview": _sg(h, "content_preview", "")[:120],
                "doc_name": _sg(h, "doc_name", ""),
            })

    # 3) fusion — top 10
    fusion = _sg(trace, "fusion", [])
    detail["fusion"] = []
    for h in fusion[:10]:
        detail["fusion"].append({
            "rank": getattr(h, "rank", len(detail["fusion"]) + 1),
            "chunk_id": getattr(h, "chunk_id", ""),
            "vector_score": getattr(h, "vector_score", 0.0),
            "keyword_score": getattr(h, "keyword_score", 0.0),
            "fused_score": getattr(h, "fused_score", 0.0),
            "doc_name": getattr(h, "doc_name", ""),
            "content_preview": getattr(h, "content_preview", "")[:120],
        })

    # 4) rerank — top 5 with rank changes
    search_results_list = [r for r in search_results]
    detail["rerank"] = []
    l1_ids = [r.chunk.id for r in search_results]
    for i, cid in enumerate(l2_ids[:5]):
        chunk = chunks.get(cid)
        score_before = 1.0
        for r in search_results:
            if r.chunk.id == cid:
                score_before = r.score
                break
        detail["rerank"].append({
            "rank": i + 1,
            "chunk_id": cid,
            "score_before": score_before,
            "score_after": 1.0 / (i + 1),
            "doc_name": chunk.doc_name if chunk else "",
            "content_preview": chunk.content[:120] if chunk and chunk.content else "",
        })

    return detail


def count_rank_improvements(l1_ids, l2_ids):
    """Compare retrieval vs rerank ordering for relevant docs."""
    improvements = 0
    regressions = 0
    unchanged = 0

    # Score each position: 1 if relevant at position i, 0 otherwise
    # Improvement = a relevant doc moved up (better position)
    for i, cid in enumerate(l2_ids):
        if cid in l1_ids:
            old_rank = l1_ids.index(cid)
            new_rank = i
            if new_rank < old_rank:
                improvements += 1
            elif new_rank > old_rank:
                regressions += 1
            else:
                unchanged += 1

    return {
        "improvements": improvements,
        "regressions": regressions,
        "unchanged": unchanged,
    }


def ranking_change_rate(l1_ids, l2_ids):
    """How many docs changed rank position (absolute delta)."""
    total_delta = 0
    max_possible = 0
    for i, cid in enumerate(l2_ids[:10]):
        if cid in l1_ids:
            old = l1_ids.index(cid)
            total_delta += abs(old - i)
            max_possible += max(old, i)
    return {
        "total_rank_delta": total_delta,
        "max_possible_delta": max_possible,
        "change_rate": total_delta / max_possible if max_possible > 0 else 0,
    }


# ── main ─────────────────────────────────────────────────────────────────

async def main():
    # Load golden data
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)

    engine = Engine(eval_mode=True)
    all_chunks = set(engine._retriever._chunk_ids)
    total_indexed = len(all_chunks)
    print(f"Indexed chunks: {total_indexed}")
    print(f"Golden queries: {len(golden)}\n")

    results_l1 = []    # retrieval
    results_l2 = []    # rerank
    results_l3 = []    # generation
    details_all = []   # full trace per query
    per_doc_l1: dict[str, list] = defaultdict(list)
    per_doc_l2: dict[str, list] = defaultdict(list)

    # Optionally limit to fewer queries for fast iteration
    eval_limit = int(os.environ.get("EVAL_LIMIT", "0"))
    if eval_limit > 0:
        golden = golden[:eval_limit]
        print(f"(limited to {eval_limit} queries)")

    for entry in golden:
        qid = entry["id"]
        query = entry["query"]
        relevant = set(entry["relevant_chunk_ids"])
        reference_answer = entry.get("reference_answer", "")
        source_doc = entry["source_doc"]

        # Filter out chunk IDs that don't exist in the index
        relevant_in_index = relevant & all_chunks
        if not relevant_in_index:
            print(f"  [{qid}] SKIP: no relevant chunks in index")
            continue

        # ── Level 1: Retrieval (hybrid fusion) ──
        trace = None
        try:
            search_results, trace = engine._retriever.search_traced(query, top_k=10)
            l1_ids = [r.chunk.id for r in search_results]
        except Exception as e:
            print(f"  [{qid}] L1 SEARCH ERROR: {e}")
            l1_ids = []

        row_l1 = compute_metrics(l1_ids, relevant_in_index)
        results_l1.append({**row_l1, "qid": qid, "query": query, "source_doc": source_doc})
        per_doc_l1[source_doc].append(row_l1)

        # ── Level 2: Rerank ──
        try:
            # Wrap SearchResult list for reranker
            reranked = await rerank(query, search_results, top_n=5)
            l2_ids = [r.chunk.id for r in reranked]
        except Exception as e:
            print(f"  [{qid}] L2 RERANK ERROR: {e}")
            l2_ids = l1_ids  # fallback

        row_l2 = compute_metrics(l2_ids, relevant_in_index)
        row_l2["rank_changes"] = count_rank_improvements(l1_ids, l2_ids)
        row_l2["rank_change_rate"] = ranking_change_rate(l1_ids, l2_ids)
        results_l2.append({**row_l2, "qid": qid, "query": query, "source_doc": source_doc})
        per_doc_l2[source_doc].append(row_l2)

        # ── Build detail trace ──
        detail = {}
        if trace:
            detail = _build_detail(trace, search_results, l2_ids, engine._retriever._chunks)

        # ── Level 3: Generation ──
        try:
            answer = await engine.query(query)
            answer_text = answer.content
            cited_chunks = {c.chunk_id for c in answer.sources}
            confidence = answer.confidence

            # add generation info to detail
            detail["generation"] = {
                "answer": answer_text[:500],
                "confidence": confidence,
                "citations": [
                    {"chunk_id": c.chunk_id, "doc_name": c.doc_name,
                     "excerpt": c.content[:150] if hasattr(c, 'content') else (engine._retriever._chunks.get(c.chunk_id, None) and engine._retriever._chunks[c.chunk_id].content[:150] or "")}
                    for c in answer.sources
                ],
                "total_cited": len(answer.sources),
            }

            cited_in_relevant = cited_chunks & relevant_in_index
            citation_precision = len(cited_in_relevant) / len(cited_chunks) if cited_chunks else 0.0
            citation_recall    = len(cited_in_relevant) / len(relevant_in_index) if relevant_in_index else 0.0
        except Exception as e:
            print(f"  [{qid}] L3 GENERATION ERROR: {e}")
            answer_text = ""
            cited_chunks = set()
            confidence = 0.0
            citation_precision = 0.0
            citation_recall = 0.0

        row_l3 = {
            "answer_length": len(answer_text),
            "confidence": confidence,
            "n_citations": len(cited_chunks),
            "n_relevant_chunks": len(relevant_in_index),
            "citation_precision": citation_precision,
            "citation_recall": citation_recall,
            "cited_chunk_ids": list(cited_chunks),
        }
        results_l3.append({**row_l3, "qid": qid, "query": query, "source_doc": source_doc})
        details_all.append({"qid": qid, **detail})

        # ── Print per-query line ──
        def fmt(r, prefix=""):
            return (f"  {prefix}P@3={r['P@3']:.3f} P@5={r['P@5']:.3f} "
                    f"MRR={r['MRR']:.3f}")
        print(f"  [{qid}] L1: {fmt(row_l1)}")
        print(f"         L2: {fmt(row_l2)}  "
              f"improve={row_l2['rank_changes']['improvements']} "
              f"regress={row_l2['rank_changes']['regressions']}")
        print(f"         L3: cite_prec={row_l3['citation_precision']:.3f} "
              f"cite_recall={row_l3['citation_recall']:.3f} "
              f"conf={row_l3['confidence']:.2f} "
              f"cites={row_l3['n_citations']} "
              f"len={row_l3['answer_length']}")

    # ── SUMMARY ──
    if not results_l1:
        print("\nNo results to summarize.")
        return

    avg_l1 = {k: sum(r[k] for r in results_l1) / len(results_l1)
              for k in ("P@3", "P@5", "R@5", "R@10", "MRR", "nDCG@5")}
    avg_l2 = {k: sum(r[k] for r in results_l2) / len(results_l2)
              for k in ("P@3", "P@5", "R@5", "R@10", "MRR", "nDCG@5")}
    avg_l3 = {
        "citation_precision": sum(r["citation_precision"] for r in results_l3) / len(results_l3),
        "citation_recall":    sum(r["citation_recall"] for r in results_l3) / len(results_l3),
        "avg_confidence":     sum(r["confidence"] for r in results_l3) / len(results_l3),
        "avg_citations":      sum(r["n_citations"] for r in results_l3) / len(results_l3),
        "avg_answer_length":  sum(r["answer_length"] for r in results_l3) / len(results_l3),
    }

    # Aggregate rank changes
    total_improve = sum(r["rank_changes"]["improvements"] for r in results_l2)
    total_regress = sum(r["rank_changes"]["regressions"] for r in results_l2)
    total_unchanged = sum(r["rank_changes"]["unchanged"] for r in results_l2)
    total_ranked = total_improve + total_regress + total_unchanged

    print(f"\n{'='*72}")
    print(f"  THREE-LEVEL EVALUATION REPORT")
    print(f"  Golden queries: {len(results_l1)}  Indexed chunks: {total_indexed}")
    print(f"{'='*72}")
    print(f"  Level 1 — Retrieval (hybrid fusion, top-10):")
    print(f"    P@3={avg_l1['P@3']:.3f}   P@5={avg_l1['P@5']:.3f}  "
          f"R@5={avg_l1['R@5']:.3f}  R@10={avg_l1['R@10']:.3f}  "
          f"MRR={avg_l1['MRR']:.3f}  nDCG@5={avg_l1['nDCG@5']:.3f}")
    print(f"  Level 2 — Rerank (CrossEncoder, top-5):")
    print(f"    P@3={avg_l2['P@3']:.3f}   P@5={avg_l2['P@5']:.3f}  "
          f"R@5={avg_l2['R@5']:.3f}  MRR={avg_l2['MRR']:.3f}  nDCG@5={avg_l2['nDCG@5']:.3f}")
    if total_ranked > 0:
        print(f"    Rank changes: +{total_improve} ✓  -{total_regress} ✗  "
              f"={total_unchanged} —  ({total_improve/total_ranked*100:.0f}% improved)")
    print(f"  Level 3 — Generation:")
    print(f"    Citation precision={avg_l3['citation_precision']:.3f}  "
          f"Citation recall={avg_l3['citation_recall']:.3f}")
    print(f"    Avg confidence={avg_l3['avg_confidence']:.2f}  "
          f"Avg citations={avg_l3['avg_citations']:.1f}  "
          f"Avg answer length={avg_l3['avg_answer_length']:.0f} chars")

    # ── Per-doc breakdown ──
    print(f"\n  ─── Per Document ───")
    for doc in sorted(per_doc_l1):
        l1_rows = per_doc_l1[doc]
        l2_rows = per_doc_l2.get(doc, [])
        short = doc.replace(".md", "")
        l1_p3 = sum(r["P@3"] for r in l1_rows) / len(l1_rows)
        l2_p3 = sum(r["P@3"] for r in l2_rows) / len(l2_rows) if l2_rows else 0
        print(f"    {short}: L1 P@3={l1_p3:.3f}  L2 P@3={l2_p3:.3f}  ({len(l1_rows)} queries)")

    # ── Missed queries ──
    print(f"\n  ─── Queries with L2 P@3=0 (rerank missed) ───")
    missed_l2 = [r for r in results_l2 if r.get("P@3", 0) == 0]
    if missed_l2:
        for r in missed_l2:
            print(f"    [{r['qid']}] {r['query'][:60]}...")
    else:
        print("    (none)")

    # ── Save report as timestamped file ──
    from datetime import datetime
    now = datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S")

    per_query = []
    for r1, r2, r3, d in zip(results_l1, results_l2, results_l3, details_all):
        per_query.append({
            "qid": r1["qid"],
            "query": r1["query"],
            "source_doc": r1["source_doc"],
            "level1_retrieval": {k: r1[k] for k in ("P@3","P@5","R@5","R@10","MRR","nDCG@5")
                                 if k in r1},
            "level2_rerank": {k: r2.get(k) for k in ("P@3","P@5","R@5","MRR","nDCG@5")
                              if r2.get(k) is not None},
            "level2_rank_changes": r2.get("rank_changes", {}),
            "level3_generation": r3,
            "details": d,
        })

    # Per-doc from all queries
    per_doc_summary = defaultdict(list)
    for q in per_query:
        per_doc_summary[q["source_doc"]].append(q["level1_retrieval"])

    report = {
        "meta": {
            "timestamp": now.isoformat(),
            "id": ts,
            "indexed_chunks": total_indexed,
            "num_queries": len(per_query),
            "eval_limit": eval_limit or len(per_query),
        },
        "summary": {
            "retrieval": avg_l1,
            "rerank": avg_l2,
            "generation": avg_l3,
            "rank_changes": {
                "total_improve": total_improve,
                "total_regress": total_regress,
                "total_unchanged": total_unchanged,
                "improve_rate": total_improve / total_ranked if total_ranked > 0 else 0,
            },
        },
        "per_query": per_query,
        "per_document": {
            doc.replace(".md", ""): {
                "L1_P@3": sum(r["P@3"] for r in rows) / len(rows),
                "n_queries": len(rows),
            }
            for doc, rows in sorted(per_doc_summary.items())
        },
    }

    REPORT_PATH = REPORTS_DIR / f"report_{ts}.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  Report saved to {REPORT_PATH}")

    # ── Update index ──
    index_entry = {
        "id": ts,
        "timestamp": now.isoformat(),
        "date": now.strftime("%Y-%m-%d %H:%M"),
        "num_queries": len(per_query),
        "indexed_chunks": total_indexed,
        "summary_snapshot": {
            "L1_P@3": round(avg_l1["P@3"], 3),
            "L1_MRR": round(avg_l1["MRR"], 3),
            "L2_P@3": round(avg_l2["P@3"], 3),
            "L2_MRR": round(avg_l2["MRR"], 3),
            "L3_cite_precision": round(avg_l3.get("citation_precision", 0), 3),
            "L3_cite_recall": round(avg_l3.get("citation_recall", 0), 3),
        },
    }
    if INDEX_PATH.exists():
        index = json.loads(INDEX_PATH.read_text())
    else:
        index = []
    index.append(index_entry)
    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2))
    print(f"  Index updated: {INDEX_PATH} ({len(index)} reports)")

    # Also write a symlink to the latest report_path for backward compat
    latest_path = REPORTS_DIR.parent / "full_eval_report.json"
    try:
        latest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(main())
