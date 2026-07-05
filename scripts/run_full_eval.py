"""Full RAGine evaluation: retrieval → rerank → generation.

Produces a three-level evaluation report against golden.json:

  Level 1 - Retrieval:        hybrid fusion (vector + keyword)
  Level 2 - Rerank:           CrossEncoder re-scoring
  Level 3 - Generation:       LLM answer with citations

Usage:
  python scripts/run_full_eval.py
"""
from __future__ import annotations

import sys, json, math, asyncio
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine
from ragine.reranker import rerank

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "ragine_data" / "golden.json"
REPORT_PATH = Path(__file__).resolve().parent.parent / "ragine_data" / "full_eval_report.json"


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


def count_rank_improvements(l1_ids: list[str], l2_ids: list[str]) -> dict:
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

    # Per-query result collectors
    results_l1 = []    # retrieval
    results_l2 = []    # rerank
    results_l3 = []    # generation
    per_doc_l1: dict[str, list] = defaultdict(list)
    per_doc_l2: dict[str, list] = defaultdict(list)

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
        try:
            search_results = engine._retriever.search(query, top_k=10)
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

        # ── Level 3: Generation ──
        try:
            answer = await engine.query(query)
            answer_text = answer.content
            cited_chunks = {c.chunk_id for c in answer.sources}
            confidence = answer.confidence

            # Citation metrics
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

    # ── Save report ──
    report = {
        "indexed_chunks": total_indexed,
        "num_queries": len(results_l1),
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
        "per_query": [
            {
                "qid": r1["qid"],
                "query": r1["query"],
                "source_doc": r1["source_doc"],
                "level1_retrieval": {k: r1[k] for k in ("P@3","P@5","R@5","R@10","MRR","nDCG@5")
                                     if k in r1},
                "level2_rerank": {k: r2.get(k) for k in ("P@3","P@5","R@5","MRR","nDCG@5")
                                  if r2.get(k) is not None},
                "level2_rank_changes": r2.get("rank_changes", {}),
                "level3_generation": r3,
            }
            for r1, r2, r3 in zip(results_l1, results_l2, results_l3)
        ],
        "per_document": {
            doc.replace(".md", ""): {
                "L1_P@3": sum(r["P@3"] for r in rows) / len(rows),
                "L2_P@3": sum(r["P@3"] for r in per_doc_l2.get(doc, [{}] * len(rows))[:len(rows)]) / len(rows) if per_doc_l2.get(doc) else 0,
                "n_queries": len(rows),
            }
            for doc, rows in sorted(per_doc_l1.items())
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  Full report saved to {REPORT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
