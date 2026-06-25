"""Evaluate RAGine against golden.json."""
from __future__ import annotations

import sys, json, math
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "ragine_data" / "golden.json"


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
    """nDCG where relevance is binary (1 if in relevant set, 0 otherwise)."""
    top = retrieved[:k]
    dcg = 0.0
    for i, cid in enumerate(top, 1):
        rel = 1.0 if cid in relevant else 0.0
        dcg += rel / math.log2(i + 1)

    # Ideal DCG: all relevant at the top
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))

    return dcg / idcg if idcg > 0 else 0.0


def main():
    # Load golden data
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)

    engine = Engine()
    all_chunks = set(engine._retriever._chunk_ids)
    total_indexed = len(all_chunks)
    print(f"Indexed chunks: {total_indexed}")
    print(f"Golden queries: {len(golden)}\n")

    # ── Run evaluation ──
    results = []
    per_doc: dict[str, list[dict]] = defaultdict(list)

    for entry in golden:
        qid = entry["id"]
        query = entry["query"]
        relevant = set(entry["relevant_chunk_ids"])

        # Filter out chunk IDs that don't exist in the index
        relevant_in_index = relevant & all_chunks
        if not relevant_in_index:
            print(f"  [{qid}] SKIP: no relevant chunks in index")
            continue

        try:
            search_results = engine._retriever.search(query, top_k=10)
            retrieved = [r.chunk.id for r in search_results]
        except Exception as e:
            print(f"  [{qid}] SEARCH ERROR: {e}")
            retrieved = []

        row = {
            "qid": qid,
            "query": query,
            "source_doc": entry["source_doc"],
            "retrieved": retrieved,
            "relevant_in_index": list(relevant_in_index),
            "P@3": precision_at_k(retrieved, relevant_in_index, 3),
            "P@5": precision_at_k(retrieved, relevant_in_index, 5),
            "R@5": recall_at_k(retrieved, relevant_in_index, 5),
            "R@10": recall_at_k(retrieved, relevant_in_index, 10),
            "MRR": mrr(retrieved, relevant_in_index),
            "nDCG@5": ndcg_at_k(retrieved, relevant_in_index, 5),
        }
        results.append(row)
        per_doc[entry["source_doc"]].append(row)

        rel_count = len(relevant_in_index)
        print(f"  [{qid}] P@3={row['P@3']:.3f} P@5={row['P@5']:.3f} "
              f"R@5={row['R@5']:.3f} MRR={row['MRR']:.3f} "
              f"(relevant={rel_count}, retrieved top={retrieved[:3] if retrieved else []})")

    # ── Summary stats ──
    if not results:
        print("\nNo results to summarize.")
        return

    print(f"\n{'='*60}")
    print(f"─── SUMMARY ({len(results)} queries) ───")
    avg = lambda key: sum(r[key] for r in results) / len(results)
    print(f"  P@3:     {avg('P@3'):.3f}")
    print(f"  P@5:     {avg('P@5'):.3f}")
    print(f"  R@5:     {avg('R@5'):.3f}")
    print(f"  R@10:    {avg('R@10'):.3f}")
    print(f"  MRR:     {avg('MRR'):.3f}")
    print(f"  nDCG@5:  {avg('nDCG@5'):.3f}")

    missed = [r for r in results if r["P@3"] == 0]
    if missed:
        print(f"\n  Queries with 0 hits (P@3=0): {len(missed)}/{len(results)}")
        for r in missed:
            print(f"    [{r['qid']}] {r['query'][:50]}...")

    # ── Per-doc breakdown ──
    print(f"\n─── Per Document ───")
    for doc, rows in sorted(per_doc.items()):
        short = doc.replace(".md", "")
        print(f"  {short}: P@3={sum(r['P@3'] for r in rows)/len(rows):.3f} "
              f"MRR={sum(r['MRR'] for r in rows)/len(rows):.3f} "
              f"({len(rows)} queries)")

    # ── Save eval report ──
    report_path = Path(__file__).resolve().parent.parent / "ragine_data" / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "indexed_chunks": total_indexed,
            "num_queries": len(results),
            "summary": {
                "P@3": avg("P@3"),
                "P@5": avg("P@5"),
                "R@5": avg("R@5"),
                "R@10": avg("R@10"),
                "MRR": avg("MRR"),
                "nDCG@5": avg("nDCG@5"),
            },
            "per_query": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
