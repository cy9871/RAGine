"""
混合检索对比报告
================
同一条 golden 数据跑三组检索：
  - 纯向量（vector_weight=1.0）
  - 纯 ES keyword（vector_weight=0.0）
  - 默认混合（vector_weight=0.6）

用法:
  cd /Users/cy/Desktop/2612_本地模型/1_personal_opensource/RAGine
  source venv/bin/activate
  python scripts/hybrid_compare.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA_DIR = Path(__file__).resolve().parent.parent / "ragine_data"
GOLDEN_PATH = DATA_DIR / "golden.json"
REPORT_PATH = DATA_DIR / "hybrid_report.json"


def precision_at_k(retrieved, relevant, k):
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / k


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / len(relevant)


def mrr(retrieved, relevant):
    for i, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    top = retrieved[:k]
    dcg = sum(1.0 / math.log2(i + 1) for i, cid in enumerate(top, 1) if cid in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _search_vector_only(retriever, query, n, config, wc, wq, wk):
    """纯向量检索"""
    q_emb = retriever._embedder([query])
    k = min(config.TOP_K_VECTOR, n)
    vc = retriever._col_content.query(query_embeddings=q_emb, n_results=k)
    vq = retriever._col_questions.query(query_embeddings=q_emb, n_results=k)
    vk = retriever._col_keywords.query(query_embeddings=q_emb, n_results=k)
    scores: dict[str, float] = {}
    for col, w in [(vc, wc), (vq, wq), (vk, wk)]:
        for j, cid in enumerate(col["ids"][0]):
            sim = 1.0 / (1.0 + col["distances"][0][j])
            scores[cid] = scores.get(cid, 0.0) + sim * w
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def _search_keyword_only(retriever, query):
    """纯 ES keyword 检索"""
    map_ = retriever._es.search(query, retriever._chunk_ids)
    return [cid for cid, _ in sorted(map_.items(), key=lambda x: x[1], reverse=True)]


def _search_hybrid(retriever, query, n, config, wc, wq, wk, vw):
    """混合检索（向量 + ES keyword 加权融合）"""
    kw_score_map = retriever._es.search(query, retriever._chunk_ids)
    q_emb = retriever._embedder([query])
    k = min(config.TOP_K_VECTOR, n)
    vc = retriever._col_content.query(query_embeddings=q_emb, n_results=k)
    vq = retriever._col_questions.query(query_embeddings=q_emb, n_results=k)
    vk = retriever._col_keywords.query(query_embeddings=q_emb, n_results=k)

    vsim: dict[str, float] = {}
    for col, w in [(vc, wc), (vq, wq), (vk, wk)]:
        for j, cid in enumerate(col["ids"][0]):
            sim = 1.0 / (1.0 + col["distances"][0][j])
            vsim[cid] = vsim.get(cid, 0.0) + sim * w

    kw_w = 1.0 - vw
    fused: dict[str, float] = {}
    for cid in retriever._chunk_ids:
        vs = vsim.get(cid, 0.0) * vw
        ks = kw_score_map.get(cid, 0.0) * kw_w
        total = vs + ks
        if total > 0:
            fused[cid] = total
    return [cid for cid, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]


def main():
    if not GOLDEN_PATH.exists():
        print("❌ golden.json 不存在，请先跑 rebuild_and_eval.py")
        sys.exit(1)

    from ragine.retriever import Retriever
    from ragine import config

    retriever = Retriever()
    n = len(retriever._chunk_ids)
    wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W

    if n == 0:
        print("❌ 检索器无数据，请先 ingest")
        sys.exit(1)

    print(f"Chunks: {n}")

    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)

    all_chunks = set(retriever._chunk_ids)

    MODES = [
        ("vector", "纯向量  (vw=1.0)", lambda q: _search_vector_only(retriever, q, n, config, wc, wq, wk)),
        ("keyword", "纯ES    (vw=0.0)", lambda q: _search_keyword_only(retriever, q)),
        ("hybrid", "混合    (vw=0.6)", lambda q: _search_hybrid(retriever, q, n, config, wc, wq, wk, 0.6)),
    ]

    results: dict[str, list[dict]] = {}
    for key, _, _ in MODES:
        results[key] = []

    total_queries = 0
    skipped = 0

    for entry in golden:
        qid = entry["id"]
        query = entry["query"]
        source_doc = entry.get("source_doc", "?")
        # 优先用精标 refined_chunk_ids，回退到旧标 relevant_chunk_ids
        chunk_ids = entry.get("refined_chunk_ids") or entry.get("relevant_chunk_ids", [])
        relevant = set(chunk_ids) & all_chunks

        if not relevant:
            skipped += 1
            continue

        total_queries += 1

        print(f"\n  [{qid}] {source_doc}: {query[:50]}")
        for key, label, search_fn in MODES:
            retrieved = search_fn(query)
            row = {
                "qid": qid,
                "query": query,
                "source_doc": source_doc,
                "relevant": len(relevant),
                "P@3": precision_at_k(retrieved, relevant, 3),
                "P@5": precision_at_k(retrieved, relevant, 5),
                "R@5": recall_at_k(retrieved, relevant, 5),
                "R@10": recall_at_k(retrieved, relevant, 10),
                "MRR": mrr(retrieved, relevant),
                "nDCG@5": ndcg_at_k(retrieved, relevant, 5),
                "top_hit": retrieved[0][:50] if retrieved else "NONE",
            }
            results[key].append(row)

            top_doc = ""
            if retrieved:
                c = retriever._chunks.get(retrieved[0])
                if c:
                    top_doc = c.doc_name.replace(".md", "")
            hits = sum(1 for cid in retrieved[:3] if cid in relevant)
            print(f"    {label}  P@3={row['P@3']:.3f}  MRR={row['MRR']:.3f}  "
                  f"R@5={row['R@5']:.3f}  1st={top_doc}  hits_in_top3={hits}/{len(relevant)}")

    # ── Summary ──────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"{'检索模式对比报告':^70}")
    print(f"{'=' * 70}")
    print(f"  文档: 8 | Chunks: {n} | Queries: {total_queries} (skipped {skipped})")
    print()

    metrics = ["P@3", "P@5", "R@5", "R@10", "MRR", "nDCG@5"]
    header = f"{'指标':>8s}"
    for _, label, _ in MODES:
        header += f"  {label:>18s}"
    header += "  |  best"
    print(header)
    print("-" * len(header))

    for metric in metrics:
        values = {}
        for mkey, mlabel, _ in MODES:
            rs = results[mkey]
            values[mlabel] = sum(r[metric] for r in rs) / len(rs)

        best_val = max(values.values())
        best_label = ""
        worst_val = min(values.values())

        # Find which mode is best
        for mkey, mlabel, _ in MODES:
            avg_val = sum(r[metric] for r in results[mkey]) / len(results[mkey])
            if abs(avg_val - best_val) < 0.001:
                best_label = mlabel[:4]

        improvement = ((best_val - worst_val) / worst_val * 100) if worst_val > 0 else float("inf")

        line = f"{metric:>8s}"
        for mkey, mlabel, _ in MODES:
            avg_val = sum(r[metric] for r in results[mkey]) / len(results[mkey])
            is_best = "-->" if abs(avg_val - best_val) < 0.001 else ""
            line += f"  {avg_val:>8.3f}  {is_best:>3s}"
        line += f"  |  {best_label} (+{improvement:.0f}%)"
        print(line)

    # ── Per-query comparison ────────────────────────────
    print(f"\n{'─' * 70}")
    print("逐条对比（非混合最佳的条目标记 ▶）")
    print(f"{'─' * 70}")

    improved_count = 0
    worsened_count = 0

    for i in range(total_queries):
        r_vec = results["vector"][i]
        r_hyb = results["hybrid"][i]
        qid = r_vec["qid"]
        query = r_vec["query"][:45]

        p3_diff = r_hyb["P@3"] - r_vec["P@3"]
        mrr_diff = r_hyb["MRR"] - r_vec["MRR"]
        r5_diff = r_hyb["R@5"] - r_vec["R@5"]

        if r_hyb["MRR"] >= r_vec["MRR"] and r_hyb["P@3"] >= r_vec["P@3"]:
            if p3_diff > 0:
                improved_count += 1
                symbol = "▶"
            else:
                symbol = " "
        else:
            worsened_count += 1
            symbol = "▼"

        if symbol in ("▶", "▼"):
            print(f"  {symbol} [{qid}] {query}")
            print(f"        纯向量: P@3={r_vec['P@3']:.3f} MRR={r_vec['MRR']:.3f} R@5={r_vec['R@5']:.3f}")
            print(f"        混合:   P@3={r_hyb['P@3']:.3f} MRR={r_hyb['MRR']:.3f} R@5={r_hyb['R@5']:.3f}")
            print(f"        差异:   ΔP@3={p3_diff:+.3f} ΔMRR={mrr_diff:+.3f} ΔR@5={r5_diff:+.3f}")

    print()
    print(f"  混合优于向量: {improved_count}/{total_queries}")
    print(f"  混合劣于向量: {worsened_count}/{total_queries}")

    # ── Zero-hit rescue analysis ────────────────────────
    # Find queries that vector mode got 0 P@3, and check if hybrid rescues them
    rescued = 0
    still_zero = 0
    for i in range(total_queries):
        r_vec = results["vector"][i]
        r_hyb = results["hybrid"][i]
        if r_vec["P@3"] == 0:
            if r_hyb["P@3"] > 0:
                rescued += 1
            else:
                still_zero += 1

    vec_zeros = sum(1 for r in results["vector"] if r["P@3"] == 0)
    print(f"\n  零命中 rescue: 向量 {vec_zeros} 条零命中 → 混合救回 {rescued} 条")
    if rescued > 0:
        print(f"    未救回: {still_zero} 条")
        for i in range(total_queries):
            r_vec = results["vector"][i]
            r_hyb = results["hybrid"][i]
            if r_vec["P@3"] == 0 and r_hyb["P@3"] == 0:
                print(f"      [{r_vec['qid']}] {r_vec['query'][:45]} → 仍零命中")

    # ── Write report ─────────────────────────────────────
    summary = {}
    for key, _, _ in MODES:
        rs = results[key]
        summary[key] = {m: sum(r[m] for r in rs) / len(rs) for m in metrics}

    report = {
        "config": {
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "total_chunks": n,
            "total_queries": total_queries,
        },
        "comparison": summary,
        "improvement": {
            "hybrid_vs_vector": {
                "P@3_diff": summary["hybrid"]["P@3"] - summary["vector"]["P@3"],
                "MRR_diff": summary["hybrid"]["MRR"] - summary["vector"]["MRR"],
                "R@5_diff": summary["hybrid"]["R@5"] - summary["vector"]["R@5"],
                "rescued_zeros": rescued,
                "worsened": worsened_count,
            }
        },
        "per_query": {
            mode: results[mode] for mode, _, _ in MODES
        },
        "zero_hit_rescue": {
            "vector_zeros": vec_zeros,
            "rescued": rescued,
            "still_zero": still_zero,
        },
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 报告已写入: {REPORT_PATH}")
    print(f"   重跑: python scripts/hybrid_compare.py")


if __name__ == "__main__":
    main()
