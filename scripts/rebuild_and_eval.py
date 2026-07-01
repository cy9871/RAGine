"""
全流程重建 + 评估脚本（带断点续传）
======================================
按生产流程运行：
  1. Ingest 文档 + LLM 自动标注 (questions / keywords)
  2. LLM 生成 golden.json (每条 query 的 reference answer)
  3. 跑 eval → 输出 eval_report.json

断点续传：
  每完成一步写入 ragine_data/checkpoint.json
  重启时跳过已完成步骤

用法：
  cd /Users/cy/Desktop/2612_本地模型/1_personal_opensource/RAGine
  source venv/bin/activate
  python scripts/rebuild_and_eval.py

网关地址从 local_config.json 自动读取，密钥从 ~/.qclaw/openclaw.json 自动读取。
"""
from __future__ import annotations

import asyncio
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import httpx

# ── 项目路径 ──────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "ragine_data"
CHECKPOINT_PATH = DATA_DIR / "checkpoint.json"
GOLDEN_PATH = DATA_DIR / "golden.json"
REPORT_PATH = DATA_DIR / "eval_report.json"
WIKI_DIR = Path("/Users/cy/Desktop/2615_最新的工作内容架构/06 - Wiki/AI知识库")

sys.path.insert(0, str(PROJECT_DIR))

# ── 网关配置 ──────────────────────────────────────────────
def _load_gateway_config() -> dict:
    config_path = PROJECT_DIR / "local_config.json"
    if not config_path.exists():
        print("❌ 找不到 local_config.json，请先配置网关信息")
        sys.exit(1)
    with open(config_path) as f:
        local_cfg = json.load(f)
    base_url = local_cfg.get("base_url", "").rstrip("/")
    api_key = local_cfg.get("api_key", "")
    if not base_url or not api_key:
        print("❌ local_config.json 缺少 base_url 或 api_key")
        sys.exit(1)
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": local_cfg.get("model", "openclaw"),
    }

# ── Checkpoint ────────────────────────────────────────────
def _load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        try:
            with open(CHECKPOINT_PATH) as f:
                cp = json.load(f)
            # 校验 checkpoint 与真实数据一致性
            if cp.get("step") in ("eval", "done") and not (_get_chroma_count() > 0):
                print("  ⚠ checkpoint 标记 eval 完成，但 ragine_data/ 为空或损坏")
                print("  将忽略 checkpoint，从 init 重新开始")
                return {"step": "init", "completed_docs": [], "completed_queries": []}
            if cp.get("step") in ("golden", "eval", "done") and cp.get("completed_queries"):
                if not GOLDEN_PATH.exists():
                    print("  ⚠ checkpoint 记录已生成 golden，但 golden.json 不存在")
                    print("  将重置 golden 进度，重新生成")
                    cp["step"] = "golden"
                    cp["completed_queries"] = []
            return cp
        except (json.JSONDecodeError, OSError):
            pass
    return {"step": "init", "completed_docs": [], "completed_queries": []}


def _get_chroma_count() -> int:
    """检查 ChromaDB 集合中有多少条记录。返回 0 表示无数据或无法连接。"""
    try:
        from ragine.retriever import Retriever
        r = Retriever()
        return len(r._chunk_ids)
    except Exception:
        return 0

def _save_checkpoint(data: dict):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def _clear_checkpoint():
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

# ── LLM 调用 ──────────────────────────────────────────────
class LLMClient:
    def __init__(self):
        cfg = _load_gateway_config()
        self.base_url = cfg["base_url"]
        self.api_key = cfg["api_key"]
        self.model = cfg["model"]
        self._client = httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0))

    def chat(self, messages: list[dict], max_tokens: int = 500, retries: int = 3) -> str:
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                resp = self._client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": 0.3,
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                last_err = e
                print(f"  ⚠ LLM 调用重试({attempt}/{retries}): {e}")
                if attempt < retries:
                    time.sleep(2 ** attempt)  # exp backoff
        raise last_err  # type: ignore

    def close(self):
        self._client.close()

# ── Golden 数据集 ─────────────────────────────────────────
DOC_QUERIES = {
    "1_大模型原理点.md": [
        "Transformer的自注意力机制是如何工作的？",
        "大模型训练中的RLHF流程包括哪些步骤？",
        "推理优化中KV Cache的原理是什么？",
        "什么是位置编码，为什么Transformer需要它？",
    ],
    "2_Python.md": [
        "Python中的GIL是什么，对多线程有什么影响？",
        "Python装饰器的实现原理是什么？",
    ],
    "3_提示词.md": [
        "如何设计有效的Few-shot提示词？",
        "Chain of Thought提示相比直接回答有什么优势？",
    ],
    "4_Langchain.md": [
        "LangChain的Chain和Agent有什么区别？",
        "LangChain中Memory机制有哪些类型？",
    ],
    "5_Rag.md": [
        "RAG系统中检索精度低的主要原因有哪些？",
        "如何评估RAG系统的检索质量？",
        "RAG中rerank步骤的作用是什么？",
    ],
    "6_Agent.md": [
        "AI Agent的核心组件有哪些？",
        "Agent的工具调用（function calling）是如何实现的？",
        "多Agent协作有哪些常见的架构模式？",
    ],
    "7_企业级Agent解决方案.md": [
        "企业级Agent系统相比个人项目有哪些额外要求？",
        "Agent系统的可观测性应该如何设计？",
        "企业级Agent的安全和权限控制有哪些方案？",
    ],
    "8_Langgraph.md": [
        "LangGraph的StateGraph核心概念是什么？",
        "LangGraph中的条件边（conditional edge）如何工作？",
        "LangGraph相比LangChain的Chain有什么优势？",
    ],
}

# ── eval 指标 ─────────────────────────────────────────────
def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / k

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / len(relevant)

def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return 1.0 / i
    return 0.0

def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    dcg = sum(1.0 / math.log2(i + 1) for i, cid in enumerate(top, 1) if cid in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ════════════════════════════════════════════════════════════
# main
# ════════════════════════════════════════════════════════════
async def main():
    elapsed_total = time.time()

    # ── 读取 checkpoint ─────────────────────────────────
    cp = _load_checkpoint()
    current_step = cp.get("step", "init")
    completed_docs = set(cp.get("completed_docs", []))
    completed_queries = set(cp.get("completed_queries", []))

    # ── Step -1: 传入 --force 则清空全部重新开始 ────────
    if "--force" in sys.argv:
        if current_step != "init":
            print("⚠ --force: 清空所有数据重新开始")
            current_step = "init"
            completed_docs.clear()
            completed_queries.clear()
            _clear_checkpoint()

    # ── Step 0: 清理旧数据 ──────────────────────────────
    if current_step == "init":
        print("=" * 60)
        print("STEP 0: 清理旧数据")
        print("=" * 60)
        if DATA_DIR.exists():
            for f in DATA_DIR.iterdir():
                if f.is_file() or f.is_symlink():
                    f.unlink()
                elif f.is_dir():
                    shutil.rmtree(f)
        else:
            DATA_DIR.mkdir(parents=True)
        _save_checkpoint({"step": "ingest", "completed_docs": [], "completed_queries": []})
        current_step = "ingest"
        print("  ✅ ragine_data 已清空\n")
    else:
        print(f"ℹ 断点续传: 当前进度 step={current_step}, "
              f"已完成 {len(completed_docs)} 个文档 ingest, "
              f"{len(completed_queries)} 条 query\n")

    # ── Step 1: Ingest + LLM annotate ─────────────────────
    from ragine import get_engine, config

    if current_step in ("init", "ingest"):
        print("=" * 60)
        print("STEP 1: Ingest 文档 + LLM 自动标注")
        print("=" * 60)

        engine = get_engine(eval_mode=True, trace_mode=True)

        # 验证 BGE 中文 embedder
        from ragine.embedder import get_embedder
        ef, dim = get_embedder()
        print(f"  Embedding: {config.EMBEDDING_MODEL} (dim={dim})")

        files_to_ingest = sorted(f for f in DOC_QUERIES if (WIKI_DIR / f).exists())
        missing = [f for f in DOC_QUERIES if not (WIKI_DIR / f).exists()]
        if missing:
            print(f"  ⚠ 找不到以下文件，跳过: {missing}")
        if not files_to_ingest:
            print("  ❌ 没有可用的文档文件")
            sys.exit(1)

        for fname in files_to_ingest:
            if fname in completed_docs:
                print(f"  ⏭ {fname} 已 ingest，跳过")
                continue
            fpath = WIKI_DIR / fname
            size_kb = fpath.stat().st_size / 1024
            print(f"  Ingesting {fname} ({size_kb:.0f}KB)...", end=" ", flush=True)
            t0 = time.time()
            try:
                chunks = await engine.ingest_file(str(fpath), annotate=True)
                elapsed = time.time() - t0
                completed_docs.add(fname)
                _save_checkpoint({
                    "step": "ingest",
                    "completed_docs": list(completed_docs),
                    "completed_queries": list(completed_queries),
                })
                print(f"✅ {len(chunks)} chunks ({elapsed:.1f}s)")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"❌ FAILED: {e}")
                print("  跳过此文档，继续下一个")
                # 不 mark 已完成，下次重跑会重新尝试
                continue

        print(f"\n  Total: {engine.doc_count} docs, {engine.chunk_count} chunks")

        # 验证 annotations
        bad = 0
        for cid, c in engine._retriever._chunks.items():
            if not c.questions or not c.keywords:
                bad += 1
                print(f"  ⚠ BAD [{cid[:30]}]: questions={len(c.questions)}, keywords={len(c.keywords)}")
        if bad == 0:
            print("  ✅ 所有 chunk annotations 完整\n")
        else:
            print(f"  ⚠ {bad}/{engine.chunk_count} chunks 缺少 annotations\n")

        _save_checkpoint({
            "step": "golden",
            "completed_docs": list(completed_docs),
            "completed_queries": [],
        })
        current_step = "golden"
    else:
        print("  ⏭ Step 1 已完成，跳过\n")
        engine = get_engine(eval_mode=True, trace_mode=True)

    # ── Step 2: LLM 生成 golden.json ──────────────────────
    if current_step in ("init", "ingest", "golden"):
        print("=" * 60)
        print("STEP 2: LLM 生成 golden dataset")
        print("=" * 60)

        llm = LLMClient()
        try:
            test = llm.chat([{"role": "user", "content": "回复OK表示成功"}], max_tokens=10, retries=2)
            print(f"  LLM 测试: {test}")
        except Exception as e:
            print(f"  ❌ LLM 不可用 ({e})，跳过 reference answer 生成")
            llm.close()
            llm = None

        # 构建 chunk 映射
        doc_chunks: dict[str, list[dict]] = defaultdict(list)
        for cid, c in engine._retriever._chunks.items():
            doc_chunks[c.doc_name].append({
                "chunk_id": c.id,
                "position": c.position,
                "content": c.content,
            })

        # 如果已存在 golden.json，加载已有数据恢复进度
        existing_golden = []
        if GOLDEN_PATH.exists() and completed_queries:
            try:
                with open(GOLDEN_PATH, encoding="utf-8") as f:
                    existing_golden = json.load(f)
            except (json.JSONDecodeError, OSError):
                existing_golden = []

        completed_qids = set(completed_queries)

        qid = 1
        total_queries = sum(len(qs) for qs in DOC_QUERIES.values())

        for doc_name, queries in DOC_QUERIES.items():
            if doc_name not in doc_chunks:
                continue
            doc_entries = doc_chunks[doc_name]
            relevant_ids = [e["chunk_id"] for e in doc_entries]

            full_text = "\n\n".join(e["content"] for e in doc_entries)
            if len(full_text) > 4000:
                full_text = full_text[:4000] + "\n\n[... 截断 ...]"

            for query in queries:
                qid_str = f"q{qid:03d}"
                if qid_str in completed_qids:
                    print(f"  ⏭ [{qid_str}/{total_queries}] {doc_name}: {query[:30]}... 已完成")
                    qid += 1
                    continue

                progress = f"  [{qid_str}/{total_queries}] {doc_name}: {query[:30]}..."
                print(progress, end=" ", flush=True)

                # 从已有 golden 中提取已经写好的 reference
                existing_entry = next((g for g in existing_golden if g.get("id") == qid_str), None)
                if existing_entry and existing_entry.get("reference_answer"):
                    ref_answer = existing_entry["reference_answer"]
                    print("✅ (已缓存)")
                elif llm is not None:
                    try:
                        ref_answer = llm.chat([
                            {"role": "system",
                             "content": "你是一个技术文档专家。基于下面的文档内容，用简洁的中文回答这个问题，控制在 100 字以内。"},
                            {"role": "user", "content": f"文档内容：\n{full_text}\n\n问题：{query}\n\n参考答案："},
                        ], max_tokens=200)
                        print("✅")
                    except Exception as e:
                        print(f"❌ {e}")
                        ref_answer = ""
                else:
                    print("⚠ LLM 不可用，留空")
                    ref_answer = ""

                entry = {
                    "id": qid_str,
                    "query": query,
                    "source_doc": doc_name,
                    "relevant_chunk_ids": relevant_ids,
                    "reference_answer": ref_answer,
                }
                existing_golden.append(entry)
                completed_qids.add(qid_str)

                # 每完成一条写一次 golden.json（确保断点不丢数据）
                with open(GOLDEN_PATH, "w", encoding="utf-8") as f:
                    json.dump(existing_golden, f, ensure_ascii=False, indent=2)

                _save_checkpoint({
                    "step": "golden",
                    "completed_docs": list(completed_docs),
                    "completed_queries": list(completed_qids),
                })

                qid += 1

        if llm is not None:
            llm.close()

        # 恢复完整的 golden 列表（按原始顺序排列）
        golden = []
        qid = 1
        for doc_name, queries in DOC_QUERIES.items():
            if doc_name not in doc_chunks:
                continue
            relevant_ids = [e["chunk_id"] for e in doc_chunks[doc_name]]
            for query in queries:
                qid_str = f"q{qid:03d}"
                # 找已有条目，没有则创建占位
                existing = next((g for g in existing_golden if g.get("id") == qid_str), None)
                if existing:
                    golden.append(existing)
                else:
                    golden.append({
                        "id": qid_str, "query": query,
                        "source_doc": doc_name,
                        "relevant_chunk_ids": relevant_ids,
                        "reference_answer": "",
                    })
                qid += 1

        with open(GOLDEN_PATH, "w", encoding="utf-8") as f:
            json.dump(golden, f, ensure_ascii=False, indent=2)

        queries_with_ref = sum(1 for g in golden if g["reference_answer"])
        print(f"\n  ✅ golden.json: {len(golden)} queries ({queries_with_ref} 有 reference answer)")

        _save_checkpoint({
            "step": "eval",
            "completed_docs": list(completed_docs),
            "completed_queries": list(completed_qids),
        })
        current_step = "eval"
    else:
        print("  ⏭ Step 2 已完成，跳过\n")

    # ── Step 3: 评估 ─────────────────────────────────────
    print("=" * 60)
    print("STEP 3: 评估检索质量")
    print("=" * 60)

    # 加载 golden
    if not GOLDEN_PATH.exists():
        print("  ❌ golden.json 不存在，跳过评估")
        sys.exit(1)
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)

    all_chunks = set(engine._retriever._chunk_ids)

    results = []
    per_doc: dict[str, list[dict]] = defaultdict(list)
    errors = 0

    for entry in golden:
        qid = entry["id"]
        query = entry["query"]
        relevant = set(entry["relevant_chunk_ids"]) & all_chunks

        if not relevant:
            print(f"  ⏭ [{qid}] 无相关 chunk 在索引中")
            continue

        # 纯向量搜索
        try:
            n = len(engine._retriever._chunk_ids)
            q_emb = engine._retriever._embedder([query])
            k = min(config.TOP_K_VECTOR, n)
            wc, wq, wk = config.THREE_WAY_CONTENT_W, config.THREE_WAY_QUESTION_W, config.THREE_WAY_KEYWORD_W

            v_content = engine._retriever._col_content.query(query_embeddings=q_emb, n_results=k)
            v_questions = engine._retriever._col_questions.query(query_embeddings=q_emb, n_results=k)
            v_keywords = engine._retriever._col_keywords.query(query_embeddings=q_emb, n_results=k)

            scores: dict[str, float] = {}
            for col_result, w in [(v_content, wc), (v_questions, wq), (v_keywords, wk)]:
                for j, cid in enumerate(col_result["ids"][0]):
                    dist = col_result["distances"][0][j]
                    sim = 1.0 / (1.0 + dist)
                    scores[cid] = scores.get(cid, 0.0) + sim * w

            retrieved = [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
        except Exception as e:
            print(f"  ❌ [{qid}] 检索失败: {e}")
            errors += 1
            retrieved = []

        row = {
            "qid": qid,
            "query": query,
            "source_doc": entry["source_doc"],
            "retrieved_top": retrieved[:10],
            "relevant_in_index": len(relevant),
            "P@3": precision_at_k(retrieved, relevant, 3),
            "P@5": precision_at_k(retrieved, relevant, 5),
            "R@5": recall_at_k(retrieved, relevant, 5),
            "R@10": recall_at_k(retrieved, relevant, 10),
            "MRR": mrr(retrieved, relevant),
            "nDCG@5": ndcg_at_k(retrieved, relevant, 5),
            "top_hit": retrieved[0] if retrieved else "",
        }
        results.append(row)
        per_doc[entry["source_doc"]].append(row)

        hits = "[✓]" if row["P@3"] > 0 else "[✗]"
        print(f"  {hits} [{qid}] P@3={row['P@3']:.3f} P@5={row['P@5']:.3f} "
              f"R@5={row['R@5']:.3f} MRR={row['MRR']:.3f} "
              f"(relevant={len(relevant)}, top={retrieved[0][:40] if retrieved else 'N/A'})")

    # ── Summary ───────────────────────────────────────────
    if not results:
        print("\n❌ 没有可评估的数据")
        _save_checkpoint({
            "step": "done",
            "completed_docs": list(completed_docs),
            "completed_queries": list(completed_qids),
        })
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print("RESULT: 检索质量报告")
    print(f"{'=' * 60}")
    print(f"  文档: {len(completed_docs)} | Chunks: {engine.chunk_count} | Queries: {len(results)} | 错误: {errors}")

    avg = lambda key: sum(r[key] for r in results) / len(results)
    for key in ["P@3", "P@5", "R@5", "R@10", "MRR", "nDCG@5"]:
        print(f"  {key:10s}: {avg(key):.3f}")

    print(f"\n─── Per Document ───")
    for doc, rows in sorted(per_doc.items()):
        short = doc.replace(".md", "").replace("_", " ").strip()
        p3 = sum(r["P@3"] for r in rows) / len(rows)
        mrr_v = sum(r["MRR"] for r in rows) / len(rows)
        print(f"  {short:20s}  P@3={p3:.3f}  MRR={mrr_v:.3f}  ({len(rows)} queries)")

    missed = [r for r in results if r["P@3"] == 0]
    if missed:
        top_docs = defaultdict(list)
        for r in missed:
            if r["top_hit"]:
                c = engine._retriever._chunks.get(r["top_hit"])
                if c:
                    top_docs[c.doc_name].append(r["qid"])
        print(f"\n─── 零命中 (P@3=0: {len(missed)}/{len(results)}) ───")
        for doc_name, qids in sorted(top_docs.items()):
            print(f"  被 {doc_name} 拦截: {', '.join(qids)}")

    # ── 写 eval_report.json ──────────────────────────────
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "embedding_model": config.EMBEDDING_MODEL,
                "chunk_size": config.CHUNK_SIZE,
                "chunk_overlap": config.CHUNK_OVERLAP,
                "three_way_weights": {
                    "content": config.THREE_WAY_CONTENT_W,
                    "question": config.THREE_WAY_QUESTION_W,
                    "keyword": config.THREE_WAY_KEYWORD_W,
                },
            },
            "stats": {
                "documents": len(completed_docs),
                "chunks": engine.chunk_count,
                "queries": len(results),
                "errors": errors,
            },
            "summary": {
                "P@3": avg("P@3"),
                "P@5": avg("P@5"),
                "R@5": avg("R@5"),
                "R@10": avg("R@10"),
                "MRR": avg("MRR"),
                "nDCG@5": avg("nDCG@5"),
            },
            "per_query": results,
            "per_document": {
                doc.replace(".md", ""): {
                    "P@3": sum(r["P@3"] for r in rows) / len(rows),
                    "MRR": sum(r["MRR"] for r in rows) / len(rows),
                    "queries": len(rows),
                }
                for doc, rows in sorted(per_doc.items())
            },
        }, f, ensure_ascii=False, indent=2)

    total_time = time.time() - elapsed_total

    # ── Step Complete ─────────────────────────────────────
    _save_checkpoint({
        "step": "done",
        "completed_docs": list(completed_docs),
        "completed_queries": list(completed_qids),
    })

    print(f"\n{'=' * 60}")
    print(f"✅ 全流程完成 ({total_time:.0f}s)")
    print(f"   golden.json  → {GOLDEN_PATH}")
    print(f"   eval_report.json → {REPORT_PATH}")
    print(f"   索引: {engine.doc_count} docs, {engine.chunk_count} chunks")
    print(f"   检索质量: P@3={avg('P@3'):.3f}  MRR={avg('MRR'):.3f}  "
          f"R@5={avg('R@5'):.3f}  nDCG@5={avg('nDCG@5'):.3f}")
    print(f"   断点文件: {CHECKPOINT_PATH}")
    print(f"\n重跑命令: python scripts/rebuild_and_eval.py")
    print(f"强制重跑: python scripts/rebuild_and_eval.py --force")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⛔ 用户中断")
        print("   已有进度保存在 checkpoint.json，重跑即可续传")
        sys.exit(1)
