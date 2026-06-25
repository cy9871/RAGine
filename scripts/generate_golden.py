"""Generate golden.json from ingested RAGine chunks.
Strategy: for each document, generate 2-4 target queries manually (domain-based),
then use the actual chunks as relevant docs. LLM generates reference answers.
Uses sync httpx (async hangs on current gateway).
"""
from __future__ import annotations

import sys, json, httpx, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine

TOKEN = json.load(open(os.path.expanduser("~/.qclaw/openclaw.json")))["gateway"]["auth"]["token"]


def llm(prompt: str, max_tokens: int = 500) -> str:
    resp = httpx.post(
        "http://127.0.0.1:57036/v1/chat/completions",
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        json={
            "model": "openclaw",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ── Per-document query templates ──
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


def main():
    engine = Engine()
    chunks = list(engine._retriever._chunks.values())
    print(f"Total chunks: {len(chunks)}")

    # Build doc_name → chunk_ids map
    doc_chunks: dict[str, list[dict]] = {}
    for c in chunks:
        dn = c.doc_name
        doc_chunks.setdefault(dn, []).append({
            "chunk_id": c.id,
            "position": c.position,
            "content": c.content[:300],
        })

    print(f"Documents: {list(doc_chunks.keys())}")

    golden = []
    qid = 1

    for doc_name, queries in DOC_QUERIES.items():
        if doc_name not in doc_chunks:
            print(f"  SKIP {doc_name}: not in index")
            continue

        # Get all chunk IDs for this doc as relevant docs
        relevant_ids = [c["chunk_id"] for c in doc_chunks[doc_name]]
        # Also get full content for reference answer generation
        full_content = "\n\n".join(
            engine._retriever._chunks[cid].content for cid in relevant_ids
        )

        for query in queries:
            print(f"  [{qid}] {doc_name}: {query[:40]}...", end=" ", flush=True)

            try:
                ref_answer = llm(
                    f"""基于以下技术文档内容，用简洁的中文回答这个问题。回答控制在100字以内。

文档内容：
{full_content[:3000]}

问题：{query}

参考答案：""",
                    max_tokens=200,
                )

                entry = {
                    "id": f"q{qid:03d}",
                    "query": query,
                    "relevant_chunk_ids": relevant_ids,
                    "reference_answer": ref_answer.strip(),
                    "source_doc": doc_name,
                }
                golden.append(entry)
                print("✓", flush=True)
            except Exception as e:
                print(f"✗ {e}", flush=True)
                # Still add entry without reference answer
                golden.append({
                    "id": f"q{qid:03d}",
                    "query": query,
                    "relevant_chunk_ids": relevant_ids,
                    "reference_answer": "",
                    "source_doc": doc_name,
                })

            qid += 1

    # Write golden.json
    out_path = Path(__file__).resolve().parent.parent / "ragine_data" / "golden.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(golden, f, ensure_ascii=False, indent=2)

    print(f"\n─── Done ───")
    print(f"  {len(golden)} queries written to {out_path}")


if __name__ == "__main__":
    main()
