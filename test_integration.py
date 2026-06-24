"""Integration test — RAGine v0.2 with BGE + three-way scoring."""
import asyncio
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from ragine import Engine

TEST_DOC = """# RAG技术概述

RAG（检索增强生成，Retrieval-Augmented Generation）是一种结合信息检索与文本生成的AI技术架构。
它通过在生成答案前先检索相关文档来解决大语言模型的幻觉问题和知识截止问题。

## RAG的工作流程

1. 文档预处理：将知识库文档切分为片段（chunks），通过嵌入模型转为向量存储
2. 检索阶段：用户提问时，先将问题转为向量，在向量数据库中检索最相似的Top-K文档片段
3. 重排序：对检索结果进行精排，提高相关性最强的片段排到最前面
4. 生成阶段：将检索到的相关片段和用户问题一起输入大语言模型，生成带引用标注的答案

## RAG与传统搜索的区别

传统搜索引擎返回的是文档链接，用户需要自己阅读筛选。RAG直接返回整合后的答案，
并标注信息来源，用户可以追溯验证。这种模式在客服、法律、医疗等需要准确信息的领域非常重要。

## RAG的挑战

1. 文档切分策略影响检索效果
2. 嵌入模型对特定领域的语义理解能力
3. 检索和生成的平衡：检索太多会稀释相关信息，检索太少可能遗漏关键信息
4. 多跳推理：有些问题需要从多个文档片段中推理才能回答
"""


async def main():
    engine = Engine()

    # ── 1. Ingest ──────────────────────────────────────
    print("=" * 60)
    print("[1] Ingesting with chunk annotation...")
    chunks = await engine.ingest_text(TEST_DOC, doc_name="rag_overview.md")
    print(f"    → {len(chunks)} chunks indexed with questions+keywords")
    for c in chunks:
        print(f"       {c.id}: Q={c.questions[:2]}, KW={c.keywords[:3]}")

    # ── 2. Query (search + rerank + answer) ────────────
    print()
    print("[2] Query: 'RAG如何解决传统大模型的问题？'")
    answer = await engine.query("RAG如何解决传统大模型的问题？")
    print(f"    Answer ({len(answer.content)} chars):")
    print(f"    {answer.content}")
    print(f"    Sources ({len(answer.sources)}):")
    for s in answer.sources:
        print(f"      [{s.chunk_id}] {s.doc_name} @{s.position}")

    print()
    print("[3] Query: 'RAG面临哪些挑战？'")
    answer = await engine.query("RAG面临哪些挑战？")
    print(f"    Answer ({len(answer.content)} chars):")
    print(f"    {answer.content}")
    print(f"    Sources ({len(answer.sources)}):")
    for s in answer.sources:
        print(f"      [{s.chunk_id}] {s.doc_name} @{s.position}")

    print()
    print("=" * 60)
    print(f"Docs: {engine.doc_count}, Chunks: {engine.chunk_count}")
    print("Test complete!")
    print("=" * 60)


asyncio.run(main())
