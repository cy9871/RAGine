"""ETL: 将内存/ChromaDB 中的全量 chunks 同步到 ES。

在修复了 ES 增量索引 bug 后，ES 里只有最后一次摄入的少量数据（甚至为空）。
执行此脚本会用当前引擎中完整的 self._chunks（从 ChromaDB 恢复）全量重建 ES 索引。

操作：
1. 清空旧 ES 索引
2. 用所有已知 chunks 重建（upsert by chunk.id）
3. 对比 ChromaDB 与 ES 的文档数

使用：cd RAGine/ && python3 scripts/sync_es_full.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine
from ragine import config

# Force ES on (脚本已经假设你在跑 ES)
if not config.ES_ENABLED:
    print("⚠️  RAGINE_ES_ENABLED 当前为 false，此脚本对纯向量模式无意义。")
    print("   设置 RAGINE_ES_ENABLED=true 并启动 ES 后再运行。")
    sys.exit(1)


def main():
    engine = Engine()
    retriever = engine._retriever

    # ── 状态检查 ──
    if not retriever._es_available:
        print("❌ ES 不可用，请检查 ES 是否已启动。")
        sys.exit(1)

    chunk_count_chroma = len(retriever._chunk_ids)
    print(f"ChromaDB chunks: {chunk_count_chroma}")

    # 查看 ES 当前有多少文档
    es_count_before = retriever._es._client.count(
        index=retriever._es._index
    )["count"]
    print(f"ES 现有文档数（修复前）: {es_count_before}")

    if chunk_count_chroma == 0:
        print("⚠️  ChromaDB 中无数据，无需同步。")
        return

    # ── 重建 ──
    print(f"\n正在全量重建 ES（{chunk_count_chroma} 个 chunks）...")
    # 先清空旧索引（保留 mapping），避免残留脏数据
    retriever._es.clear()
    retriever._es._ensure_index()
    # 全量写入
    all_chunks = list(retriever._chunks.values())
    retriever._es.index_chunks(all_chunks)

    # ── 校验 ──
    es_count_after = retriever._es._client.count(
        index=retriever._es._index
    )["count"]
    print(f"ES 现有文档数（修复后）: {es_count_after}")

    if es_count_after == chunk_count_chroma:
        print("\n✅ 完全一致！ES 数据已修复。")
    else:
        gap = chunk_count_chroma - es_count_after
        print(f"\n⚠️  数量不一致：ChromaDB {chunk_count_chroma} vs ES {es_count_after}，差 {gap}")
        print("   检查日志中是否有 ES bulk index 的错误。")

    # 验证 ES 搜索可用
    if chunk_count_chroma > 0:
        sample = all_chunks[0]
        test_results = retriever._es.search(sample.content[:50], retriever._chunk_ids)
        if test_results:
            print("✅ ES 搜索功能正常。")
        else:
            print("⚠️  ES 搜索返回空结果，可能是 ngram 分词与查询不匹配。")

    # ── 摘要 ──
    print(f"\n── 修复报告 ──")
    print(f"  ChromaDB 文档数: {chunk_count_chroma}")
    print(f"  ES 修复前文档数: {es_count_before}")
    print(f"  ES 修复后文档数: {es_count_after}")
    print(f"  状态: {'✅ 一致' if es_count_after == chunk_count_chroma else '⚠️ 有差异'}")


if __name__ == "__main__":
    main()
