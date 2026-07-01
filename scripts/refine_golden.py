"""
golden.json chunk 级精标
=========================
读取已有的 golden.json（文档级粗标），对每条 query 让 LLM 做 rerank，
只在源文档的 chunks 中选出 top-5 真正相关的 chunk，写入 relevant_chunk_ids。

输出：golden.json 原地更新（追加 "refined_chunk_ids" 字段）
断点续传：每完成一条 query 写一次 checkpoint

用法：
  cd /Users/cy/Desktop/2612_本地模型/1_personal_opensource/RAGine
  source venv/bin/activate
  python scripts/refine_golden.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import httpx

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "ragine_data"
GOLDEN_PATH = DATA_DIR / "golden.json"
CHECKPOINT_PATH = DATA_DIR / "checkpoint_golden_refine.json"

sys.path.insert(0, str(PROJECT_DIR))


# ── LLM 客户端 ──────────────────────────────────────────
def _load_llm_config() -> dict:
    config_path = PROJECT_DIR / "local_config.json"
    with open(config_path) as f:
        cfg = json.load(f)
    base = cfg.get("base_url", "").rstrip("/")
    key = cfg.get("api_key", "")
    if not base or not key:
        print("❌ local_config.json 缺少 base_url 或 api_key")
        sys.exit(1)
    return {"base_url": base, "api_key": key, "model": cfg.get("model", "openclaw")}


class LLMClient:
    def __init__(self):
        cfg = _load_llm_config()
        self.base_url = cfg["base_url"]
        self.api_key = cfg["api_key"]
        self.model = cfg["model"]
        self._client = httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0))

    def chat(self, messages: list[dict], max_tokens: int = 300, retries: int = 3) -> str:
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
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep(2 ** attempt)
        raise last_err  # type: ignore

    def close(self):
        self._client.close()


# ── Checkpoint ──────────────────────────────────────────
def _load_checkpoint() -> set[str]:
    if CHECKPOINT_PATH.exists():
        try:
            with open(CHECKPOINT_PATH) as f:
                return set(json.load(f))
        except (json.JSONDecodeError, OSError):
            return set()
    return set()


def _save_checkpoint(completed: set[str]):
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(sorted(completed), f)


# ── Prompt ──────────────────────────────────────────────
SYSTEM_PROMPT = """你是一个检索质量评估专家。你的任务是：给定一个问题，从候选文档片段中选出最相关的片段。

规则：
1. 选出 TOP-5 最相关的片段
2. 一个片段只要能提供答案的部分信息就算相关，不要求完整回答全部问题
3. 如果有效信息不足 5 个片段，选多少个算多少个（不必凑满）
4. 注意：有些片段可能内容一样但 chunk_id 不同，这是正常的，都算有效
5. **关键：不要输出序号，只输出 chunk_id。每行一个 chunk_id，按相关度从高到低排列**
6. 除了 chunk_id 之外不要输出任何其他内容
7. 示例正确输出：
   abc123_def456
   abc789_def012
   (每个 chunk_id 格式类似 "文档名_位置_哈希值")
8. 错误输出示例（不要这样输出）：
   [1] abc123_def456
   1, 2, 3, 4, 5
   最相关的是 abc123_def456"""


def _build_prompt(query: str, doc_name: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """构建 prompt，返回 (prompt_text, shuffled_chunks)。chunks 随机打乱。"""
    shuffled = list(chunks)
    random.shuffle(shuffled)

    parts = []
    for i, c in enumerate(shuffled, 1):
        content = c["content"][:500]  # 截断过长
        parts.append(f"[{i}] chunk_id={c['chunk_id']}\n{content}")

    chunk_list = "\n\n".join(parts)

    user_prompt = f"""问题：{query}

文档名称：{doc_name}

候选片段：
{chunk_list}

最相关的 chunk_id（从最相关到次相关）："""
    return user_prompt, shuffled


def _parse_chunk_ids(response: str, valid_ids: set[str]) -> list[str]:
    """从 LLM 返回中提取 chunk_id，过滤无效的。"""
    ids = []
    for line in response.strip().splitlines():
        line = line.strip()
        if line in valid_ids:
            ids.append(line)
    return ids


# ════════════════════════════════════════════════════════════
# main
# ════════════════════════════════════════════════════════════
def main():
    if not GOLDEN_PATH.exists():
        print("❌ golden.json 不存在")
        sys.exit(1)

    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)

    # 加载 retriever 获取所有 chunk
    from ragine.retriever import Retriever
    retriever = Retriever()

    # 构建 doc_name → chunks 映射
    doc_chunks_map: dict[str, list[dict]] = {}
    for cid, c in retriever._chunks.items():
        doc = c.doc_name
        doc_chunks_map.setdefault(doc, []).append({
            "chunk_id": c.id,
            "content": c.content,
            "position": c.position,
        })

    print(f"Loaded {len(retriever._chunks)} chunks, {len(golden)} golden entries")

    # 检查 golden 中是否有 refined 字段
    already_has_refined = all(
        "refined_chunk_ids" in g for g in golden
    )
    if already_has_refined:
        # 检查是否全部已完成
        all_done = all(
            isinstance(g.get("refined_chunk_ids"), list) and len(g["refined_chunk_ids"]) > 0
            for g in golden
        )
        if all_done:
            print("✅ 所有 golden 条目已有 refined_chunk_ids，跳过")
            return
        else:
            print("ℹ 部分条目已有 refined_chunk_ids，补齐未完成的")
    else:
        print("ℹ golden.json 尚未做过精标，开始")

    # 读取 checkpoint
    completed = _load_checkpoint()
    print(f"已有 {len(completed)} 条已完成精标")

    llm = LLMClient()
    # 验证 LLM
    try:
        test = llm.chat([{"role": "user", "content": "回复OK"}], max_tokens=10, retries=2)
        print(f"LLM 测试: {test}")
    except Exception as e:
        print(f"❌ LLM 不可用: {e}")
        llm.close()
        sys.exit(1)

    total = len(golden)
    updated = 0
    skipped = 0
    errors = 0

    for idx, entry in enumerate(golden):
        qid = entry["id"]
        if qid in completed:
            skipped += 1
            continue

        source_doc = entry.get("source_doc", "")
        query = entry.get("query", "")

        # 如果找不到源文档的 chunks
        chunks = doc_chunks_map.get(source_doc, [])
        if not chunks:
            print(f"  [{idx+1}/{total}] {qid}: 找不到 source_doc={source_doc}，跳过")
            # 记录为完成（避免每次都重复报警告）
            completed.add(qid)
            _save_checkpoint(completed)
            skipped += 1
            continue

        # 构建 pormpt，chunks 随机打乱
        user_prompt, shuffled = _build_prompt(query, source_doc, chunks)

        print(f"  [{idx+1}/{total}] {qid}: {source_doc} → {query[:40]}...", end=" ", flush=True)

        valid_ids = {c["chunk_id"] for c in chunks}
        try:
            response = llm.chat([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ], max_tokens=200)

            selected = _parse_chunk_ids(response, valid_ids)
            # 限制最多 5 个
            selected = selected[:5]

            if selected:
                print(f"selected {len(selected)}")
            else:
                print(f"LLM 返回了无效 chunk_id，回退到全部 chunks")
                print(f"  LLM 返回: {response[:100]}")
                # 回退：用源文档的官方排序取前 5
                selected = [c["chunk_id"] for c in chunks[:5]]

            entry["refined_chunk_ids"] = selected
            updated += 1

        except Exception as e:
            print(f"❌ {e}")
            entry["refined_chunk_ids"] = [c["chunk_id"] for c in chunks[:5]]
            errors += 1

        completed.add(qid)
        _save_checkpoint(completed)

        # 每完成一条就写一次 golden.json
        with open(GOLDEN_PATH, "w", encoding="utf-8") as f:
            json.dump(golden, f, ensure_ascii=False, indent=2)

    llm.close()

    # 清理 checkpoint
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    print(f"\n{'=' * 60}")
    print(f"✅ 精标完成")
    print(f"  Total: {total} | 更新: {updated} | 跳过: {skipped} | 错误（已回退）: {errors}")
    print(f"  golden.json → {GOLDEN_PATH}")
    print(f"\n  重跑即可续传: python scripts/refine_golden.py")

    # 统计
    from collections import Counter
    sizes = Counter(len(g.get("refined_chunk_ids", [])) for g in golden)
    print(f"  精标分布: {dict(sorted(sizes.items()))}")


if __name__ == "__main__":
    main()
