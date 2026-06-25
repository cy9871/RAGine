"""Annotate chunks using sync OpenAI calls (async httpx hangs on this gateway)."""
from __future__ import annotations

import sys, json, httpx, os, re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragine import Engine
from ragine import config
from ragine.embedder import get_embedder

# Read auth token
TOKEN = json.load(open(os.path.expanduser("~/.qclaw/openclaw.json")))["gateway"]["auth"]["token"]
BASE_URL = "http://127.0.0.1:57036/v1"


def llm(prompt: str, max_tokens: int = 150) -> str:
    """Sync LLM call."""
    resp = httpx.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        json={
            "model": "openclaw",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    return content.strip()


def generate_questions(content: str, n: int = 3) -> list[str]:
    prompt = f"""请为以下技术段落生成{n}个具体、有深度的技术面试问题。每个问题一行，不要编号。

段落内容：
{content[:1500]}

问题："""
    ans = llm(prompt, max_tokens=200)
    qs = [q.strip().lstrip("0123456789.、- ") for q in ans.strip().split("\n") if q.strip()]
    return qs[:n]


def generate_keywords(content: str, n: int = 5) -> list[str]:
    prompt = f"""提取以下技术段落的核心关键词，用逗号分隔，不超过{n}个。

段落内容：
{content[:1500]}

关键词："""
    ans = llm(prompt, max_tokens=100)
    # Parse comma-separated keywords
    kws = [k.strip() for k in ans.replace("\n", ",").split(",")]
    kws = [k for k in kws if k and len(k) > 1]
    return kws[:n]


def main():
    engine = Engine()
    embedder, embed_dim = get_embedder()

    total = len(engine._retriever)
    chunks = list(engine._retriever._chunks.values())

    to_annotate = [c for c in chunks if not c.questions]
    print(f"Total: {total}, Need annotation: {len(to_annotate)}", flush=True)

    if not to_annotate:
        print("All annotated!")
        return

    annotated = 0
    for i, c in enumerate(to_annotate):
        doc = c.doc_name
        print(f"  [{annotated+1}/{len(to_annotate)}] {doc[:30]} pos={c.position}", end=" ", flush=True)
        try:
            qs = generate_questions(c.content)
            ks = generate_keywords(c.content)
            c.questions = qs
            c.keywords = ks

            q_text = "\n".join(qs) if qs else " "
            k_text = " ".join(ks) if ks else " "
            emb_q = embedder([q_text])
            emb_k = embedder([k_text])

            # Delete-then-add to avoid ChromaDB upsert dimension bugs
            try:
                engine._retriever._col_questions.delete(ids=[c.id])
                engine._retriever._col_keywords.delete(ids=[c.id])
            except Exception:
                pass
            engine._retriever._col_questions.add(
                ids=[c.id], embeddings=emb_q,
                metadatas=[{"doc_name": c.doc_name, "position": c.position}],
            )
            engine._retriever._col_keywords.add(
                ids=[c.id], embeddings=emb_k,
                metadatas=[{"doc_name": c.doc_name, "position": c.position}],
            )
            annotated += 1
            print("✓", flush=True)
        except Exception as e:
            print(f"✗ {e}", flush=True)

    # Rebuild BM25
    engine._retriever._bm25.index(list(engine._retriever._chunks.values()))
    if engine._retriever._es_available:
        engine._retriever._es.index_chunks(list(engine._retriever._chunks.values()))

    print(f"\nDone! {annotated}/{len(to_annotate)} annotated.", flush=True)


if __name__ == "__main__":
    main()
