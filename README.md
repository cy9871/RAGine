# RAGine

[English](./README.md) | [中文](./README.zh.md)

**RAG engine with deep document understanding. Every chunk knows what it can answer.**

RAGine is a retrieval-augmented generation engine that treats every chunk as a first-class knowledge unit. Instead of slicing documents and hoping vector similarity is enough, RAGine annotates each chunk with LLM-generated questions and keywords, then searches across three signals — body text, generated questions, and keyword tags — simultaneously.

## Why RAGine?

| Standard RAG | RAGine |
|---|---|
| Chunk → embed → search | Chunk → **annotate** → embed → search |
| 1 signal (body text) | **3 signals** (body + questions + tags) |
| Vector only | **Hybrid** (vector + keyword fusion) |
| No relevance check | **Reranker** refines top results |
| Answers without sources | **Citation-level** source attribution |

## Quick Start

```bash
pip install -e .
```

Set your LLM endpoint:

```bash
# Option A: OpenAI (just set the key)
export OPENAI_API_KEY="sk-..."

# Option B: Your own gateway via local_config.json
cp local_config.json.example local_config.json
# edit local_config.json with your endpoint

# For backward compatibility, old env vars still work:
# export LLM_BASE_URL="..." LLM_API_KEY="..." LLM_MODEL="..."
```

Ingest a document and ask a question:

```bash
# ingest
ragine ingest ./docs/research-paper.txt

# ask
ragine ask "What is the main contribution of this paper?"
```

Or use it as a library:

```python
import asyncio
from ragine import Engine

async def main():
    engine = Engine()

    # ingest
    await engine.ingest_text("RAG is a technique...", doc_name="intro")

    # query
    answer = await engine.query("What is RAG?")
    print(answer.content)
    for src in answer.sources:
        print(f"  [{src.doc_name}] {src.excerpt}")

asyncio.run(main())
```

## How It Works

### 1. Ingest — Chunk + Annotate
Documents are split into chunks. Each chunk goes through LLM annotation:
- **Questions**: "What questions can this chunk answer?" → generates 3 questions
- **Keywords**: "What are the key topics?" → extracts 5 keyword tags

### 2. Retrieve — Hybrid Search
When a query comes in, RAGine searches three signals simultaneously:
- **Body text** (semantic match via vector embedding)
- **Generated questions** (semantic match on the questions *this chunk can answer*)
- **Keyword tags** (term-level match on extracted concepts)

Vector search (semantic) and keyword search (BM25 precision) run in parallel, then their scores are fused with configurable weights.

### 3. Rerank
Top fusion results are re-scored by the LLM for actual relevance to the query. This catches cases where a chunk looks similar but doesn't actually answer the question.

### 4. Generate — With Citations
The LLM generates a final answer with inline citation tags `[1]`, `[2]`, etc. Every factual claim about data, dates, causality, or definitions must cite its source chunk.

## Configuration

RAGine resolves LLM settings through a **5-level priority chain**:

| Priority | Method | Notes |
|----------|--------|-------|
| 1 | `RAGINE_LLM_*` env vars | Direct override, highest priority |
| 2 | `local_config.json` | Project root, gitignored |
| 3 | `LLM_*` env vars (legacy) | Backward compatible |
| 4 | `OPENAI_*` standard env vars | e.g. `OPENAI_API_KEY` |
| 5 | Defaults | `https://api.openai.com/v1` / `gpt-4o` |

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(none)* | API key (standard OpenAI env var) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API endpoint |
| `RAGINE_LLM_BASE_URL` | *(from OPENAI_*)* | Override base URL |
| `RAGINE_LLM_API_KEY` | *(from OPENAI_*)* | Override API key |
| `RAGINE_LLM_MODEL` | `gpt-4o` | Override model |
| `LLM_BASE_URL` | *(from OPENAI_*)* | Legacy — still works |
| `LLM_API_KEY` | *(from OPENAI_*)* | Legacy — still works |
| `LLM_MODEL` | `gpt-4o` | Legacy — still works |
| `RAGINE_AUTO_QUESTIONS` | `3` | Questions to generate per chunk |
| `RAGINE_AUTO_KEYWORDS` | `5` | Keywords to extract per chunk |
| `RAGINE_VECTOR_WEIGHT` | `0.6` | Weight for vector vs keyword (0-1) |
| `RAGINE_RERANK_ENABLED` | `true` | Enable LLM reranker |

## Requirements

- Python >= 3.10
- ChromaDB (vector store)
- OpenAI-compatible LLM endpoint

## License

Apache-2.0
