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
export LLM_BASE_URL="http://localhost:56685/v1"
export LLM_MODEL="openclaw"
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

All via environment variables:

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:56685/v1` | LLM API endpoint |
| `LLM_API_KEY` | `""` | API key |
| `LLM_MODEL` | `openclaw` | Model name |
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
