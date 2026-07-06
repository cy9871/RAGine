# RAGine

[English](./README.md) | [中文](./README.zh.md)

**RAG engine with deep document understanding. Every chunk knows what it can answer.**

RAGine is a retrieval-augmented generation engine that treats every chunk as a first-class knowledge unit. Instead of slicing documents and hoping vector similarity is enough, RAGine annotates each chunk with LLM-generated questions and keywords, then searches across three signals — body text, generated questions, and keyword tags — simultaneously.

## Features

- **Three-way hybrid search** — vector (semantic) + keyword (BM25) fusion across body text, generated questions, and keyword tags
- **CrossEncoder reranker** — refines top results by actual relevance, not just similarity
- **Citation-level attribution** — every answer cites its source chunks with inline `[1]`, `[2]` tags
- **Multi-turn conversation** — injects recent history for follow-up questions
- **Query rewriting** — expands vague queries into specific search terms
- **SSE streaming** — token-by-token answer generation
- **Web UI** — built-in Q&A interface (`/`) and admin dashboard (`/admin`)
- **Evaluation system** — full-pipeline tracing, golden-set evaluation, per-query metrics
- **Document CRUD API** — upload, list, delete with pagination
- **Docker-ready** — one command to spin up RAGine + Elasticsearch

## Why RAGine?

| Standard RAG | RAGine |
|---|---|
| Chunk → embed → search | Chunk → **annotate** → embed → search |
| 1 signal (body text) | **3 signals** (body + questions + tags) |
| Vector only | **Hybrid** (vector + keyword fusion) |
| No relevance check | **CrossEncoder** reranker |
| Answers without sources | **Citation-level** source attribution |

## Quick Start

### Option A: Docker (recommended)

```bash
docker compose up -d
```

This starts RAGine (port 8090) + Elasticsearch (port 9200). Open `http://localhost:8090` for the Q&A UI, or `http://localhost:8090/admin` for the admin dashboard.

### Option B: Local install

```bash
pip install -e .
```

Set your LLM endpoint (any OpenAI-compatible API):

```bash
export LLM_BASE_URL="http://your-llm-endpoint/v1"
export LLM_MODEL="your-model-name"
```

Start the server:

```bash
uvicorn ragine.server:app --host 0.0.0.0 --port 8090
```

Or use the CLI:

```bash
# ingest a document
ragine ingest ./docs/research-paper.txt

# ask a question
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
Top fusion results are re-scored by a CrossEncoder model (`BAAI/bge-reranker-base`) for actual relevance to the query. This catches cases where a chunk looks similar but doesn't actually answer the question.

### 4. Generate — With Citations
The LLM generates a final answer with inline citation tags `[1]`, `[2]`, etc. Every factual claim about data, dates, causality, or definitions must cite its source chunk.

## Configuration

All via environment variables:

### LLM

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:56685/v1` | LLM API endpoint |
| `LLM_API_KEY` | `""` | API key |
| `LLM_MODEL` | `openclaw` | Model name |
| `RAGINE_MAX_ANSWER_TOKENS` | `1024` | Max tokens for generated answer |

### Chunking & Annotation

| Variable | Default | Description |
|---|---|---|
| `RAGINE_CHUNK_SIZE` | `800` | Chunk size in characters |
| `RAGINE_CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `RAGINE_AUTO_QUESTIONS` | `3` | Questions to generate per chunk |
| `RAGINE_AUTO_KEYWORDS` | `5` | Keywords to extract per chunk |

### Retrieval

| Variable | Default | Description |
|---|---|---|
| `RAGINE_TOP_K_VECTOR` | `20` | Results from vector search |
| `RAGINE_TOP_K_KEYWORD` | `20` | Results from keyword search |
| `RAGINE_VECTOR_WEIGHT` | `0.6` | Weight for vector vs keyword (0-1) |
| `RAGINE_3WAY_CONTENT_W` | `0.5` | Three-way weight: body text |
| `RAGINE_3WAY_QUESTION_W` | `0.3` | Three-way weight: generated questions |
| `RAGINE_3WAY_KEYWORD_W` | `0.2` | Three-way weight: keyword tags |

### Reranker

| Variable | Default | Description |
|---|---|---|
| `RAGINE_RERANK_ENABLED` | `true` | Enable CrossEncoder reranker |
| `RAGINE_RERANK_TOP_N` | `5` | Top N to return after rerank |
| `RAGINE_RERANK_MODEL` | `BAAI/bge-reranker-base` | CrossEncoder model name |

### Generation & Conversation

| Variable | Default | Description |
|---|---|---|
| `RAGINE_CITATION_ENABLED` | `true` | Enable inline citation tags |
| `RAGINE_CONVERSATION_TURNS` | `5` | Recent turns injected as context (0=off) |
| `RAGINE_MAX_CONVERSATIONS` | `200` | Max conversation IDs in memory (LRU) |
| `RAGINE_QUERY_REWRITE` | `true` | Rewrite fuzzy queries to specific terms |

### Embedding

| Variable | Default | Description |
|---|---|---|
| `RAGINE_EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | Embedding model |
| `RAGINE_EMBEDDING_DIM` | `512` | Embedding dimension (auto-detected, fallback only) |

### Storage & Elasticsearch

| Variable | Default | Description |
|---|---|---|
| `RAGINE_CHROMA_PATH` | `./ragine_data` | ChromaDB storage path |
| `RAGINE_ES_ENABLED` | `true` | Enable Elasticsearch keyword search |
| `RAGINE_ES_HOST` | `http://localhost:9200` | Elasticsearch host |
| `RAGINE_ES_INDEX` | `ragine_keyword` | ES index name |
| `RAGINE_ES_TIMEOUT` | `10` | ES request timeout (seconds) |

## Requirements

- Python >= 3.10
- OpenAI-compatible LLM endpoint
- ChromaDB (vector store)
- Elasticsearch 8.x (optional, for keyword search)
- `sentence-transformers` (for CrossEncoder reranker)

## License

Apache-2.0
