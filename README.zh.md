# RAGine

[English](./README.md) | [中文](./README.zh.md)

**让每个文档块都知道自己能回答什么。一个带深度文档理解的 RAG 引擎。**

RAGine 不是把文档切碎了存向量就完事。它先让 LLM 为每个块生成「这个块能回答什么问题」和「关键词标签」，检索时在正文、生成的问题、标签三个信号上同时匹配。向量检索管语义，关键词检索管术语精准，两路得分加权融合后再用 CrossEncoder 精排。最终答案中关于数据、时间、因果、定义的语句必须标注来源块。

## 功能

- **三路混合搜索** — 向量（语义）+ 关键词（BM25）融合，覆盖正文、生成问题、关键词标签
- **CrossEncoder 精排** — 按实际相关性重排，不只看相似度
- **引用级来源标注** — 答案内联 `[1]`、`[2]` 标注来源块
- **多轮对话** — 注入最近历史，支持追问
- **查询改写** — 模糊查询自动展开为具体检索词
- **SSE 流式输出** — 逐 token 生成答案
- **Web 界面** — 内置问答页（`/`）和管理后台（`/admin`）
- **评估系统** — 全链路 trace、golden-set 评估、逐查询指标
- **文档 CRUD API** — 上传、列表、删除，支持分页
- **Docker 一键部署** — RAGine + Elasticsearch 一条命令启动

## 为什么选 RAGine？

| 普通 RAG | RAGine |
|---|---|
| 切块 → 向量 → 搜索 | 切块 → **标注** → 向量 → 搜索 |
| 1 个信号（正文） | **3 个信号**（正文 + 问题 + 标签） |
| 纯向量检索 | **混合检索**（向量 + 关键词融合） |
| 无相关性校验 | **CrossEncoder** 精排 |
| 无来源标注 | **引用级** 来源追溯 |

## 快速开始

### 方式一：Docker（推荐）

```bash
docker compose up -d
```

启动 RAGine（端口 8090）+ Elasticsearch（端口 9200）。打开 `http://localhost:8090` 进入问答界面，或 `http://localhost:8090/admin` 进入管理后台。

### 方式二：本地安装

```bash
pip install -e .
```

配置 LLM 端点（任意 OpenAI 兼容 API）：

```bash
export LLM_BASE_URL="http://your-llm-endpoint/v1"
export LLM_MODEL="your-model-name"
```

启动服务器：

```bash
uvicorn ragine.server:app --host 0.0.0.0 --port 8090
```

或使用 CLI：

```bash
# 摄入文档
ragine ingest ./docs/论文.txt

# 提问
ragine ask "这篇论文的主要贡献是什么？"
```

作为库使用：

```python
import asyncio
from ragine import Engine

async def main():
    engine = Engine()
    await engine.ingest_text("RAG 是一种结合检索与生成的技术...", doc_name="intro")
    answer = await engine.query("什么是 RAG？")
    print(answer.content)
    for src in answer.sources:
        print(f"  [{src.doc_name}] {src.excerpt}")

asyncio.run(main())
```

## 工作原理

### 1. 摄入 — 切块 + 标注
文档切块后，每个块经过 LLM 标注：
- **生成问题**：「这个块能回答什么问题？」→ 生成 3 个问题
- **提取关键词**：「核心主题是什么？」→ 提取 5 个标签

### 2. 检索 — 三路混合搜索
用户提问时，同时在三个信号上匹配：
- **正文**（向量语义匹配）
- **生成的问题**（语义匹配「这个块能回答的问题」）
- **关键词标签**（术语级精确匹配）

向量检索和关键词检索（BM25）并行执行，按可配置权重融合得分。

### 3. 精排
融合后的 top 结果交给 CrossEncoder 模型（`BAAI/bge-reranker-base`）重新打分，筛掉「看起来像但实际不相关」的块。

### 4. 生成 — 带引用标注
LLM 生成答案时内联标注 `[1]`、`[2]` 等。关于数据、时间、因果、定义的语句必须引用来源块。

## 环境变量

### LLM

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:56685/v1` | LLM API 端点 |
| `LLM_API_KEY` | `""` | API 密钥 |
| `LLM_MODEL` | `openclaw` | 模型名称 |
| `RAGINE_MAX_ANSWER_TOKENS` | `1024` | 生成答案最大 token 数 |

### 分块与标注

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAGINE_CHUNK_SIZE` | `800` | 分块大小（字符） |
| `RAGINE_CHUNK_OVERLAP` | `150` | 块间重叠 |
| `RAGINE_AUTO_QUESTIONS` | `3` | 每块生成问题数 |
| `RAGINE_AUTO_KEYWORDS` | `5` | 每块提取关键词数 |

### 检索

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAGINE_TOP_K_VECTOR` | `20` | 向量检索结果数 |
| `RAGINE_TOP_K_KEYWORD` | `20` | 关键词检索结果数 |
| `RAGINE_VECTOR_WEIGHT` | `0.6` | 向量 vs 关键词权重 (0-1) |
| `RAGINE_3WAY_CONTENT_W` | `0.5` | 三路权重：正文 |
| `RAGINE_3WAY_QUESTION_W` | `0.3` | 三路权重：生成问题 |
| `RAGINE_3WAY_KEYWORD_W` | `0.2` | 三路权重：关键词标签 |

### 精排

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAGINE_RERANK_ENABLED` | `true` | 是否启用 CrossEncoder 精排 |
| `RAGINE_RERANK_TOP_N` | `5` | 精排后返回条数 |
| `RAGINE_RERANK_MODEL` | `BAAI/bge-reranker-base` | CrossEncoder 模型名 |

### 生成与对话

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAGINE_CITATION_ENABLED` | `true` | 是否启用引用标注 |
| `RAGINE_CONVERSATION_TURNS` | `5` | 注入最近N轮历史 (0=关闭) |
| `RAGINE_MAX_CONVERSATIONS` | `200` | 内存中最大对话数 (LRU淘汰) |
| `RAGINE_QUERY_REWRITE` | `true` | 模糊查询改写为具体检索词 |

### 向量模型

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAGINE_EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 向量模型 |
| `RAGINE_EMBEDDING_DIM` | `512` | 向量维度（自动检测，仅兜底） |

### 存储与 Elasticsearch

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAGINE_CHROMA_PATH` | `./ragine_data` | ChromaDB 存储路径 |
| `RAGINE_ES_ENABLED` | `true` | 是否启用 ES 关键词检索 |
| `RAGINE_ES_HOST` | `http://localhost:9200` | ES 地址 |
| `RAGINE_ES_INDEX` | `ragine_keyword` | ES 索引名 |
| `RAGINE_ES_TIMEOUT` | `10` | ES 请求超时（秒） |

## 依赖

- Python >= 3.10
- OpenAI 兼容的 LLM 端点
- ChromaDB（向量存储）
- Elasticsearch 8.x（可选，关键词检索）
- `sentence-transformers`（CrossEncoder 精排）

## 许可证

Apache-2.0
