# RAGine

[English](./README.md) | [中文](./README.zh.md)

**让每个文档块都知道自己能回答什么。一个带深度文档理解的 RAG 引擎。**

RAGine 不是把文档切碎了存向量就完事。它先让 LLM 为每个块生成「这个块能回答什么问题」和「关键词标签」，检索时在正文、生成的问题、标签三个信号上同时匹配。向量检索管语义，关键词检索管术语精准，两路得分加权融合后再用 LLM 精排。最终答案中关于数据、时间、因果、定义的语句必须标注来源块。

## 为什么选 RAGine？

| 普通 RAG | RAGine |
|---|---|
| 切块 → 向量 → 搜索 | 切块 → **标注** → 向量 → 搜索 |
| 1 个信号（正文） | **3 个信号**（正文 + 问题 + 标签） |
| 纯向量检索 | **混合检索**（向量 + 关键词融合） |
| 无相关性校验 | **精排** 修正融合结果 |
| 无来源标注 | **引用级** 来源追溯 |

## 快速开始

```bash
pip install -e .
```

配置 LLM 端点：

```bash
# 方式一：OpenAI（只设置 key）
export OPENAI_API_KEY="sk-..."

# 方式二：自己的网关，通过 local_config.json
cp local_config.json.example local_config.json
# 编辑 local_config.json，改成自己的地址

# 为向后兼容，旧环境变量依然有效：
# export LLM_BASE_URL="..." LLM_API_KEY="..." LLM_MODEL="..."
```

摄入文档并提问：

```bash
# 摄入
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
融合后的 top 结果交给 LLM 重新打分，筛掉「看起来像但实际不相关」的块。

### 4. 生成 — 带引用标注
LLM 生成答案时内联标注 `[1]`、`[2]` 等。关于数据、时间、因果、定义的语句必须引用来源块。

## 环境变量

RAGine 通过**五级优先级**解析 LLM 配置：

| 优先级 | 方式 | 说明 |
|--------|------|------|
| 1 | `RAGINE_LLM_*` 环境变量 | 直接覆盖，最高优先级 |
| 2 | `local_config.json` | 项目根目录，不提交 git |
| 3 | `LLM_*` 旧环境变量 | 向后兼容 |
| 4 | `OPENAI_*` 标准环境变量 | 如 `OPENAI_API_KEY` |
| 5 | 默认值 | `https://api.openai.com/v1` / `gpt-4o` |

| 变量 | 默认值 | 说明 |
|---|---|---|
| `OPENAI_API_KEY` | *(无)* | API 密钥（OpenAI 标准环境变量） |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API 端点 |
| `RAGINE_LLM_BASE_URL` | *(继承 OPENAI_*)* | 覆盖 base URL |
| `RAGINE_LLM_API_KEY` | *(继承 OPENAI_*)* | 覆盖 API key |
| `RAGINE_LLM_MODEL` | `gpt-4o` | 覆盖模型名 |
| `LLM_BASE_URL` | *(继承 OPENAI_*)* | 旧变量，仍有效 |
| `LLM_API_KEY` | *(继承 OPENAI_*)* | 旧变量，仍有效 |
| `LLM_MODEL` | `gpt-4o` | 旧变量，仍有效 |
| `RAGINE_AUTO_QUESTIONS` | `3` | 每块生成问题数 |
| `RAGINE_AUTO_KEYWORDS` | `5` | 每块提取关键词数 |
| `RAGINE_VECTOR_WEIGHT` | `0.6` | 向量 vs 关键词权重 (0-1) |
| `RAGINE_RERANK_ENABLED` | `true` | 是否启用 LLM 精排 |

## 依赖

- Python >= 3.10
- ChromaDB（向量存储）
- OpenAI 兼容的 LLM 端点

## 许可证

Apache-2.0
