+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LangChain"
skill_id = "langchain"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:02"
version = 1
description = "LangChain：把模型、提示、记忆、工具、检索编排成可组合链（LCEL），实现 RAG、Agent 等 LLM 应用的 glue code。"
math = false
+++

# LangChain

> **等级**：进阶 ｜ **子领域**：大模型工具链 ｜ **技能 ID**：`langchain`

## 技能概述

LangChain 是把大模型能力编排成应用的主流框架，JD 中增速极快（LinkedIn 2024 +379%）。它把模型、提示、记忆、工具、检索统一成**可组合的链（Chain）**，是 LLM 应用开发的 glue code。

## 核心组件与数据流

```mermaid
flowchart TD
  Q[用户问题] --> R[Retriever 检索]
  D[(向量库)] --> R
  R --> P[Prompt 模板<br/>问题+上下文]
  P --> M[LLM]
  M --> O[Output Parser]
  O --> A[回答]
  M <--> T[Tool 工具调用]
  M <--> MEM[Memory 记忆]
```

## LCEL 组合链

LCEL（LangChain Expression Language）用 `|` 把组件串成链，天然支持流式与并行：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("用一句话解释 {topic}")
chain = prompt | ChatOpenAI() | StrOutputParser()

chain.invoke({"topic": "梯度下降"})
```

## 四大应用范式

| 范式 | 组成 | 要点 |
| --- | --- | --- |
| 模型链 Chain | prompt → model → parser | LCEL 组合，可流式 |
| 文档问答 RAG | 加载→切分→向量化→检索→生成 | 最经典流水线 |
| Agent | LLM + Tools + 循环 | ReAct：思考→行动→观察 |
| 记忆 Memory | 对话历史存取与摘要 | 短期/长期分离 |

## Agent 循环

```mermaid
flowchart LR
  A[思考 Thought] --> B[行动 Action<br/>调用工具]
  B --> C[观察 Observation]
  C --> A
  A --> D[最终答案]
```

## 面试追问链

LCEL 相比旧 Chain 的优势（组合性/流式）→ RAG 切分策略与检索召回 → Agent 如何避免死循环（最大步数/停机条件）→ Memory 摘要 vs 全量历史 → 工具调用的格式约束。

## 推荐学习资源

- [LangChain 官方文档](https://python.langchain.com/docs/)
- 本地课程：LLMs-Interview《LangChain for LLM Application Development》

## 关联技能点

→ `rag`、`langgraph`、`agent-framework`、`tool-calling`、`prompt-eng`
