+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LLM 全链路追踪"
skill_id = "tracing"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "LLM 全链路追踪：span 调用链、LangSmith/Langfuse/Phoenix、轨迹分析与耗时/成本归因、调试与评估闭环，含代码与面试追问链。"
math = false
+++

# LLM 全链路追踪

> **等级**：进阶 ｜ **子领域**：质量与安全 ｜ **技能 ID**：`tracing`

## 技能概述

LLM 应用（尤其 Agent/RAG）是一次调用里套着多次模型请求、工具调用、检索、重试的复杂链路，出问题时"为什么这么答、哪步慢、花了多少钱"很难查。**LLM 追踪（Tracing）**把一次请求记录成树状的 **span 调用链**，每个 span 记录输入/输出、耗时、token、成本、状态，支撑调试、评估和优化。代表工具：LangSmith、Langfuse、Phoenix（Arize）。

主线：**trace/span 模型 → 埋点接入 → 工具对比 → 轨迹分析（耗时/成本/质量归因）→ 评估与回归闭环**。

```mermaid
flowchart TD
    A[用户请求] --> B[Trace 一次完整调用]
    B --> C[Span 树]
    C --> C1[Agent 决策 span]
    C --> C2[LLM 调用 span<br/>prompt/输出/token/耗时]
    C --> C3[工具调用 span]
    C --> C4[检索 RAG span]
    C1 & C2 & C3 & C4 --> D[可视化调用链]
    D --> E[分析<br/>耗时归因/成本/错误定位]
    E --> F[评估与回归<br/>数据集/人工反馈]
    F --> G[优化 prompt/模型/流程]
```

## Trace / Span 模型

一次用户请求 = 一个 **Trace**（顶层），内部嵌套多个 **Span**（一段有开始/结束的操作）：Agent 规划、每次 LLM 调用、每次工具调用、向量检索等。Span 记录：
- 类型（llm/tool/retriever/chain）、父子关系；
- 输入/输出（prompt、生成结果、检索文档）；
- 元数据：模型名、token 用量（in/out）、延迟、成本、状态码；
- 标签/反馈（用户点赞、人工评分）。

这就是 OpenTelemetry 的 span 概念在 LLM 场景落地，便于标准化与对接现有 APM。

## 工具对比

| 工具 | 特点 | 适合 |
| --- | --- | --- |
| LangSmith | LangChain 官方、与生态深度集成、评估强 | LangChain 技术栈 |
| Langfuse | 开源可自托管、框架无关、成本低 | 私有化/多框架 |
| Phoenix (Arize) | 开源、可视化 embedding/轨迹、评估调试强 | 可观测+数据分析 |
| OpenTelemetry GenAI | 标准协议 | 对接企业 APM |

选型看：是否自托管（数据合规）、是否绑定框架、成本（按 trace 计费）、评估能力、与现有监控集成。

## 轨迹分析

有了调用链就能做**归因**：
- **耗时归因**：哪个 span 最慢（模型推理/工具等待/检索），对症优化；
- **成本归因**：按 trace/用户/功能统计 token 与费用，发现异常调用；
- **错误定位**：失败发生在哪一步、输入是什么，复现并修 prompt/工具；
- **质量评估**：对 trace 采样打分（人工或 LLM-as-judge），构建评估数据集，回归测试防退化（见 `llm-eval`）。

**采样**：全量记录成本高，按率采样或只记录异常/慢请求。**隐私**：prompt/输出可能含敏感信息，需脱敏与访问控制。

## 代码：Langfuse 埋点

```python
from langfuse import Langfuse
lf = Langfuse()   # 或用装饰器 @observe

with lf.trace(name="qa", user_id="u123") as trace:
    with trace.span(name="retrieve") as sp:
        docs = retriever.invoke("什么是分布偏移")
        sp.end(output={"n": len(docs)})
    with trace.span(name="llm") as sp:
        ans = llm.invoke(build_prompt(docs))
        sp.end(output=ans, metadata={"model": "gpt-4o-mini"})
    trace.score(name="relevance", value=0.9)   # 反馈打分
```

## 面试追问链

- **Q：为什么要做 LLM 追踪？** → 链路复杂、黑盒，需定位错误、归因耗时/成本、支撑评估与优化。
- **Q：trace 和 span 的关系？** → trace 是一次完整请求的顶层记录，span 是其中嵌套的各操作，构成树。
- **Q：span 里通常记什么？** → 输入/输出、类型、父子关系、耗时、token、成本、模型、状态。
- **Q：LangSmith 和 Langfuse 怎么选？** → LangSmith 与 LangChain 集成深、评估强；Langfuse 开源可自托管、框架无关。
- **Q：怎么做耗时归因？** → 看 span 树里各节点耗时占比，找瓶颈（模型/工具/检索）针对性优化。
- **Q：追踪数据怎么用于评估？** → 采样打分构建数据集，做回归测试与 prompt/模型 A/B 对比（见 `llm-eval`）。
- **Q：全量追踪成本高怎么办？** → 采样（按比例/只异常）、控制记录字段、脱敏、分层存储。
- **Q：追踪和传统 APM 区别？** → LLM 追踪更关注 prompt/输出/token/语义质量，常基于 OpenTelemetry span 扩展。

## 推荐学习资源

- [LangSmith 文档](https://docs.smith.langchain.com/)
- [Langfuse 文档](https://langfuse.com/docs)
- [Arize Phoenix 文档](https://docs.arize.com/phoenix)

## 关联技能点

→ `llm-system`（系统架构）、`llm-eval`（评估）、`agent-memory`/`multi-agent`（Agent 链路）、`rag`（检索 span）、`observability`（可观测性）
