+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "可观测性"
skill_id = "observability"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 3
description = "可观测性：OpenTelemetry、指标/日志/追踪三大支柱、指令级关联（task_id/command_id/世界版本）、关键时间点记录、五类故障来源区分，含架构、对比表与面试追问链。"
math = false
+++

# observability

> **等级**：高阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`observability`

## 技能概述

可观测性（Observability）让系统"internal state 可由外部输出推断"，三大支柱：**指标（Metrics）、日志（Logs）、追踪（Traces）**。在复杂系统（尤其机器人/Agent 系统）里，光看日志不够，需要把一次请求的完整调用链串起来、带上下文关联（task_id/command_id/世界版本）、记录关键时间点，才能定位故障根因。

```mermaid
flowchart TD
    A[请求/指令] --> B[分配 task_id/command_id]
    B --> C[埋点: OpenTelemetry]
    C --> D[指标: 延迟/错误率/吞吐]
    C --> E[日志: 结构化事件]
    C --> F[追踪: span 调用链]
    D & E & F --> G[关联: trace_id + 世界版本]
    G --> H[关键时间点记录]
    H --> I[故障定位: 五类来源]
```

## 三大支柱

| 支柱 | 数据形态 | 回答的问题 | 工具 |
|---|---|---|---|
| 指标 | 时间序列数值 | "有多少/多快/多少错" | Prometheus/Grafana |
| 日志 | 结构化事件 | "发生了什么" | ELK/Loki |
| 追踪 | span 调用链 | "请求经过哪些环节" | Jaeger/Zipkin |

OpenTelemetry 统一三者的采集与导出，避免重复埋点。

## 指令级关联与时间点

复杂系统要能回答"这条指令为什么失败"：
- **关联 ID**：每个 task_id/command_id 贯穿全链路，日志/指标/追踪都带它。
- **世界版本**：记录决策时的环境/世界状态版本，便于复现。
- **关键时间点**：指令下发、规划完成、动作执行、异常发生的精确时间戳，用于时延归因。

## 五类故障来源

1. 数据问题（输入异常/漂移）
2. 模型问题（推理错误/性能衰减）
3. 系统问题（超时/资源不足）
4. 执行问题（ actuator 故障/接触异常）
5. 环境问题（场景变化/外部干扰）

区分这五类是定位的根基——把"模型不行"和"数据没到"混为一谈会导致错误修复方向。

## 代码：带关联 ID 的结构化日志骨架

```python
import logging, time
from contextvars import ContextVar
trace_id = ContextVar('trace_id', default='')

def log_event(event, **fields):
    logging.info({'trace_id': trace_id.get(),
                  'ts': time.time(),
                  'event': event, **fields})

def handle_command(cmd):
    token = trace_id.set(cmd['command_id'])
    t0 = time.time()
    try:
        result = execute(cmd)
        log_event('command_done', latency=time.time()-t0,
                  world_version=cmd.get('world_version'))
        return result
    except Exception as e:
        log_event('command_failed', error=str(e))
        raise
    finally:
        trace_id.reset(token)
```

## 面试追问链

- **Q：可观测性和日志的区别？** → 日志只是记录事件；可观测性强调能从外部输出推断系统内部状态，靠指标/日志/追踪三位一体 + 上下文关联。
- **Q：为什么需要 trace_id 贯穿全链路？** → 分布式/异步系统里一次请求跨多个服务，没有统一 ID 就无法把散落日志拼成完整调用链。
- **Q：为什么要记录"世界版本"？** → 决策依赖当时的环境状态，记录版本才能事后复现"当时为什么这么决策"。
- **Q：指标/日志/追踪怎么配合？** → 指标发现异常（错误率升高）、追踪定位到具体环节、日志看该环节的详细上下文。
- **Q：为什么要区分五类故障来源？** → 不同来源对应不同修复策略；混在一起会导致盲目调模型而忽略真正的数据或系统问题。

## 推荐学习资源

- [OpenTelemetry 官方文档](https://opentelemetry.io/docs/)
- [Google SRE Book：监控与告警](https://sre.google/sre-book/monitoring-distributed-systems/)
- [Prometheus 官方文档](https://prometheus.io/docs/)

## 关联技能点

→ `observability`、`model-monitor`、`mlops`、`rt-loop`、`agent-eval`

<!-- merge:observability -->

## 并入：LLM 全链路追踪

### 技能概述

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

### Trace / Span 模型

一次用户请求 = 一个 **Trace**（顶层），内部嵌套多个 **Span**（一段有开始/结束的操作）：Agent 规划、每次 LLM 调用、每次工具调用、向量检索等。Span 记录：
- 类型（llm/tool/retriever/chain）、父子关系；
- 输入/输出（prompt、生成结果、检索文档）；
- 元数据：模型名、token 用量（in/out）、延迟、成本、状态码；
- 标签/反馈（用户点赞、人工评分）。

这就是 OpenTelemetry 的 span 概念在 LLM 场景落地，便于标准化与对接现有 APM。

### 工具对比

| 工具 | 特点 | 适合 |
| --- | --- | --- |
| LangSmith | LangChain 官方、与生态深度集成、评估强 | LangChain 技术栈 |
| Langfuse | 开源可自托管、框架无关、成本低 | 私有化/多框架 |
| Phoenix (Arize) | 开源、可视化 embedding/轨迹、评估调试强 | 可观测+数据分析 |
| OpenTelemetry GenAI | 标准协议 | 对接企业 APM |

选型看：是否自托管（数据合规）、是否绑定框架、成本（按 trace 计费）、评估能力、与现有监控集成。

### 轨迹分析

有了调用链就能做**归因**：
- **耗时归因**：哪个 span 最慢（模型推理/工具等待/检索），对症优化；
- **成本归因**：按 trace/用户/功能统计 token 与费用，发现异常调用；
- **错误定位**：失败发生在哪一步、输入是什么，复现并修 prompt/工具；
- **质量评估**：对 trace 采样打分（人工或 LLM-as-judge），构建评估数据集，回归测试防退化（见 `llm-eval`）。

**采样**：全量记录成本高，按率采样或只记录异常/慢请求。**隐私**：prompt/输出可能含敏感信息，需脱敏与访问控制。

### 代码：Langfuse 埋点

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

### 面试追问链

- **Q：为什么要做 LLM 追踪？** → 链路复杂、黑盒，需定位错误、归因耗时/成本、支撑评估与优化。
- **Q：trace 和 span 的关系？** → trace 是一次完整请求的顶层记录，span 是其中嵌套的各操作，构成树。
- **Q：span 里通常记什么？** → 输入/输出、类型、父子关系、耗时、token、成本、模型、状态。
- **Q：LangSmith 和 Langfuse 怎么选？** → LangSmith 与 LangChain 集成深、评估强；Langfuse 开源可自托管、框架无关。
- **Q：怎么做耗时归因？** → 看 span 树里各节点耗时占比，找瓶颈（模型/工具/检索）针对性优化。
- **Q：追踪数据怎么用于评估？** → 采样打分构建数据集，做回归测试与 prompt/模型 A/B 对比（见 `llm-eval`）。
- **Q：全量追踪成本高怎么办？** → 采样（按比例/只异常）、控制记录字段、脱敏、分层存储。
- **Q：追踪和传统 APM 区别？** → LLM 追踪更关注 prompt/输出/token/语义质量，常基于 OpenTelemetry span 扩展。

### 推荐学习资源

- [LangSmith 文档](https://docs.smith.langchain.com/)
- [Langfuse 文档](https://langfuse.com/docs)
- [Arize Phoenix 文档](https://docs.arize.com/phoenix)

### 关联技能点

→ `llm-system`、`llm-eval`、`memory`、`multi-agent`、`rag`、`observability`
