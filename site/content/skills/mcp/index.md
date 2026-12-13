+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MCP"
skill_id = "mcp"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "MCP：工具、资源、提示三大原语，服务器开发、客户端集成，以及 WebMCP/MHS 等扩展方向。"
math = false
+++

# MCP

> **等级**：基础 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`mcp`

## 技能概述

MCP（Model Context Protocol）是连接模型应用与外部工具/数据的开放协议。它把能力抽象成三类原语：**Tools** 让模型执行动作，**Resources** 暴露可读取的数据，**Prompts** 提供可复用提示模板。协议的价值在于解耦：工具开发者只需实现一次 MCP server，不同客户端都能以统一方式发现与调用。

主线是：**协议角色 → 三大原语 → 服务器开发 → 客户端集成 → 安全与扩展**。

```mermaid
flowchart TD
    U[用户/模型] --> C[MCP Client]
    C -->|initialize / tools.list / tools.call| S[MCP Server]
    S --> T[Tools 动作]
    S --> R[Resources 数据]
    S --> P[Prompts 模板]
    T --> E[外部系统/API/文件]
    R --> D[文档/数据库/上下文]
    P --> TPL[可复用提示]
```

## 三大原语

| 原语 | 作用 | 典型操作 | 风险 |
| --- | --- | --- | --- |
| Tools | 执行有副作用的动作 | 查询、写入、调用 API | 越权、重复执行 |
| Resources | 暴露可读取上下文 | 文件、网页、数据库视图 | 敏感信息泄露 |
| Prompts | 可复用提示模板 | 注入领域 SOP | 提示注入、模板漂移 |

Tools 的 schema 是安全边界：模型只能按参数结构发起调用，服务端仍需做权限、校验和审计。Resources 需要 URI 命名、MIME 类型与访问控制。Prompts 适合沉淀团队标准流程，但也要版本化与评审。

## 客户端与服务器

**Server** 负责：

1. 声明能力（tools/resources/prompts）；
2. 实现调用逻辑并返回结构化结果；
3. 处理错误、超时、分页与取消；
4. 做鉴权、审计和速率限制。

**Client** 负责：

1. 建立会话与能力协商；
2. 把工具/资源暴露给模型；
3. 管理用户确认与权限；
- 处理调用结果、错误和重连；
4. 将外部结果安全地注入上下文。

## 工具设计原则

- 工具名和参数名语义清晰，避免过度泛化；
- 输入用 JSON Schema 严格约束；
- 输出结构化、可预测，避免大段自然语言；
- 区分只读与写操作，写操作带确认和幂等键（见 `idempotency`）；
- 错误信息可被模型理解并可采取下一步；
- 控制工具数量，避免选择空间过大；
- 对高风险工具加权限、白名单与人工确认（见 `guardrails`、`hitl`）。

## 安全与隔离

- 外部资源内容一律视为不可信数据，防止提示注入（见 `injection-defense`）；
- 服务端不应把用户 token 直接暴露给模型；
- 工具调用要记录 request id、参数摘要、结果与耗时；
- 资源访问要按租户/用户隔离；
- 对返回值做大小限制和敏感信息过滤；
- 客户端应处理工具不可信、超时和重复调用。

## WebMCP 与 MHS

- **WebMCP**：把网页能力以语义化工具暴露给浏览器端 Agent，减少纯 DOM 点击的脆弱性；仍需权限、来源和用户授权控制。
- **MHS**：面向物理硬件接口的规范方向，强调设备能力描述、动作确认和状态反馈；与机器人/具身系统的工具接口设计相关，但落地成熟度低于传统 MCP 服务器生态。

二者共同趋势是：从“模型读网页/调 API”走向“能力以结构化契约暴露给模型”。

## 工程要点

- 先设计工具边界，再写 server；工具粒度太细调用爆炸，太粗难复用；
- 用 schema 版本和兼容策略管理演进；
- 日志记录调用参数摘要、结果状态和耗时，不记录敏感原文；
- 对长耗时工具支持异步、进度与取消；
- 本地/远程 server 的认证与网络边界要明确；
- 评测工具调用成功率、误调用率、重试率和任务完成率。

## 面试追问链

1. **Q**：MCP 三大原语分别解决什么？
   **A**：Tools 让模型执行动作，Resources 提供可读取数据，Prompts 提供可复用的提示模板。三者把“能力、数据、提示”分开管理，便于权限控制和复用。

2. **Q**：工具 schema 为什么重要？
   **A**：它是模型与真实系统之间的契约，约束参数类型与必填项，让调用可校验、可审计，并减少自然语言歧义导致的误调用。

3. **Q**：MCP 和函数调用（function calling）是什么关系？
   **A**：函数调用是模型侧输出结构化调用的能力；MCP 是更上层的协议，规定工具/资源/提示如何被描述、发现、传输和授权。

4. **Q**：为什么资源读取也要做权限控制？
   **A**：资源可能包含私有文档或敏感数据。模型只是读取代理，不能绕过用户权限；需要租户隔离、最小权限和审计。

5. **Q**：工具调用如何防止误操作？
   **A**：结构化参数校验、只读与写操作区分、高风险确认、幂等键、超时重试策略和结果后置验证共同降低误操作风险。

## 推荐学习资源

- [Model Context Protocol 官方文档](https://modelcontextprotocol.io/)
- [MCP GitHub](https://github.com/modelcontextprotocol)
- [MCP 规范](https://modelcontextprotocol.io/specification/latest)
- [OpenAI Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)

## 关联技能点

`agent-framework`（Agent 框架）、`agent-skills`（技能系统）、`policy-iface`（策略接口）、`idempotency`（幂等重试设计）、`guardrails`（护栏设计）、`injection-defense`（提示注入防御）、`harness`（Agent Harness 工程）。
