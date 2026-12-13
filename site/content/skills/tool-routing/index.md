+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "工具选择与路由"
skill_id = "tool-routing"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "工具选择与路由：语义匹配、权限校验、冲突消解、降级与失败重试。"
math = false
+++

# 工具选择与路由

> **等级**：进阶 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`tool-routing`

## 技能概述

工具路由决定 Agent 在众多能力中调用哪一个：搜索、数据库、代码执行、日历、支付、机器人接口等。它不只是"语义相似度最高"，还要考虑权限、成本、可靠性、副作用、当前状态和失败降级。工具越多，路由越容易出错；好的路由层把工具描述、选择策略、校验和 fallback 做成显式系统。

主线：**意图理解 → 候选召回 → 约束过滤 → 排序选择 → 执行校验 → 降级重试**。

```mermaid
flowchart TD
    A[用户请求/任务状态] --> B[工具语义召回]
    B --> C[权限/成本/副作用过滤]
    C --> D[路由排序]
    D --> E{多个候选冲突?}
    E -->|是| F[澄清或多工具编排]
    E -->|否| G[调用工具]
    G --> H[结果校验]
    H --> I{成功?}
    I -->|否| J[fallback / 重试 / 人工]
    I -->|是| K[返回结果]
```

## 核心机制

### 1. 工具描述

工具描述应包含：
- 功能边界与典型用例。
- 参数 schema 与示例。
- 不适用场景。
- 副作用级别：只读/写库/支付/物理执行。
- 权限要求与成本。

只写"search web"会让路由模型在搜索、数据库和内部知识库之间混淆。

### 2. 召回与排序

常用信号：
- embedding 相似度。
- 关键词与标签。
- 历史成功率。
- 当前上下文匹配度。
- 成本与延迟。
- 用户权限。

过滤必须先于排序，避免选出无权或高风险工具。

### 3. 冲突与歧义

- 多个工具都能做：按成功率、时效和副作用选择。
- 用户意图模糊：先澄清，而不是猜测高副作用操作。
- 只读工具足够时，不调用写工具。
- 涉及支付、删除、物理动作必须显式确认。

### 4. 降级

- 主工具超时 → 备用工具或缓存。
- 工具返回低置信 → 换工具交叉验证。
- 工具不可用 → 返回受限答案并说明原因。
- 高风险失败 → 停止并请求人工。

## 代码骨架

```python
def route_tool(query, ctx, registry):
    candidates = registry.recall(query, top_k=10)
    candidates = [t for t in candidates if t.allowed(ctx.user) and t.cost <= ctx.budget]
    scored = rank(candidates, query, ctx)

    if scored[0].side_effect >= SideEffect.HIGH and not ctx.confirmed:
        return AskConfirmation(scored[0])

    result = scored[0].call(build_args(query, ctx))
    if not validate(result):
        return fallback(query, ctx, candidates[1:])
    return result
```

工程要点：
- 记录选择原因与候选分数，便于审计。
- 工具 schema 变更要触发回归测试。
- 不要让模型自行拼接危险命令字符串。
- 权限检查必须在服务端执行。

## 对比表

| 路由策略 | 优点 | 局限 |
|---|---|---|
| 关键词规则 | 可控、可解释 | 覆盖有限 |
| Embedding 召回 | 语义覆盖好 | 易误匹配 |
| LLM 自选 | 灵活 | 不稳定、成本 |
| 混合路由 | 稳健 | 实现复杂 |
| 学习路由 | 可优化成功率 | 需要日志与训练 |

## 面试追问链

- **Q：为什么语义相似不能直接等于工具选择？** → 工具还涉及权限、成本、副作用和当前状态。
- **Q：如何处理多个候选工具？** → 用规则过滤、成功率排序；仍模糊则澄清或编排多工具。
- **Q：高风险工具如何保护？** → 显式用户确认、服务端权限校验和审计日志。
- **Q：工具调用失败如何降级？** → 换备用工具、查缓存、返回受限结果或转人工。
- **Q：工具描述为什么要写"不适用场景"？** → 能显著减少相似工具之间的误路由。
- **Q：路由日志有什么用？** → 分析误选、训练路由模型、回放事故和回归测试。

## 推荐学习资源

- [OpenAI Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)
- [LangChain Tools 文档](https://python.langchain.com/docs/concepts/tools/)
- [Model Context Protocol 文档](https://modelcontextprotocol.io/)
- [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)

## 关联技能点

→ `agent-framework`、`agent-skills`、`a2a`、`subagent-dispatch`、`policy-iface`、`llm`、`embedding`、`sandbox`、`observability`
