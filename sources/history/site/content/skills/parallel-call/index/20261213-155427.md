+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "并行工具调用"
skill_id = "parallel-call"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "并发工具调用：并行编排、Promise.allSettled、结果聚合、超时与部分失败处理、并发度控制，含模式对比、代码与面试追问链。"
math = false
+++

# parallel-call

> **等级**：进阶 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`parallel-call`

## 技能概述

Agent 常需同时调用多个独立工具（查天气+查股票+查日历）。串行调用慢，并发调用能显著降延迟，但带来新复杂度：部分失败怎么处理、结果怎么聚合、超时怎么控制、并发度怎么限制避免打爆下游。核心是在加速与可控之间平衡。

```mermaid
flowchart TD
    A[多个独立工具调用] --> B[并发编排器]
    B --> C1[工具1]
    B --> C2[工具2]
    B --> C3[工具3]
    C1 & C2 & C3 --> D{全部成功?}
    D -->|是| E[聚合结果]
    D -->|部分失败| F[失败重试/降级/跳过]
    F --> E
    E --> G[返回 LLM 综合]
```

## 并发模式

| 模式 | 行为 | 适用 |
|---|---|---|
| Promise.all | 全部成功才返回，任一失败即失败 | 强依赖全部结果 |
| allSettled | 返回每个的成功/失败状态 | 允许部分失败 |
| Promise.race | 取最先完成的 | 超时/多源选快 |
| 信号量限流 | 控制并发数 | 保护下游服务 |

## 关键工程点

- **部分失败**：用 allSettled 保留每个状态，失败的单独重试或降级。
- **超时**：每个工具设独立超时，避免慢调用拖垮整体。
- **并发度控制**：用信号量/线程池限制并发数，防止打爆 API 配额。
- **结果聚合**：每个调用带 id，乱序返回也能正确归位。

## 代码：并发调用与部分失败处理

```python
import asyncio
async def call_tool(tool, args, timeout=5):
    try:
        return await asyncio.wait_for(tool.run(args), timeout=timeout)
    except Exception as e:
        return {'error': str(e), 'tool': tool.name}

async def parallel_calls(calls, max_concurrency=5):
    sem = asyncio.Semaphore(max_concurrency)
    async def bounded(c):
        async with sem:
            return await call_tool(c['tool'], c['args'])
    results = await asyncio.gather(*[bounded(c) for c in calls])
    ok = [r for r in results if 'error' not in r]
    failed = [r for r in results if 'error' in r]
    return ok, failed
```

## 面试追问链

- **Q：并发调用为什么难？** → 部分失败、超时不一致、结果乱序、并发度失控打爆下游，都比串行复杂。
- **Q：all 和 allSettled 区别？** → all 任一失败就 reject；allSettled 返回每个成败状态，适合允许部分失败。
- **Q：为什么要限制并发度？** → 无限并发会打爆下游 API 配额/连接数；信号量控制并发数保护系统。
- **Q：结果乱序怎么处理？** → 每个调用带唯一 id，结果按 id 归位，不依赖返回顺序。
- **Q：超时如何设计？** → 每个工具独立超时 + 整体超时，超时后降级或标记失败，避免拖垮延迟。

## 推荐学习资源

- [MDN：Promise.allSettled](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Promise/allSettled)
- [Python asyncio 文档](https://docs.python.org/3/library/asyncio.html)
- [LangChain 并行工具调用](https://python.langchain.com/docs/)

## 关联技能点

→ `tool-routing`、`func-call`、`idempotency`、`mcp`、`agent-framework`

