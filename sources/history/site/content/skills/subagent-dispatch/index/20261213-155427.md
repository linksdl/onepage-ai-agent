+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "子 Agent 派发"
skill_id = "subagent-dispatch"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "子 Agent 派发：上下文隔离、任务契约、结果回传、Worker 池与文件隔离并行。"
math = false
+++

# 子 Agent 派发

> **等级**：高阶 ｜ **子领域**：多智能体编排 ｜ **技能 ID**：`subagent-dispatch`

## 技能概述

子 Agent 派发把复杂任务拆给隔离的执行单元：每个 Worker 拿到独立上下文、明确目标、预算和工具权限，完成后按统一 schema 回传结果。它适合并行检索、代码修改、批量评测和多视角审查。难点是上下文污染、任务边界不清、文件冲突、结果合并和失败回滚。

主线：**任务拆解 → Worker 派发 → 隔离执行 → 结果契约 → 合并校验 → 冲突处理**。

```mermaid
flowchart TD
    A[主任务] --> B[任务拆解]
    B --> C[Worker 1: 独立上下文]
    B --> D[Worker 2: 独立上下文]
    B --> E[Worker N: 独立上下文]
    C --> F[结构化结果]
    D --> F
    E --> F
    F --> G[主 Agent 合并]
    G --> H{冲突/失败?}
    H -->|是| I[补派/重试/人工]
    H -->|否| J[最终输出]
    C --> K[worktree 文件隔离]
    D --> K
    E --> K
```

## 核心机制

### 1. 任务契约

派发任务必须包含：
- 目标与完成标准。
- 输入上下文的最小必要集合。
- 允许/禁止工具。
- token/时间/步数预算。
- 输出 schema。
- 失败时的回传格式。

不要把主 Agent 的全部历史丢给 Worker，否则上下文污染和成本都会失控。

### 2. Worker 池 vs 按需派生

- 静态 Worker 池：角色稳定、可复用上下文，适合固定流水线。
- 运行时按需派生：按任务临时创建，适合探索型任务。
- 混合模式：核心角色常驻，临时任务按需 spawn。

### 3. 文件隔离

并行代码修改必须使用：
- Git worktree：每个 Worker 独立目录。
- 临时分支：结果可审查后合并。
- 文件所有权表：同一文件尽量不派给多个 Worker。
- 只读共享资料：避免并发写。

### 4. 结果回传与合并

结果应包含：
- status：ok/partial/failed。
- artifact 引用。
- 关键证据摘要。
- 置信度与未解决问题。
- 资源消耗。

主 Agent 合并前要验证事实一致、路径冲突和重复工作。

## 代码骨架

```python
def dispatch(task, worker_pool, budget):
    brief = {
        "goal": task.goal,
        "inputs": task.minimal_context,
        "allowed_tools": task.tools,
        "budget": budget,
        "output_schema": TaskResult.schema(),
    }
    worker = worker_pool.acquire(task.role)
    try:
        raw = worker.run(brief)
        return TaskResult.model_validate(raw)
    finally:
        worker_pool.release(worker)
```

工程要点：
- 派发前先判断任务是否真的可并行。
- 避免 Worker 之间直接共享可变状态。
- 所有子任务都要有幂等键，便于重试。
- 合并失败时保留各 Worker 原始输出供审计。

## 对比表

| 模式 | 隔离性 | 成本 | 适用 |
|---|---:|---:|---|
| 同上下文多角色 | 低 | 低 | 小任务讨论 |
| 独立上下文 Worker | 高 | 中 | 并行检索/分析 |
| worktree 并行改码 | 高 | 高 | 多模块修改 |
| 独立进程/容器 | 最高 | 高 | 不可信任务 |

## 面试追问链

- **Q：为什么子 Agent 需要上下文隔离？** → 防止无关历史和错误假设互相污染，同时控制成本。
- **Q：任务拆解过细会怎样？** → 协调成本和信息损失增加，结果难以合并。
- **Q：静态池和按需派生怎么选？** → 角色固定用池，任务多变用派生。
- **Q：并行改代码如何避免冲突？** → worktree 隔离、文件所有权、合并审查。
- **Q：结果回传为什么用 schema？** → 便于自动校验、合并和失败重试。
- **Q：子 Agent 失败怎么办？** → 按幂等键重试、缩小任务、升级主 Agent 或请求人工。

## 推荐学习资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [OpenAI Agents SDK 文档](https://openai.github.io/openai-agents-python/)
- [Anthropic Multi-agent 实践](https://www.anthropic.com/engineering/building-effective-agents)
- [Git Worktree 文档](https://git-scm.com/docs/git-worktree)

## 关联技能点

→ `agent-framework`、`agent-handoff`、`multi-agent`、`state-machine`、`sandbox`、`tool-routing`

