+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "任务分解与规划"
skill_id = "planning"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "任务规划：子目标拆解、依赖排序、执行计划生成、ReWOO 计划先行（Planner/Worker/Solver 分离、证据占位符）、外层粗规划+内层 ReAct，含对比表与面试追问链。"
math = false
+++

# planning

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`planning`

## 技能概述

任务规划让 Agent 在行动前先想清楚"要分几步、什么顺序、每步做什么"。从简单 CoT 拆解，到结构化任务图，再到 ReWOO（Planning without Observation）把规划与执行分离。核心权衡：先规划后执行（可控、省 token）vs 边做边想（灵活、适应变化）。

```mermaid
flowchart TD
    A[用户任务] --> B[Planner 生成计划]
    B --> C[子目标列表 + 依赖]
    C --> D[Worker 逐步执行]
    D --> E[证据占位符填充]
    E --> F[Solver 综合答案]
    G[外层粗规划] --> H[内层 ReAct 执行每步]
```

## 规划范式

| 范式 | 思路 | 特点 |
|---|---|---|
| CoT | 隐式逐步推理 | 简单、无结构 |
| 任务分解 | 显式子目标 + 依赖 | 清晰、可并行 |
| ReAct | 推理-行动交替 | 灵活、适应反馈 |
| ReWOO | 计划先行、执行后置 | 省 token、可并行 |

## ReWOO 机制

ReWOO（Reasoning WithOut Observation）把规划与观察解耦：
- **Planner**：一次性生成完整计划，用证据占位符（如 #E1）表示未来会填入的结果。
- **Worker**：按计划执行工具调用，把结果填入占位符。
- **Solver**：用填好证据的计划生成最终答案。

好处：规划阶段不受中间观察干扰、工具调用可并行、token 更省。

## 代码：ReWOO 骨架

```python
def rewoo(task, planner, worker, solver):
    plan = planner(task)
    evidence = {}
    for step in plan.steps:
        evidence[step.id] = worker(step.tool, step.args)
    filled = fill_placeholders(plan, evidence)
    return solver(filled)
```

## 面试追问链

- **Q：为什么要任务规划？** → 复杂任务需要拆解与排序，规划让 Agent 有全局视角、可执行、可并行，避免盲目行动。
- **Q：ReAct 和 ReWOO 的区别？** → ReAct 边观察边决策（灵活但 token 多、串行）；ReWOO 先规划后执行（省 token、可并行，但不适应中途变化）。
- **Q：什么是证据占位符？** → 计划里先写 #E1 代表"这步的结果"，执行后填充；让规划与执行解耦、可并行。
- **Q：规划错了怎么办？** → 加反思/重规划环节，执行失败时回到 Planner 调整；或外层粗规划+内层 ReAct 局部灵活。
- **Q：外层粗规划+内层 ReAct 的意义？** → 高层给大方向（稳定），每个子目标内部用 ReAct 灵活执行，兼顾全局可控与局部适应。

## 推荐学习资源

- [ReWOO: Decoupling Reasoning from Observations](https://arxiv.org/abs/2305.18323)
- [Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091)
- [LangGraph Planning 教程](https://langchain-ai.github.io/langgraph/)

## 关联技能点

→ `react`、`tot`、`reflection`、`agent-framework`、`orchestrator`、`subagent-dispatch`

