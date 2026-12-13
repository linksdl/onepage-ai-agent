+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "流水线编排"
skill_id = "pipeline-orch"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "流水线编排：阶段衔接、数据流传递、失败重试与断点恢复、并行阶段与依赖管理，含模式对比、代码与面试追问链。"
math = false
+++

# pipeline-orch

> **等级**：高阶 ｜ **子领域**：多智能体编排 ｜ **技能 ID**：`pipeline-orch`

## 技能概述

流水线编排（Pipeline Orchestration）把任务拆成固定阶段依次执行（如：检索→分析→生成→审核），每阶段输出是下阶段输入。相比自由协作，流水线结构清晰、可控、易调试，适合流程固定的任务。核心：阶段衔接、数据流、失败重试、断点恢复。

```mermaid
flowchart LR
    A[输入] --> B[阶段1<br/>检索]
    B --> C[阶段2<br/>分析]
    C --> D[阶段3<br/>生成]
    D --> E[阶段4<br/>审核]
    E --> F[输出]
    C -.失败.-> C
    D -.重试.-> D
```

## 核心机制

- **阶段衔接**：定义每阶段输入输出 schema，保证数据契约清晰。
- **数据流**：支持并行阶段（无依赖可并发）、条件分支（按结果走不同路径）。
- **失败重试**：单阶段失败可独立重试（带退避），不影响已完成阶段。
- **断点恢复**：记录每阶段状态，崩溃后从断点继续而非重头再来。

## 模式对比

| 模式 | 特点 | 适用 |
|---|---|---|
| 串行流水线 | 阶段顺序执行 | 强依赖流程 |
| DAG 编排 | 支持并行/分支 | 复杂依赖 |
| 状态机 | 显式状态与转移 | 强流程约束 |
| Orchestrator | 主 Agent 动态规划 | 非固定流程 |

## 代码：带重试的流水线骨架

```python
def run_pipeline(stages, data, state_store):
    for stage in stages:
        if state_store.done(stage.id):
            data = state_store.load(stage.id)
            continue
        for attempt in range(stage.max_retry):
            try:
                data = stage.run(data)
                state_store.save(stage.id, data)
                break
            except Exception:
                if attempt == stage.max_retry - 1: raise
                backoff(attempt)
    return data
```

## 面试追问链

- **Q：流水线 vs Orchestrator 怎么选？** → 流程固定、阶段明确用流水线（可控可调试）；流程动态、需 AI 规划用 Orchestrator（灵活）。
- **Q：为什么要断点恢复？** → 长流程可能中途失败，记录每阶段状态可从断点续跑，避免重复计算与费用。
- **Q：如何处理阶段失败？** → 单阶段独立重试（指数退避）、降级策略、或跳过非关键阶段。
- **Q：并行阶段如何保证正确？** → 用 DAG 明确依赖关系，无依赖阶段可并发，汇合阶段等所有前驱完成。
- **Q：数据契约为什么重要？** → 阶段间靠 schema 传递，契约清晰才能独立开发/测试各阶段，避免隐式耦合。

## 推荐学习资源

- [LangGraph：DAG 式工作流](https://langchain-ai.github.io/langgraph/)
- [Apache Airflow：工作流编排](https://airflow.apache.org/)
- [Temporal：持久化工作流](https://temporal.io/)

## 关联技能点

→ `orchestrator`、`state-machine`、`parallel-call`、`agent-framework`、`hitl`、`tracing`

