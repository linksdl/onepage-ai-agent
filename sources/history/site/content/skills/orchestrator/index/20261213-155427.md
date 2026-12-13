+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "主从编排"
skill_id = "orchestrator"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Orchestrator 模式：主从式 Agent 编排、任务分派与结果汇总、子 Agent 生命周期管理与失败恢复，含架构、对比表、代码与面试追问链。"
math = false
+++

# orchestrator

> **等级**：高阶 ｜ **子领域**：多智能体编排 ｜ **技能 ID**：`orchestrator`

## 技能概述

Orchestrator（主从编排）是 Agent 系统的核心模式：一个主 Agent（Orchestrator）负责理解任务、拆解分派、协调执行、汇总结果；多个 Worker（子 Agent 或工具）专注具体子任务。相比让所有 Agent 平等协作，主从模式职责清晰、可控性强，是工业界主流架构。

```mermaid
flowchart TD
    A[用户任务] --> B[Orchestrator<br/>规划与拆解]
    B --> C[任务分派]
    C --> D1[Worker 1: 检索]
    C --> D2[Worker 2: 分析]
    C --> D3[Worker 3: 执行]
    D1 & D2 & D3 --> E[结果汇总]
    E --> F{质量检查}
    F -->|不合格| B
    F -->|合格| G[返回用户]
```

## 核心职责

- **任务拆解**：把复杂任务分成可并行的子任务，明确每个 Worker 的输入输出。
- **分派策略**：静态 Worker 池 vs 运行时按需派生；按能力/负载选择。
- **结果汇总**：合并多 Worker 输出，处理冲突、去重、一致性校验。
- **生命周期与恢复**：管理 Worker 的创建/超时/重试，某 Worker 失败时的降级或重派。

## 模式对比

| 模式 | 特点 | 适用 |
|---|---|---|
| Orchestrator-Worker | 主从清晰、集中控制 | 大多数任务 |
| 流水线（Pipeline） | 阶段串行衔接 | 固定流程 |
| 群聊（Group Chat） | 平等讨论 | 需要多视角碰撞 |
| 状态机 | 显式状态转移 | 强流程约束 |

## 代码：Orchestrator 分派骨架

```python
def orchestrate(task, workers):
    subtasks = llm.plan(task)                 # 拆解
    results = {}
    for st in subtasks:
        w = pick_worker(st, workers)          # 选 Worker
        try:
            results[st.id] = w.run(st)
        except Exception as e:
            results[st.id] = {'error': str(e)}
            # 失败恢复：重试或重派
            results[st.id] = retry_or_reassign(st, workers)
    return llm.synthesize(task, results)      # 汇总
```

## 面试追问链

- **Q：Orchestrator 模式的核心价值？** → 集中规划与协调、职责清晰、可控可观测，避免多 Agent 平等协作的混乱与责任扩散。
- **Q：任务拆解粒度怎么把握？** → 太粗则 Worker 负担重、并行度低；太细则协调开销大；按可独立执行+可清晰定义输入输出为准。
- **Q：静态 Worker 池 vs 按需派生？** → 静态池启动快、资源可控；按需派生灵活、适合动态任务，但生命周期管理复杂。
- **Q：结果汇总如何处理冲突？** → 多源投票、可信度加权、交给 Orchestrator 辩证综合，或引入专门的评审 Agent。
- **Q：某 Worker 失败怎么办？** → 重试（带退避）、重派给其他 Worker、降级到简化策略，或把失败作为信息纳入最终结果的说明。

## 推荐学习资源

- [LangGraph：有状态的多 Agent 编排](https://langchain-ai.github.io/langgraph/)
- [Anthropic: Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- [AutoGen: 多 Agent 对话框架](https://microsoft.github.io/autogen/)

## 关联技能点

→ `multi-agent`、`planning`、`subagent-dispatch`、`pipeline-orch`、`state-machine`

