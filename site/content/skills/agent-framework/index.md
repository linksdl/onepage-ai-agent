+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Agent 框架工程"
skill_id = "agent-framework"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "Agent 框架工程：状态机式编排（LangGraph）、断点恢复、人机协同、显式状态图、行为树、重试预算与无进展检测，含对比表与面试追问链。"
math = false
+++

# Agent 框架工程

> **等级**：进阶 ｜ **子领域**：多智能体编排 ｜ **技能 ID**：`agent-framework`

## 技能概述

把 LLM 从"单次问答"变成可靠的 Agent，靠的不是提示词堆砌，而是**显式的工程化编排**。 matured 的做法是用**状态机/图**（如 LangGraph）把流程建模成节点（模型调用/工具）+ 边（条件路由）+ 共享 State，而非隐式地在 prompt 里写完整个流程。这样可获得**断点恢复、人机协同（human-in-the-loop）、可观测、可测试**。协作拓扑（多 Agent）只是状态图的一种特例。另一类范式是**行为树**，适合任务分解与失败恢复，但要牢记"**恢复成功 ≠ 任务成功**"，并设**重试预算与无进展检测**防止死循环。

主线：**ReAct 循环 → 显式状态图 → 断点与恢复 → 人机协同 → 行为树与防失控**。

```mermaid
flowchart TD
    A[共享 State] --> B[节点: 模型调用]
    B --> C[条件边: 路由判断]
    C -->|调工具| D[节点: 工具执行]
    D --> A
    C -->|需人工| E[中断等待 human]
    E --> A
    C -->|完成| F[终态]
    C -->|失败| G[重试/恢复<br/>预算检查]
    G --> A
```

## 显式状态图（LangGraph 范式）

- **节点（Node）**：一步计算——调用模型、执行工具、处理逻辑；
- **边（Edge）**：普通边或**条件边**（根据 State 决定下一步路由），实现分支/循环；
- **共享 State**：贯穿全流程的数据结构（消息历史、中间结果、计数器），节点读写它；
- **检查点（Checkpointer）**：每步持久化 State，支持**断点恢复**（进程挂了从检查点继续）、时间旅行调试；
- **中断（interrupt）**：在关键节点暂停等待人工审批/输入（人机协同）。

相比"一个大 prompt 里让模型自己决定所有步骤"，显式图把控制流从模型手里收回到代码里，**可控、可测、可恢复**。多 Agent 协作（见 `a2a`、`agent-handoff`）本质是图里多个角色节点 + 路由边。

## 行为树与恢复的正确性

行为树（Behavior Tree）用树状结构组织"选择/序列/条件/动作"，在游戏 AI 和机器人中成熟，适合任务分解与 fallback。但关键警示：

- **恢复成功 ≠ 任务成功**：某个 fallback 分支执行成功，不代表整体任务目标达成。必须明确区分"子步骤成功"与"任务终态成功"，用终态判定（见 `agent-eval`）；
- **重试预算**：无限重试会烧钱、卡死。给每个故障点设最大重试次数/时间预算，超限则升级或失败退出；
- **无进展检测（no-progress）**：检测"连续多步状态未变化/重复同一动作"，及时中止循环（对应 `agent-eval` 的轨迹分析）；
- **幂等与副作用控制**：重试可能重复执行有副作用的工具，需幂等设计或补偿。

## 人机协同

- **审批门**：敏感操作（付款、删除、对外发送）前中断等待确认；
- **澄清**：低置信度或信息不足时向人提问，而非猜测；
- **接管**：超出能力时移交人类（见 `agent-handoff` 的状态迁移）；
- **可解释**：把决策依据写进 State/trace 供人 review（见 `ad-interpret`、`tracing`）。

## 与其它范式对比

| 范式 | 控制流位置 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 单体 Prompt/ReAct | 模型内部 | 灵活、开发快 | 不可控、难恢复、不稳定 |
| 显式状态图 | 代码（图结构） | 可控、可恢复、可测 | 需预先设计流程 |
| 行为树 | 代码（树结构） | 任务分解/恢复清晰 | 终态判定易混淆 |
| 多 Agent 自由协作 | Agent 间协商 | 应对开放任务 | 难调试、成本高 |

## 面试追问链

1. **Q**：为什么要显式状态图而不是让模型在一个 prompt 里自主完成？
   **A**：显式图把控制流收归代码，获得可控路由、断点恢复、人机中断、可测试与可观测；模型自主流程黑盒、难恢复、易陷入循环，生产不可用。
2. **Q**：为什么"恢复成功 ≠ 任务成功"？
   **A**：fallback 分支执行成功只说明局部动作完成，整体任务目标未必达成；必须用独立终态判定衡量任务是否真正完成，避免被局部成功误导。
3. **Q**：为什么要设重试预算和无进展检测？
   **A**：Agent 可能在失败动作上无限重试或原地打转，耗尽成本且卡死。预算与无进展检测能及时止损、升级人工或明确失败。
4. **Q**：多 Agent 协作和状态图的关系？
   **A**：多 Agent 协作是状态图的一种特例——不同 Agent 作为节点，消息/委托作为边，共享或传递 State。用统一状态图建模比让 Agent 自由协商更可控。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：通用 Agent：原理与实现（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 20「通用 Agent：原理与实现」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`具身智能 Agent（一）：通用 Agent：原理与实现`、`Part I. 通用 Agent：原理与实现`、`1. 从 LLM 到 Agent`、`先看一个真正需要 Agent 的任务`、`模型不等于执行系统`、`同一请求的三种执行方式`、`2. 自回归模型、Token 与 Messages`、`先理解模型到底生成了什么`、`从文本到决策概率`、`Messages 与上下文窗口`、`3. Chat Template 与 Model Interface`、`为什么不能直接把一个 Python 字典交给模型？`、`Exact tool serialization depends on the model template.`、`4. Tools、Function Calling 与 CodeAct`、`一次 Function Calling 究竟怎样发生？`、`Runnable Python`、`Teaching dispatcher for a single trusted tool.`、`Example code action`、`工具契约`、`三种动作表示`、`A conceptual code action, not a tool implementation.`、`5. ReAct 与 Agent Loop`、`看一条有错误恢复的完整执行记录`、`6. 从零实现最小 Agent Harness`

完整推导、公式与案例见课程原文：[通用 Agent：原理与实现 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [ReAct 论文 (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)
- [Behavior Trees in Robotics (arXiv:1709.00084)](https://arxiv.org/abs/1709.00084)
- [LlamaIndex Agents](https://docs.llamaindex.ai/en/stable/module_guides/delegating/)

## 关联技能点

→ `agent-handoff`、`agent-eval`、`agent-product`、`a2a`、`mcp`、`tracing`
