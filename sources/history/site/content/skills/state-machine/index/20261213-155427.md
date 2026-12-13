+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "任务状态机"
skill_id = "state-machine"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Agent 任务状态机：显式状态、转换守卫、断点恢复、循环控制与幂等执行。"
math = false
+++

# 任务状态机

> **等级**：高阶 ｜ **子领域**：多智能体编排 ｜ **技能 ID**：`state-machine`

## 技能概述

自由文本的 Agent 循环很难调试：任务卡在哪里、是否重复执行、失败后能否恢复，往往只能靠猜。状态机把工作流拆成有限状态与显式转换，用 guard 决定何时进入下一步，用 action 记录副作用，用 checkpoint 支持断点恢复。它既保留 Agent 的灵活性，又提供工程系统的确定性。

主线：**状态定义 → 转换守卫 → 动作与副作用 → 检查点 → 恢复与循环控制**。

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> PLANNING: start
    PLANNING --> EXECUTING: plan_ready
    EXECUTING --> VERIFYING: step_done
    VERIFYING --> EXECUTING: retry
    VERIFYING --> DONE: verified
    EXECUTING --> FAILED: error_budget_exceeded
    FAILED --> PLANNING: replan
    DONE --> [*]
```

## 核心机制

### 1. 状态与事件

推荐把状态放在持久化存储中，而不是只存在 prompt 里：
```python
class State(str, Enum):
    INIT = "init"
    PLANNING = "planning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    FAILED = "failed"
    DONE = "done"
```

事件驱动转换：
```python
TRANSITIONS = {
    (State.INIT, "start"): State.PLANNING,
    (State.PLANNING, "plan_ready"): State.EXECUTING,
    (State.EXECUTING, "step_done"): State.VERIFYING,
    (State.VERIFYING, "verified"): State.DONE,
    (State.VERIFYING, "retry"): State.EXECUTING,
    (State.VERIFYING, "replan"): State.PLANNING,
}
```

### 2. Guard 与 Action

- Guard：转换前必须满足的条件，例如预算未耗尽、依赖已完成、权限已批准。
- Action：转换时执行的副作用，例如写文件、调用工具、发送消息。
- 副作用应记录到 event log，支持审计与重放。

### 3. 断点恢复

checkpoint 至少包含：
- 当前状态与事件序号。
- 已完成任务结果与 artifact 引用。
- 工具调用结果与幂等键。
- 失败计数、重试次数和预算消耗。

恢复时从最后一次成功 checkpoint 读取，而不是从对话摘要猜测。

### 4. 循环控制

必须设置：
- 最大步数与 token 预算。
- 单状态超时。
- 重复动作检测。
- 失败升级策略：重试 → 改计划 → 请求人工。

## 代码骨架

```python
def advance(state, event, ctx):
    nxt = TRANSITIONS.get((state.name, event))
    if nxt is None:
        raise InvalidTransition(state.name, event)
    if not guard_ok(nxt, ctx):
        return state

    apply_actions(nxt, ctx)
    state.name = nxt
    ctx.store.checkpoint({"state": nxt, "event": event, "ctx": ctx.snapshot()})
    return state
```

工程要点：
- 每次工具调用要有幂等键，避免恢复后重复扣费/重复写库。
- 状态名和事件名保持稳定，便于日志查询。
- 对不可逆操作建立人工确认状态。

## 对比表

| 模式 | 可控性 | 灵活性 | 适用 |
|---|---:|---:|---|
| 纯 ReAct 循环 | 低 | 高 | 探索型任务 |
| 有限状态机 | 高 | 中 | 稳定业务流程 |
| 状态机 + 子 Agent | 高 | 高 | 复杂协作任务 |
| DAG 工作流 | 最高 | 低 | 确定性强流程 |

## 面试追问链

- **Q：为什么 Agent 需要状态机？** → 让任务进度可观测、可恢复、可审计，避免无限循环。
- **Q：guard 和 prompt 约束区别？** → guard 是代码层硬条件，prompt 约束可能被模型忽略。
- **Q：断点恢复为什么不能只靠摘要？** → 摘要会丢精确事件序号和幂等键。
- **Q：如何处理循环重试？** → 设置次数上限与状态升级路径。
- **Q：状态机和 DAG 怎么选？** → 分支不确定用状态机，固定依赖用 DAG。
- **Q：如何做审计？** → 所有事件、守卫结果、动作和工具调用写入持久日志。

## 推荐学习资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [ReAct 论文 (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)
- [LlamaIndex Agents](https://docs.llamaindex.ai/en/stable/module_guides/delegating/)
- [AWS Step Functions 状态机概念](https://docs.aws.amazon.com/step-functions/latest/dg/concepts-state.html)

## 关联技能点

→ `agent-framework`、`agentops`、`subagent-dispatch`、`agent-handoff`、`pipeline-orch`、`orchestrator`

