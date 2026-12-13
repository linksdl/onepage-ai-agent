+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Agent Harness 工程"
skill_id = "harness"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Agent Harness 工程：上下文准备、工具调度、进度保存、结果验证、中断恢复、类型化技能契约、幂等账本与动作护栏。"
math = false
+++

# Agent Harness 工程

> **等级**：进阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`harness`

## 技能概述

Agent Harness 是“模型之外的执行骨架”：负责把一次模糊目标变成可恢复、可验证、可审计的执行过程。它要处理上下文准备、工具调度、进度保存、结果验证、中断恢复、权限护栏和人工接管。没有 Harness，Agent 只是一段会调用工具的循环；有了 Harness，才有任务状态、完成条件、重试预算、幂等账本和后置条件评估。

主线是：**目标 → 上下文与契约 → 计划 → 工具执行 → 后置验证 → 状态保存 → 恢复/升级**。

```mermaid
flowchart TD
    G[用户目标] --> C[上下文准备<br/>资料/工具/历史/约束]
    C --> P[计划与技能契约]
    P --> E[工具调度 + 幂等账本]
    E --> V[结果验证<br/>前置/后置条件]
    V --> S[状态检查点]
    S --> D{完成?}
    D -->|否| R[重试/改计划/人工接管]
    R --> P
    D -->|是| A[提交结果与审计]
```

## 关键要点

- **上下文准备**：只给模型当前步骤需要的资料、工具说明、历史摘要和约束，避免上下文膨胀与注意力稀释。
- **工具调度**：工具不是越多越好；需要 schema、权限、速率、超时、幂等键和失败分类。
- **进度保存**：每完成一个可验证阶段写 checkpoint，记录已完成动作、待办、工具结果摘要和下一步。
- **结果验证**：不能相信“模型说自己完成了”。要用前置条件、后置条件、单元测试、查询比对或外部状态验证。
- **中断恢复**：进程重启、工具超时、用户插话后，应从最近一致的 checkpoint 恢复，而不是重新执行全部动作。
- **闭环反馈**：每次失败要变成结构化反馈（错误类型、证据、可修动作），进入下一轮循环。
- **人工接管**：超过预算、风险过高或状态 UNKNOWN 时，升级给人类确认（见 `hitl`）。

## Harness 组件

| 组件 | 责任 | 失败风险 |
| --- | --- | --- |
| Context Builder | 组装最小必要上下文 | 信息缺失或上下文污染 |
| Planner | 目标分解与步骤排序 | 计划漂移、子目标冲突 |
| Tool Router | 选工具、校验参数、限流 | 越权调用、参数错配 |
| State Store | checkpoint、日志、账本 | 状态不一致、重复执行 |
| Verifier | 前置/后置条件评估 | 假完成、错误成功 |
| Guardrail Layer | 动作与输出约束 | 危险操作、数据泄露 |
| Recovery Manager | 重试、回滚、升级 | 无限重试、卡死 |
| Reporter | 向用户/系统调用方汇报 | 不可解释、缺证据 |

## 类型化技能契约

把技能定义为可检查的契约，而不是自然语言说明：

```json
{
  "name": "deploy_service",
  "inputs": {"service": "string", "env": "prod|staging"},
  "preconditions": ["构建产物存在", "目标环境允许发布"],
  "postconditions": ["健康检查结果通过", "版本号已更新"],
  "side_effects": ["修改线上配置"],
  "retry_policy": {"max": 2, "backoff": "exponential"},
  "requires_confirmation": true
}
```

契约的价值：

- 模型知道什么时候能调用技能；
- 系统能在执行前检查前置条件；
- 执行后能自动验证后置条件；
- 高风险副作用可以强制确认；
- 失败重试有明确预算。

## 幂等与状态对账

写操作必须考虑“调用一次”和“调用多次”的后果：

- 为每个外部写操作生成幂等键；
- 记录调用状态：`pending / success / failed / unknown`；
- 对 `unknown` 不盲目重试，先查询外部系统对账；
- 跨进程重启后从账本恢复，而不是依赖模型记忆；
- 不可逆动作必须二次确认并写审计记录。

这对应分布式系统里的“至多一次/至少一次/恰好一次”问题，Harness 通常用幂等键 + 对账把实际效果收敛到一次。

## 后置条件与 UNKNOWN

后置条件评估常见三种结果：

| 结果 | 含义 | 处理 |
| --- | --- | --- |
| PASS | 外部状态满足目标 | 写 checkpoint，进入下一步 |
| FAIL | 明确未满足 | 根据错误类型重试或改计划 |
| UNKNOWN | 无法判断 | 查询对账、补证据、升级人工 |

UNKNOWN 是最危险的状态：模型常把它当成成功或失败继续推进。Harness 必须显式把它当作独立分支，避免“没验证就算完成”。

## 动作护栏四层

1. **意图层**：目标是否允许、是否在用户授权范围；
2. **计划层**：步骤是否涉及高风险资源或不可逆动作；
3. **工具层**：工具白名单、参数 schema、权限和速率；
4. **结果层**：执行结果是否满足后置条件、是否产生副作用泄漏。

详见 `guardrails`。Harness 应把护栏做成 middleware，让所有计划路径都经过同一检查，而不是在个别工具里零散实现。

## 插件化与极简核心

| 路线 | 思路 | 优点 | 风险 |
| --- | --- | --- | --- |
| 插件化 Harness | 上下文源、工具、验证器都可插拔 | 适应复杂业务 | 抽象层多、调试困难 |
| 极简核心 Harness | 只保留状态机、工具调用、验证 | 易理解、可控 | 复杂场景需手写集成 |

建议从极简核心开始：状态机 + 工具注册表 + checkpoint + verifier。只有当多业务线重复需求出现时，再抽象插件接口。

## 面试追问链

1. **Q**：Harness 和 Agent 框架有什么区别？
   **A**：Agent 框架提供模型、工具和循环抽象；Harness 更关注执行质量工程：状态、恢复、验证、幂等、护栏和审计。框架负责“能跑”，Harness 负责“可靠地跑”。

2. **Q**：为什么需要 checkpoint？
   **A**：长任务会遇到超时、限流、用户中断和进程重启。checkpoint 保存已验证的状态，让系统从一致点恢复，避免重复副作用和上下文丢失。

3. **Q**：模型说任务完成了，系统为什么还要验证？
   **A**：模型输出只是声明，不代表外部世界状态已改变。必须用测试、查询结果、文件内容、健康探针等后置条件验证，才能把任务标记为完成。

4. **Q**：工具调用返回超时后该不该重试？
   **A**：不能直接重试写操作。应查账本状态并到外部系统对账；若能确认未执行，再带幂等键重试。否则盲目重试可能造成重复扣款、重复发布或重复写入。

5. **Q**：什么时候转人工最合适？
   **A**：超过重试预算、代价不可逆、权限不足、后置条件为 UNKNOWN、风险分级高或用户偏好需要确认时。好的 Harness 会把升级原因和当前证据一起交给人类。

## 推荐学习资源

- [ReAct 论文 (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)
- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [LlamaIndex Agents](https://docs.llamaindex.ai/en/stable/module_guides/delegating/)
- [OpenAI Function Calling 指南](https://platform.openai.com/docs/guides/function-calling)
- [Saga 模式论文](https://www.cs.cornell.edu/andru/cs711/2002fa/reading/sagas.pdf)

## 关联技能点

`agent-framework`（Agent 框架）、`agentops`（Agent 运维）、`agent-handoff`（任务交接）、`agent-eval`（Agent 评测）、`guardrails`（护栏设计）、`hitl`（人工确认门）、`tracing`（追踪）、`agent-skills`（技能封装）。
