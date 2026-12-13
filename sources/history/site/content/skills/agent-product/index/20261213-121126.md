+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Agent 产品架构"
skill_id = "agent-product"
level = "资深"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Agent 产品架构：从 demo 到生产的可靠性、成本、灰度与可观测性，含对比表与面试追问链。"
math = false
+++

# Agent 产品架构

> **等级**：资深 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`agent-product`

## 技能概述

Agent 的 demo 往往很惊艳，但**从 demo 到生产**是另一回事：生产环境要求**可靠性**（长程任务不崩、失败可恢复）、**成本可控**（token/工具调用费用随规模增长）、**可观测与可追溯**（出问题能定位）、**灰度与回滚**（变更不炸全量用户）。这需要一整套产品化架构：显式编排（见 `agent-framework`）、回归评测（见 `agent-eval`）、成本治理（见 `cost-ctrl`）、监控告警（见 `tracing`）、渐进式发布。核心心态是把 Agent 当作**概率性、有副作用、成本不确定的服务**来工程化，而非确定性的函数。

主线：**可靠性设计 → 成本治理 → 可观测性 → 灰度发布 → 反馈闭环**。

```mermaid
flowchart TD
    A[Agent Demo] --> B[可靠性<br/>重试/恢复/兜底]
    B --> C[成本治理<br/>模型路由/缓存/预算]
    C --> D[可观测性<br/>trace/指标/日志]
    D --> E[回归评测门禁]
    E --> F[灰度发布 + 回滚]
    F --> G[线上反馈 → 回归集回灌]
    G --> B
```

## 可靠性设计

- **失败是常态**：工具超时、API 限流、模型幻觉、外部数据变化都要预期；用重试 + 退避 + 熔断（见 `go-lang` 的服务实践）；
- **恢复而非崩溃**：检查点/断点恢复（见 `agent-framework`）、错误分类处理、优雅降级；
- **副作用可控**：写操作幂等、敏感操作审批门（human-in-the-loop）、失败补偿（见 `agent-handoff`）；
- **确定性兜底**：关键路径用规则/确定性逻辑兜底，AI 只在其擅长的模糊环节发挥作用（见 `ad-guardrail` 的兜底思想）；
- **SLO 定义**：任务成功率、P95 时延、介入率作为服务等级目标。

## 成本治理

Agent 成本来自：多轮 LLM token、工具/API 调用、长上下文。治理手段：

- **模型路由**：简单步骤用小模型/快模型，难题才升级大模型（见 `cost-ctrl`、`slm`）；
- **缓存与 prompt 复用**：prefix caching、结果缓存，避免重复计算（见 `llm-system`、`latency-tuning`）；
- **上下文裁剪**：只把相关信息放进上下文（RAG/摘要，见 `agent-handoff`）；
- **预算上限**：单任务设 token/费用/步数预算，超限中止；
- **成本可观测**：按任务/用户/功能维度归因成本，发现"烧钱大户"。

## 可观测性与评测门禁

- **全链路 trace**：记录每步 prompt、模型输出、工具调用、耗时、成本，支持回放（见 `tracing`、`agent-eval` 的轨迹分析）；
- **指标监控**：成功率、步数、介入率、待定率、成本、时延的 dashboards 与告警；
- **回归门禁**：上线前用回归评测集卡点，指标退化则阻止发布（见 `agent-eval`、`eval-protocol`）；
- **异常检测**：无进展、循环、成本突增自动告警。

## 灰度与发布

- **渐进式发布**：内部 → 小流量 → 全量，观察核心指标；
- **A/B 实验**：固定变量对比（见 `agent-eval`），验证改动收益；
- **快速回滚**：配置化开关（feature flag）与版本化 prompt/模型，出问题秒级回退；
- **用户反馈闭环**：线上失败案例回灌回归集，形成数据飞轮（见 `data-quality`、`mlops`）。

## Demo 到生产的差距

| 维度 | Demo | 生产 |
| --- | --- | --- |
| 成功率 | 挑 case 展示 | 长尾也要可靠，有 SLO |
| 失败处理 | 演示时不出错 | 预期失败、可恢复、可降级 |
| 成本 | 不计 | 按任务归因、有预算 |
| 变更 | 随便改 | 回归门禁、灰度、回滚 |
| 排障 | 看输出 | 全链路 trace + 告警 |

## 面试追问链

1. **Q**：Agent demo 和生产的本质差距在哪？
   **A**：demo 在受控 case 下展示能力，生产要面对长尾、失败、成本与规模。生产把 Agent 当作概率性、有副作用、成本不确定的服务来工程化，强调可靠性、可观测、成本控制与渐进发布。
2. **Q**：为什么要给 Agent 设预算上限？
   **A**：长程 Agent 可能陷入循环或过度调用工具，token/API 费用失控。设 token/步数/费用预算并超限中止，是可控成本与防止失控的关键。
3. **Q**：为什么上线要有回归门禁和灰度？
   **A**：Agent 的改动（prompt/模型/工具）容易产生非预期退化。回归集在上线前拦截退化，灰度在小流量观察真实指标，二者降低变更风险，出问题可快速回滚。
4. **Q**：可观测性对 Agent 为什么特别重要？
   **A**：Agent 决策链长且概率性，出问题时仅看最终输出无法定位是感知、规划还是工具环节出错。全链路 trace 支持逐步回放与成本/时延归因，是调试与优化的基础。

## 推荐学习资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [AgentBench 论文 (arXiv:2308.03688)](https://arxiv.org/abs/2308.03688)
- [SWE-bench 评测](https://www.swebench.com/)
- [ReAct 论文 (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)

## 关联技能点

`agent-framework`（Agent 框架工程）、`agent-eval`（Agent 评测）、`agent-handoff`（任务交接）、`tracing`（可观测性）、`cost-ctrl`（成本治理）、`llm-system`（推理系统）、`eval-protocol`（评测协议）、`mlops`（MLOps）。
