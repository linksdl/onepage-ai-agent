+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机器人技术路线规划"
skill_id = "embodied-roadmap"
level = "资深"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "机器人技术路线规划：从 demo 到产品的成功率、安全、成本权衡，含对比表与面试追问链。"
math = false
+++

# 机器人技术路线规划

> **等级**：资深 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`embodied-roadmap`

## 技能概述

机器人领域的 demo 往往惊艳，但从 demo 走向**可靠产品**是巨大的工程鸿沟。技术路线规划要系统权衡三大约束：**成功率**（长程、跨场景可靠性）、**安全**（人机协作、失败可控）、**成本**（硬件、数据、推理、运维）。核心判断：什么场景先落地（ODD 式边界）、用什么技术栈（学习 vs 规则 vs 混合）、如何分阶段验证与迭代。这与 `agent-product`（Agent 从 demo 到生产）、`ad-safety`（功能安全）、`algo-arch`（技术选型）思维相通，但面对物理世界的特殊性（试错成本高、安全攸关）。

主线：**demo 与产品的差距 → 三大约束（成功率/安全/成本）→ 场景选择 → 技术栈决策 → 分阶段落地**。

```mermaid
flowchart TD
    A[技术 demo] --> B{产品化差距}
    B --> C[成功率<br/>长程/泛化/鲁棒]
    B --> D[安全<br/>失败可控/人机]
    B --> E[成本<br/>硬件/数据/推理]
    C & D & E --> F[场景与ODD选择]
    F --> G[技术栈决策<br/>学习/规则/混合]
    G --> H[分阶段验证迭代]
    H --> I[可靠产品]
```

## demo 到产品的差距

| 维度 | demo | 产品 |
| --- | --- | --- |
| 成功率 | 挑选 case、单次展示 | 长程、跨场景稳定高成功 |
| 环境 | 受控、精心布置 | 真实多变、长尾 |
| 失败 | 重来即可 | 失败代价高（损坏/伤人） |
| 成本 | 不计 | 必须可控可规模 |
| 可靠性 | 偶发成功可接受 | 7×24 稳定、可维护 |

## 三大约束的权衡

- **成功率**：长程任务误差累积（见 `bench-embodied` 的序列完成率、`agent-eval` 的过程指标），跨场景/跨本体泛化（见 `cross-embod`、`embodied-scaling`）；需数据飞轮与闭环迭代（见 `data-loop`）；
- **安全**：物理世界失败可能伤人损物，需安全兜底、力控/柔顺、故障降级、人机协作规范（见 `ad-guardrail`、`contact-mech`、`ad-safety` SOTIF 思想）；
- **成本**：硬件（本体/传感器/算力，见 `ad-hw`、`edge-infer`）、数据（采集标注，见 `embodied-data`）、推理（部署优化，见 `latency-tuning`、`quantization`）、运维（见 `mlops`、`agentops`）。

三者互相制约：提高成功率常增成本，加强安全可能降效率，降成本可能牺牲可靠性——**路线规划就是找平衡点**（见 `algo-arch`）。

## 场景与 ODD 选择

产品化第一步是**选对起步场景**：

- 从**结构化、重复、容错高**的场景入手（工厂搬运、仓储分拣），而非开放环境的家庭服务；
- 明确能力边界（ODD 式：什么条件下可用，超出则降级/人工，见 `ad-safety`）；
- 场景价值×可行性矩阵：需求真实、技术可达、成本可控（见 `algo-arch` 的决策框架）。

## 技术栈决策

- **纯学习**：灵活、处理复杂场景，但可靠性/安全难保证；
- **纯规则/控制**：可靠可控，但难处理开放场景；
- **混合**（主流）：学习做高层决策/感知，规则与控制做底层安全兜底（见 `ad-guardrail`、`agent-framework`、`rl-agent`）；
- **分阶段**：先易后难、先受限后开放、仿真验证→封闭场地→真实部署（见 `closed-loop-eval`、`digital-twin`）。

## 面试追问链

1. **Q**：机器人 demo 和产品化的核心差距？
   **A**：demo 在受控环境展示单次成功，产品要在真实多变环境长程稳定、安全可控、成本可规模。失败代价、可靠性、可维护性要求完全不同。
2. **Q**：技术路线规划要考虑哪三大约束，如何权衡？
   **A**：成功率（长程/泛化/鲁棒）、安全（失败可控/人机协作）、成本（硬件/数据/推理/运维）。三者互相制约，需在目标场景约束下找平衡——用 ODD 界定边界、混合技术栈保障安全、分阶段验证控制风险。
3. **Q**：为什么起步场景选择很重要？
   **A**：结构化、重复、容错高的场景（工厂/仓储）更容易产品化；开放环境家庭服务难得多。选对场景能在可控范围积累数据与可靠性，再逐步扩展（见 `algo-arch` 的价值×可行性）。
4. **Q**：为什么主流用"学习+规则"混合技术栈？
   **A**：学习擅长复杂感知与决策但可靠性/安全难保证，规则/控制可靠可控但不灵活。混合让学习在 ODD 内发挥、规则做安全兜底，兼顾智能与安全（见 `ad-guardrail`、`agent-framework`）。

## 推荐学习资源

- [Robotics 产业落地分析 (McKinsey)](https://www.mckinsey.com/industries/automotive-and-assembly/our-insights)
- [SOTIF ISO 21448](https://www.iso.org/standard/77490.html)
- [具身智能综述](https://arxiv.org/search/?query=embodied+AI+survey&searchtype=all)
- [Agent Product 思想（可靠性/成本/灰度）](https://langchain-ai.github.io/langgraph/)

## 关联技能点

`agent-product`（Agent 产品架构）、`ad-safety`（功能安全与法规）、`algo-arch`（算法选型）、`bench-embodied`（具身评测基准）、`cross-embod`（跨本体混训）、`embodied-scaling`（具身缩放）、`ad-guardrail`（安全护栏）、`data-loop`（数据闭环）、`contact-mech`（接触力学）。
