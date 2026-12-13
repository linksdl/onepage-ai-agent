+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "领域大模型落地方法论"
skill_id = "domain-llm"
level = "资深"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "领域大模型落地方法论：场景定义、数据、技术选型（RAG/CPT/SFT/对齐）、评测与部署迭代的完整路径，含对比表与面试追问链。"
math = false
+++

# 领域大模型落地方法论

> **等级**：资深 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`domain-llm`

## 技能概述

把通用大模型变成垂直领域（医疗、法律、金融、工业、客服）可用的系统，不是"喂点数据微调"就完事，而是一条完整路径：**场景定义 → 数据准备 → 技术选型（RAG/CPT/SFT/对齐）→ 训练适配 → 对齐安全 → 领域评测 → 部署迭代**。核心是**先判断问题性质**（缺知识？缺格式？缺推理？合规要求？）再选手段，而非迷信单一技术（见 `data-system`、`algo-arch`、`agent-product`）。

主线：**场景定义 → 数据 → 技术选型 → 适配训练 → 对齐安全 → 评测 → 部署迭代**。

```mermaid
flowchart TD
    A[场景定义<br/>需求/边界/合规] --> B[数据与知识准备]
    B --> C{缺什么?}
    C -->|知识/时效| D[RAG 检索增强]
    C -->|领域分布| E[CPT 继续预训练]
    C -->|格式/任务| F[SFT 指令微调]
    C -->|偏好/安全| G[对齐 RLHF/DPO]
    D & E & F & G --> H[领域评测]
    H --> I[部署 + 监控迭代]
    I --> A
```

## 技术选型：RAG vs CPT vs 微调

| 手段 | 解决什么 | 特点 |
| --- | --- | --- |
| RAG | 缺**知识**（尤其时效强、需溯源） | 不改权重、可更新、可溯源（见 `llm-system`） |
| CPT | 领域**语言分布/知识**深度适配 | 改权重、成本高、需大量语料（见 `cpt`） |
| SFT | 特定**任务格式/指令遵循** | 中成本、需标注数据（见 `ft-tools`） |
| 对齐（DPO/RLHF） | 偏好、风格、安全 | 需偏好数据（见 `rl-agent`） |
| Prompt/Skill | 轻量引导、快速验证 | 零成本起步（见 `prompt-eng`、`agent-skills`） |

**决策逻辑**：先试 prompt/RAG（快、可逆），不够再微调/CPT（重、持久）。很多"看起来需要微调"的问题其实 RAG 就能解决（见 `cpt` 的 RAG vs CPT）。

## 完整落地路径

1. **场景定义**：明确用户、任务、边界、成功标准、合规要求；
2. **数据准备**：领域语料/指令/偏好数据，清洗去重、质量把控（见 `data-pipeline`、`data-quality`）；
3. **底座选型**：开源/闭源、参数规模、许可证、能力匹配（见 `slm`、`algo-arch`）；
4. **适配训练**：按选型做 RAG/CPT/SFT/对齐，记录版本与配置（见 `mlops`、`tracing`）；
5. **对齐与安全**：领域安全规则、幻觉抑制、权限控制、审计（见 `agent-safety`、`eval-protocol`）；
6. **领域评测**：建**领域专属评测集**（典型+边界+合规），不能只看通用 benchmark（见 `eval-protocol`、`agent-eval`）；
7. **部署迭代**：灰度上线、监控、失败案例回流、持续迭代（见 `agentops`、`data-loop`、`agent-product`）。

## 常见陷阱

- **技术驱动而非场景驱动**：为微调而微调，没想清解决什么；
- **评测错位**：用通用榜单证明领域能力，或评测集被训练数据污染（见 `eval-protocol`）；
- **忽视合规**：医疗/金融/法律有强监管，需可解释、可溯源、人工兜底（见 `ad-interpret`、`ad-safety`）；
- **一次性交付**：部署后不监控不迭代，领域漂移导致效果下降（见 `distribution-shift`、`data-loop`）；
- **幻觉与越权**：领域模型"自信地编"或越权给建议，需 RAG grounding + 边界约束 + 人工审核。

## 面试追问链

1. **Q**：领域落地时怎么决定用 RAG 还是微调/CPT？
   **A**：看缺什么——缺知识/需时效与溯源用 RAG；缺领域语言分布/深度适配用 CPT；缺任务格式/指令遵循用 SFT。通常先试 prompt/RAG（快可逆），不够再上训练手段。
2. **Q**：为什么领域评测不能只看通用 benchmark？
   **A**：通用榜单不覆盖领域典型/边界/合规场景，且领域数据可能污染榜单。必须建领域专属评测集（覆盖真实任务分布与长尾）才能反映真实可用性。
3. **Q**：领域大模型落地的最大风险是什么？
   **A**：幻觉（自信地编）与合规/越权（医疗/金融/法律）。需 RAG grounding、边界约束、人工兜底、可解释与审计，而不只是追求准确率。
4. **Q**：为什么说领域落地是"完整路径"而非单一技术？
   **A**：从场景定义、数据、选型、训练、对齐、评测到部署迭代，任何环节缺失都会失败。技术只是其中一环，场景理解、数据质量、评测体系和持续运营同样关键。

## 推荐学习资源

- [Retrieval-Augmented Generation 论文 (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)
- [Instruction Tuning 综述 (arXiv:2308.10792)](https://arxiv.org/abs/2308.10792)
- [领域大模型落地实践综述](https://arxiv.org/search/?query=domain-specific+large+language+model+survey&searchtype=all)
- [Data-Centric AI](https://www.datacentricai.org/)

## 关联技能点

`data-system`（数据方法论）、`algo-arch`（算法选型）、`cpt`（继续预训练）、`ft-tools`（微调工具）、`llm-system`（检索增强）、`eval-protocol`（评测协议）、`agent-product`（Agent 产品架构）、`agentops`（Agent 运维）、`data-loop`（数据闭环）。
