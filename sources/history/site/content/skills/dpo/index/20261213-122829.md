+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "DPO"
skill_id = "dpo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "DPO：直接偏好优化、无奖励模型的推导与应用、IPO/KTO/ORPO/SimPO 变体，含对比表与面试追问链。"
math = false
+++

# DPO

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`dpo`

## 技能概述

DPO（Direct Preference Optimization）用偏好数据（chosen/rejected 回答对）**直接优化策略**，跳过传统 RLHF 中"训练奖励模型 + 在线 RL"的复杂流程。关键推导：KL 正则的 RLHF 最优策略与奖励函数存在解析关系，把奖励用策略本身表示后，偏好概率（Bradley-Terry）可写成只含策略的函数，于是最大化偏好似然即可——**无需显式奖励模型、无需在线采样**（见 `rl-agent`）。它简单、稳定、离线高效，后续有 IPO/KTO/ORPO/SimPO 等改进变体。

主线：**RLHF 的复杂性 → DPO 推导 → 损失函数 → 变体（IPO/KTO/ORPO/SimPO）→ 实践要点**。

```mermaid
flowchart TD
    A[偏好数据<br/>chosen > rejected] --> B[DPO 损失<br/>直接用策略表示奖励]
    B --> C[优化策略 πθ]
    C --> D{变体}
    D --> E[IPO: 防过拟合]
    D --> F[KTO: 无需参考模型]
    D --> G[ORPO: 融合 SFT]
    D --> H[SimPO: 无参考+长度归一]
```

## 从 RLHF 到 DPO

传统 RLHF 三阶段：SFT → 训奖励模型 RM → 用 PPO 优化（需在线采样 + RM + value model），复杂且不稳。DPO 的关键洞察：带 KL 约束的最优策略满足

$$r^*(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)}+Z(x)$$

即可用策略与参考模型的对数比表示奖励。代入 Bradley-Terry 偏好模型，得到 DPO 损失：

$$\mathcal{L}_{DPO}=-\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_c|x)}{\pi_{ref}(y_c|x)}-\beta\log\frac{\pi_\theta(y_r|x)}{\pi_{ref}(y_r|x)}\right)\right]$$

- 无需训练 RM、无需在线 rollout，把对齐变成简单的**分类式损失**；
- $\beta$ 控制偏离参考模型的程度（KL 强度的代理）；
- 直观：提高 chosen 相对 rejected 的对数概率比。

## 变体对比

| 变体 | 改进 | 特点 |
| --- | --- | --- |
| DPO | 基础 | 依赖参考模型，可能过拟合偏好数据 |
| IPO | 改用identity映射替代 log-sigmoid | 缓解过拟合、对偏好噪音更稳 |
| KTO | 用二元"好/坏"反馈，无需成对偏好、无需参考 | 数据更易得 |
| ORPO | 把 SFT 损失与 odds-ratio 偏好项融合 | 单阶段，无需参考模型 |
| SimPO | 用序列平均对数概率 + 长度归一，无需参考 | 简单、长度偏置更小 |

**常见痛点**：DPO 会同时降低 chosen 和 rejected 的绝对概率（只优化相对差），可能导致生成质量下降；IPO/SimPO 等针对此改进。**参考模型**要冻结，$\beta$ 与学习率需调（过大偏离、过小不学）。

## 与其它对齐方法对比

| 方法 | 需 RM | 在线采样 | 数据 |
| --- | --- | --- | --- |
| PPO-RLHF | 是 | 是 | 偏好对训 RM |
| DPO | 否 | 否 | 偏好对 |
| KTO | 否 | 否 | 二元反馈 |
| RLHF vs DPO | DPO 简单稳定但受限于离线偏好数据质量 |

DPO 适合离线偏好数据充足的场景；需要在线探索/可验证奖励时用 RL（见 `rl-agent`）。

## 面试追问链

1. **Q**：DPO 为什么不需要奖励模型？
   **A**：推导表明 KL 正则 RLHF 的最优奖励可用最优策略与参考模型的对数比解析表示。把这个表达式代入偏好概率（Bradley-Terry），得到的损失只含策略，因此直接用偏好数据优化即可，无需单独训 RM。
2. **Q**：DPO 中的参考模型（π_ref）作用是什么？
   **A**：作为锚点约束策略不要偏离太远（KL 正则的代理），防止为了迎合偏好数据而退化/崩溃。需冻结，β 控制偏离强度。
3. **Q**：DPO 有什么局限，IPO/SimPO 怎么改进？
   **A**：DPO 可能同时降低 chosen/rejected 的绝对概率、过拟合偏好噪音、有长度偏置。IPO 用更稳的映射防过拟合；SimPO 用长度归一的平均对数概率且去掉参考模型，减轻长度偏置。
4. **Q**：什么时候用 DPO，什么时候用 PPO-RLHF？
   **A**：离线偏好数据充足、追求简单稳定用 DPO；需要在线探索、可验证奖励（如数学/代码）或更细粒度控制用 PPO-RLHF/RLVR（见 `rl-agent`）。

## 推荐学习资源

- [DPO 论文 (arXiv:2305.18290)](https://arxiv.org/abs/2305.18290)
- [IPO 论文 (arXiv:2310.12036)](https://arxiv.org/abs/2310.12036)
- [KTO 论文 (arXiv:2402.01306)](https://arxiv.org/abs/2402.01306)
- [Hugging Face DPO Trainer 文档](https://huggingface.co/docs/trl/dpo_trainer)

## 关联技能点

`rl-agent`（RL for Agent）、`a2c`（PPO）、`ft-tools`（微调工具）、`cpt`（继续预训练）、`decode-strategy`（解码策略）、`eval-protocol`（评测协议）、`distill`（知识蒸馏）、`llm-system`（推理系统）。
