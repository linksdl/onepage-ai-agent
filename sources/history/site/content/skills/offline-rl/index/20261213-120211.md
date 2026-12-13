+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "离线强化学习"
skill_id = "offline-rl"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "离线强化学习：数据集约束下的 CQL/IQL/BCQ、Decision Transformer、分布偏移与保守性，含公式、对比表与面试追问链。"
math = true
+++

# 离线强化学习

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`offline-rl`

## 技能概述

离线强化学习（Offline RL / Batch RL）**不与环境交互**，只用一个固定的历史数据集学策略。这避免了在线探索的成本/风险（机器人、医疗、推荐场景很关键），但带来核心难题：**分布偏移**——学到的策略会访问数据集中没见过的状态动作，Q 值在这些 OOD 区域被高估，策略越学越差。主流方法靠"保守性"（约束策略靠近数据）或转成序列建模（Decision Transformer）。

主线：**为什么离线 → 分布偏移与外推误差 → 保守方法（CQL/BCQ/IQL）→ 序列建模（DT）→ 应用**。

```mermaid
flowchart TD
    A[固定数据集 D] --> B[离线RL]
    B --> C[核心难题<br/>分布偏移/OOD高估]
    C --> D[保守方法]
    D --> D1[CQL<br/>压低OOD动作Q值]
    D --> D2[BCQ/TD3+BC<br/>约束策略近数据]
    D --> D3[IQL<br/>隐式策略约束]
    B --> E[序列建模]
    E --> E1[Decision Transformer<br/>条件序列生成]
    D1 & D2 & D3 & E1 --> F[离线学到策略]
    F --> G[部署/有限在线微调]
```

## 分布偏移与外推误差

离线 RL 的根本问题：TD 更新 $Q(s,a)\gets r+\gamma\max_{a'}Q(s',a')$ 中的 $\max$ 会挑出数据集中**没出现过但被高估**的动作（因为没数据约束，函数逼近器外推误差大），策略被诱导去执行这些 OOD 动作，形成正反馈崩坏。这与在线 RL（能通过交互纠正）本质不同。

## 保守方法

- **CQL（Conservative Q-Learning）**：在 Q 损失里加正则，**压低 OOD 动作的 Q 值**、抬高数据中动作的 Q：
$$L=L_{\text{TD}}+\alpha\big(\mathbb{E}_{s\sim D,a\sim\mu}[Q(s,a)]-\mathbb{E}_{(s,a)\sim D}[Q(s,a)]\big)$$
- **BCQ / TD3+BC**：显式约束策略输出接近数据集动作（BCQ 用生成模型 + 扰动，TD3+BC 在 actor 损失加行为克隆项），不偏离分布；
- **IQL（Implicit Q-Learning）**：完全不查询 OOD 动作——用期望回归（expectile）学状态价值，用 advantage 加权做策略提取，避免显式 max。

**共同思想**：宁可保守（牺牲最优性）也不能过于乐观（外推误差）。

| 方法 | 保守机制 |
| --- | --- |
| CQL | 正则压低 OOD Q |
| BCQ/TD3+BC | 行为克隆约束 |
| IQL | 避免查询OOD动作 |

## Decision Transformer

把 RL 转成**序列建模**：把轨迹当成 $(R,s,a,R,s,a,\dots)$ 序列（R 是"期望回报"），用 Transformer 自回归预测动作。推理时给定期望回报（return-to-go）作为条件，模型生成能达到该回报的动作序列。**不需要 Q 值/动态规划**，规避了外推误差，能利用 Transformer 的序列建模能力。适合数据质量高的场景。

## 应用与实践

离线 RL 适合**交互昂贵/危险**的场景：机器人（用示范数据集）、医疗、自动驾驶（日志数据）、推荐。实践中常：离线预训练 → 有限在线微调（offline-to-online），或结合模仿学习（见 `il`）。数据质量与覆盖度决定上限（见 `data-quality`）。

## 代码：TD3+BC 的 BC 正则概念

```python
import torch
# 概念：actor 损失 = -Q值 + λ·行为克隆项（约束靠近数据动作）
def td3_bc_actor_loss(actor, q_net, s, a_data, lam=2.5):
    a_pred = actor(s)
    q = q_net(s, a_pred).mean()
    bc = ((a_pred - a_data) ** 2).mean()          # 偏离数据动作受罚
    return -(q - lam * bc)
```

## 面试追问链

- **Q：离线 RL 和在线 RL 的区别？** → 离线只用固定数据集、不探索；在线可交互纠错。
- **Q：离线 RL 的核心难题？** → 分布偏移导致 OOD 动作 Q 值被高估（外推误差），策略崩坏。
- **Q：CQL 怎么解决？** → 正则压低 OOD 动作 Q 值、抬高数据动作 Q，学保守 Q。
- **Q：BCQ/TD3+BC 的思想？** → 约束策略输出接近数据集动作，不偏离分布。
- **Q：IQL 为什么隐式？** → 用期望回归避免显式查询 OOD 动作，不触发外推误差。
- **Q：Decision Transformer 的思路？** → 把 RL 转成条件序列生成，用 return-to-go  conditioning 预测动作，无需 Q 值。
- **Q：离线 RL 数据质量重要吗？** → 极其重要，数据覆盖与质量决定性能上限（见 `data-quality`）。
- **Q：offline-to-online 是什么？** → 离线预训练策略，再用少量在线交互安全微调，兼顾两者。

## 推荐学习资源

- [Offline RL 综述](https://arxiv.org/abs/2006.04779)
- [CQL 论文](https://arxiv.org/abs/2006.04779)
- [Decision Transformer 论文](https://arxiv.org/abs/2106.01345)

## 关联技能点

→ `dqn`/`sac`（在线 RL 对比）、`il`（模仿学习）、`rl-robot`（机器人应用）、`data-quality`（数据质量）、`rl-mdp`（基础）、`domain-rand`（对比）
