+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多智能体强化学习"
skill_id = "marl"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "多智能体强化学习 MARL：CTDE 范式、QMIX/VDN 值分解、MAPPO 与独立学习、信用分配与非平稳性，含公式、对比表与面试追问链。"
math = true
+++

# 多智能体强化学习

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`marl`

## 技能概述

多智能体强化学习（MARL）研究多个 agent 在同一环境中交互学习（机器人集群、游戏 AI、交通调度）。核心难点：**环境非平稳**（其他 agent 也在变，单个 agent 看到的"环境"一直在动）、**信用分配**（团队奖励怎么分给每个 agent）、**可扩展**（联合状态/动作空间指数爆炸）。主流范式是 **CTDE**（集中训练、分散执行）。

主线：**问题特殊性 → CTDE → 值分解（VDN/QMIX）→ MAPPO → 信用分配与非平稳**。

```mermaid
flowchart TD
    A[多智能体环境] --> B{范式}
    B --> C[独立学习<br/>每个agent独立RL<br/>简单但非平稳]
    B --> D[CTDE<br/>集中训练分散执行]
    D --> D1[值分解 VDN/QMIX<br/>团队Q=个体Q组合]
    D --> D2[MAPPO<br/>集中critic 分散actor]
    C & D --> E[挑战]
    E --> E1[信用分配]
    E --> E2[非平稳性]
    E --> E3[可扩展性]
    D1 & D2 --> F[协作策略]
```

## 问题特殊性

- **非平稳性**：从单个 agent 视角，其他 agent 的策略在变 → 环境转移/奖励不稳定，破坏单 agent RL 的收敛假设；
- **信用分配**：团队获得一个全局奖励，难以判断每个 agent 贡献多少；
- **联合空间爆炸**：$n$ 个 agent 每个 $|A|$ 动作，联合动作 $|A|^n$；
- 还有**观测局部性**（每个 agent 只看局部）、**通信**问题。

## CTDE 范式

**Centralized Training with Decentralized Execution**：训练时能访问全局信息（所有 agent 的观测/状态），执行时每个 agent 只用自己的局部观测决策。这样既缓解非平稳/信用分配（训练时用全局），又能实际部署（执行时分散）。主流算法都基于 CTDE。

## 值分解：VDN / QMIX

合作任务中，把团队联合 $Q_{tot}$ 分解成各 agent 个体 $Q_i$：
- **VDN**：$Q_{tot}=\sum_i Q_i$，简单相加，表达能力有限；
- **QMIX**：$Q_{tot}=f(Q_1,\dots,Q_n;\mathbf{s})$，用混合网络（monotonic：权重非负）组合，保证 $\arg\max$ 一致性（个体贪心 = 联合贪心），表达力更强：
$$\frac{\partial Q_{tot}}{\partial Q_i}\ge 0$$

这样每个 agent 只需贪心选自己的动作，分散执行即可达到近似联合最优。

## MAPPO

**Multi-Agent PPO**：CTDE 版的 PPO——每个 agent 有分散的 actor（用局部观测），共用一个**集中式 critic**（用全局状态评估优势）。训练时用集中 critic 降低方差/信用分配，执行时只用 actor。是 cooperative MARL 的强基线（见 `rl-ppo`/`a2c`）。

| 算法 | 范式 | 关键 |
| --- | --- | --- |
| 独立 Q-learning | 独立学习 | 简单、非平稳严重 |
| VDN | CTDE | Q 相加 |
| QMIX | CTDE | 单调混合网络 |
| MAPPO | CTDE | 集中 critic + PPO |

## 信用分配与非平稳

**信用分配**：值分解（QMIX）、**反事实基线**（COMA：某 agent 采取默认动作会怎样，差值即其贡献）、注意力归因。

**非平稳**：策略参数共享、对手建模、经验回放里标记时代（用 old policy 数据加权/丢弃）、 Population Based Training。通信学习（CommNet）让 agent 交换信息减少不确定性。

## 代码：QMIX 单调混合概念

```python
import torch, torch.nn as nn
# 概念示意：个体 Q → 混合网络 → 团队 Q_tot（权重非负保证单调）
def qmix(q_i, state, hyper_net):
    # q_i: [B, n_agents], state: [B, s]
    w, b = hyper_net(state)                 # 超网络生成混合权重
    w = torch.abs(w)                         # 单调约束：权重非负
    return (q_i.unsqueeze(-1) * w).sum(dim=1) + b
```

## 面试追问链

- **Q：MARL 比单 agent RL 难在哪？** → 非平稳（其他 agent 在学）、信用分配、联合空间爆炸、局部观测。
- **Q：CTDE 是什么？为什么主流？** → 集中训练分散执行；训练用全局信息缓解非平稳/信用分配，执行只需局部观测可部署。
- **Q：QMIX 的单调性为什么重要？** → 保证个体贪心动作等价于联合贪心（$\arg\max$ 一致），才能分散执行。
- **Q：VDN 和 QMIX 区别？** → VDN 简单求和，QMIX 用单调网络表达更复杂的协作关系。
- **Q：MAPPO 为什么强？** → 集中 critic 降方差 + PPO 稳定更新 + 分散 actor 可执行。
- **Q：什么是信用分配？** → 把团队奖励归因到各 agent 贡献，方法值分解/反事实基线/注意力。
- **Q：怎么缓解非平稳？** → 参数共享、对手建模、回放中标记策略世代、集中训练。
- **Q：MARL 应用？** → 机器人集群、交通信号、游戏 AI（StarCraft）、分布式资源调度。

## 推荐学习资源

- [QMIX 论文](https://arxiv.org/abs/1803.11485)
- [MAPPO 论文](https://arxiv.org/abs/2103.01955)
- [MARL 综述](https://arxiv.org/abs/1706.02275)

## 关联技能点

→ `rl-ppo`（PPO 基础）、`a2c`（Actor-Critic）、`rl-mdp`（MDP）、`rl-lib`（框架）、`multi-agent`（LLM 多 Agent 对比）
