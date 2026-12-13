+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "值函数强化学习"
skill_id = "dqn"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "值函数强化学习：DQN、Double DQN、Dueling、优先经验回放、Rainbow 与目标网络，含公式、对比表、代码与面试追问链。"
math = true
+++

# 值函数强化学习

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`dqn`

## 技能概述

DQN 用神经网络近似 Q 值函数，把 Q-learning 扩展到高维状态（如图像），是深度强化学习的开创性工作。它的两大稳定化技巧——**经验回放**（打破样本相关、复用数据）和**目标网络**（稳定 TD 目标）——成为后续算法标配。Double/Dueling/PER/Rainbow 等改进逐步解决 Q 值过估计、样本效率等问题。

主线：**Q-learning → DQN + 经验回放 + 目标网络 → Double/Dueling → Rainbow 集成改进**。

```mermaid
flowchart TD
    A[Q-learning] --> B[DQN<br/>神经网络近似Q]
    B --> C[经验回放 Replay Buffer<br/>随机采样去相关]
    B --> D[目标网络 Target Net<br/>稳定TD目标]
    C & D --> E[TD损失<br/>L= r+γmaxQ' - Q ²]
    E --> F[改进]
    F --> F1[Double DQN<br/>解耦动作选择与评估]
    F --> F2[Dueling<br/>V+A 分离]
    F --> F3[PER优先回放]
    F --> F4[多步回报/NoisyNet/C51]
    F1 & F2 & F3 & F4 --> G[Rainbow 集成]
```

## DQN 核心

Q-learning 更新：$Q(s,a)\gets Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]$。DQN 用网络 $Q_\theta$ 近似，损失：
$$L(\theta)=\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\big[\big(r+\gamma\max_{a'}Q_{\theta^-}(s',a')-Q_\theta(s,a)\big)^2\big]$$
$\theta^-$ 是**目标网络**参数（定期从 $\theta$ 同步），$\mathcal{D}$ 是**经验回放缓冲**（存历史转移，随机采样训练）。

- **经验回放**：随机采样打破时间相关、提高样本复用、平滑分布；
- **目标网络**：让 TD 目标短期固定，避免自举目标随参数频繁变化导致震荡发散。

## 改进

- **Double DQN**：Q-learning 的 $\max$ 同时用于选动作和评估，导致**过估计**。Double DQN 用在线网络选动作、目标网络评估：$r+\gamma Q_{\theta^-}(s',\arg\max_{a'}Q_\theta(s',a'))$；
- **Dueling DQN**：把 Q 拆成状态价值 $V(s)$ 与动作优势 $A(s,a)$：$Q=V+A$（用减去均值保证可辨识），适合"状态好坏与具体动作无关"的场景；
- **PER（优先经验回放）**：按 TD 误差优先采样难样本，重要度权重纠正偏差；
- **多步回报**：用 n 步奖励平衡偏差方差；
- **NoisyNet**：参数加噪声做探索，替代 $\epsilon$-greedy；
- **C51/分布式 RL**：学回报分布而非期望。

**Rainbow** 把这些改进集成，是 DQN 系的强基线。

| 变体 | 解决问题 |
| --- | --- |
| Double DQN | Q 值过估计 |
| Dueling | V/A 分离 |
| PER | 样本效率 |
| Rainbow | 综合集成 |

## 代码：DQN 核心

```python
import torch, torch.nn.functional as F

def dqn_loss(q_net, target_net, batch, gamma=0.99):
    s, a, r, s_, done = batch
    q = q_net(s).gather(1, a)                        # 当前Q [B,1]
    with torch.no_grad():
        q_next = target_net(s_).max(1, keepdim=True)[0]
    y = r + gamma * q_next * (~done)
    return F.mse_loss(q, y)

# 训练循环要点：
# 1. env.step → 存 (s,a,r,s',done) 到 replay buffer
# 2. 随机采样 batch → dqn_loss → 反传更新 q_net
# 3. 每 C 步：target_net.load_state_dict(q_net.state_dict())
# 4. 探索用 ε-greedy（ε 逐渐衰减）
```

## 面试追问链

- **Q：DQN 为什么需要经验回放？** → 打破连续样本的时间相关、复用稀有经验、稳定训练分布。
- **Q：目标网络的作用？** → 固定 TD 目标短期不变，避免自举目标与在线网络同步变化导致发散。
- **Q：Double DQN 解决什么？** → max 操作导致 Q 值系统性过估计，解耦选择与评估纠正偏差。
- **Q：为什么 Q 会被高估？** → max 对噪声取最大，期望偏向高估（winner's curse）。
- **Q：Dueling 架构为什么有用？** → 有些状态价值与动作无关，分离 V/A 学得更高效。
- **Q：on-policy vs off-policy？** → DQN 是 off-policy（回放缓冲里旧策略数据可复用），PPO 是 on-policy（见 `rl-ppo`）。
- **Q：Rainbow 集成了什么？** → Double/Dueling/PER/多步/NoisyNet/分布式等改进。
- **Q：DQN 适合什么动作空间？** → 离散动作；连续动作用 DDPG/SAC/TD3（见 `sac`）。

## 推荐学习资源

- [DQN 论文](https://arxiv.org/abs/1312.5602)
- [Rainbow 论文](https://arxiv.org/abs/1710.02298)
- [Double DQN 论文](https://arxiv.org/abs/1509.06461)

## 关联技能点

→ `rl-mdp`（MDP 基础）、`a2c`（策略梯度对比）、`sac`（连续动作）、`rl-lib`（框架）、`dqn`→`q-learning`（表格方法）
