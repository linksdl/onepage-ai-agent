+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "连续控制强化学习"
skill_id = "sac"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "DDPG/TD3/SAC、最大熵框架、温度自动调节与大规模并行异策略强化学习。"
math = true
+++

# 连续控制强化学习

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`sac`

## 技能概述

连续动作空间无法直接对 Q 表取 argmax，常用 actor-critic 框架：critic 估计动作价值，actor 输出连续动作。DDPG 用确定性策略加探索噪声；TD3 用双 critic、延迟策略更新和目标策略平滑缓解 Q 值高估；SAC 引入最大熵目标，在最大化回报的同时保持策略随机性，具备更好的探索与鲁棒性。FastTD3 类工作强调大规模并行采样，提高异策略算法吞吐。

主线：**经验回放 → critic 拟合 → actor 改进 → 熵正则/高估修正 → 并行采样**。

```mermaid
flowchart TD
    A[环境交互样本 s a r s'] --> B[Replay Buffer]
    B --> C[Critic 更新: TD target]
    C --> D{算法变体}
    D -->|DDPG| E[确定性 actor + 探索噪声]
    D -->|TD3| F[双 critic + 延迟更新 + 平滑]
    D -->|SAC| G[随机 actor + 最大熵 + α 自动调节]
    E --> H[下一步动作]
    F --> H
    G --> H
    H --> A
```

## 核心机制

### 1. DDPG

DDPG 使用确定性策略 $\mu(s)$ 和 Q 网络：
$$
\nabla_\theta J\approx \mathbb{E}_s\big[\nabla_a Q(s,a)|_{a=\mu(s)}\nabla_\theta\mu(s)\big]
$$

问题：Q 值容易高估，对超参敏感，探索依赖人工噪声。

### 2. TD3

三个关键技巧：
- **Twin Critic**：取两个 Q 目标的最小值，抑制高估。
- **Delayed Policy Update**：actor 更新频率低于 critic。
- **Target Policy Smoothing**：目标动作加噪声，避免 Q 函数尖峰。

### 3. SAC 最大熵

SAC 优化：
$$
J(\pi)=\sum_t\mathbb{E}\big[r_t+\alpha\mathcal{H}(\pi(\cdot|s_t))\big]
$$

软 Q 目标：
$$
Q(s,a)=r+\gamma\mathbb{E}_{s'}\big[V(s')\big],\quad
V(s)=\mathbb{E}_{a\sim\pi}[Q(s,a)-\alpha\log\pi(a|s)]
$$

温度 $\alpha$ 可自动调节，使策略熵接近目标熵。熵项带来：
- 更强探索。
- 多模态动作偏好。
- 对扰动更鲁棒。

### 4. 大规模并行

FastTD3 类思路通过并行环境提高样本吞吐，并配合：
- 更大的 batch 与更稳定的 normalization。
- GPU 加速仿真和训练。
- 减少策略更新等待环境的时间。
- 并行采样下的 off-policy 数据多样性管理。

## 代码骨架：SAC 更新要点

```python
def sac_update(actor, q1, q2, replay, alpha):
    s, a, r, s2, done = replay.sample()

    with torch.no_grad():
        a2, logp2 = actor.sample(s2)
        target_q = r + (1 - done) * gamma * (
            torch.min(q1.target(s2, a2), q2.target(s2, a2)) - alpha * logp2
        )

    q_loss = mse(q1(s, a), target_q) + mse(q2(s, a), target_q)
    update(q1, q2, q_loss)

    a_new, logp = actor.sample(s)
    actor_loss = (alpha * logp - q1(s, a_new)).mean()
    update(actor, actor_loss)
    update_alpha(alpha, target_entropy, logp)
```

工程要点：
- 奖励尺度对 SAC 非常敏感，先 normalize 再调 $\alpha$。
- Replay buffer 要记录 done 与 truncated 的差别。
- 评估时使用确定性动作或低熵动作。
- 机器人实机部署必须加安全层，不能让探索噪声直连执行器。

## 对比表

| 算法 | 策略类型 | 探索方式 | 主要优势 | 主要风险 |
|---|---|---|---|---|
| DDPG | 确定性 | 外加噪声 | 简单直接 | 高估、脆弱 |
| TD3 | 确定性 | 噪声 + 双 critic | 抑制高估 | 探索仍有限 |
| SAC | 随机 | 最大熵 | 鲁棒、探索好 | 对奖励尺度敏感 |
| PPO | 随机 on-policy | 随机采样 | 稳定易并行 | 样本效率较低 |
| FastTD3 | 异策略并行 | 并行环境 | 吞吐高 | 工程复杂 |

## 面试追问链

- **Q：SAC 为什么要最大熵？** → 在获得奖励的同时保持策略随机性，提升探索和对模型扰动的鲁棒性。
- **Q：TD3 如何解决 Q 值高估？** → 用两个 critic 的较小值构造 target，并延迟 actor 更新。
- **Q：SAC 的 α 过大或过小会怎样？** → 过大策略过于随机，过小接近确定性，探索变差。
- **Q：DDPG 为什么对超参敏感？** → 确定性策略加函数逼近容易陷入次优，Q 高估会被 actor 放大。
- **Q：异策略算法为什么样本效率高？** → replay buffer 可重复利用旧样本，不需要每次更新都重新采样。
- **Q：连续控制上 PPO 和 SAC 怎么选？** → PPO 稳定且易并行，SAC 样本效率与鲁棒性更好；机器人仿真并行充足时两者都可做基线。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：Q 学习 / SAC（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 6「Q 学习 / SAC」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`从 Q-learning 到 Soft Actor-Critic`、`1. 价值函数与 Bellman 方程`、`1.1 为什么需要 $Q(s,a)$？`、`1.2 Bellman Expectation：把长期问题化为一步`、`1.3 Bellman Optimality：从评估变成改进`、`1.4 一个两动作例子`、`2. TD Learning 与 Q-learning`、`2.1 Monte Carlo 与 Temporal-Difference`、`2.2 SARSA 与 Q-learning：下一动作来自哪里？`、`2.3 N-step Returns：终点奖励怎样传回早期动作？`、`2.4 Q-learning 的收敛条件与限制`、`3. 从 Fitted Q-Iteration 到 DQN`、`3.1 缺失的桥梁：Fitted Q-Iteration`、`3.2 DQN：经验回放与目标网络`、`3.3 为什么会高估？Double DQN 与 SAC 的双 Q 有何不同？`、`3.4 Update-to-Data Ratio：数据效率不等于训练速度`、`3.5 理解 Deadly Triad`、`4. 从离散 Q-learning 到连续动作 Actor–Critic`、`4.1 连续控制为何不直接使用 $\max_a Q(s,a)$？`、`4.2 DDPG、TD3 到 SAC 的设计动机`、`5. Soft Actor-Critic：最大熵、三类损失与算法闭环`、`5.1 为什么不是只最大化奖励？`、`5.2 Soft Bellman：价值中究竟包含哪一步的熵？`、`5.3 从最优 Soft Policy 到 Actor Loss`

**讲义核心判断**：
- 先修知识。 条件期望、概率分布、梯度下降、神经网络反向传播；建议先阅读本课程 PPO/Actor–Critic 讲义中关于 Policy Gradient 与 Advantage 的部分。
- 参考范围。 本讲义为独立改写的原创教学表述，吸收  的价值学习组织方式与  的机器人应用视角；不是两门课的翻译或逐页整理。关键研究论文在文末列出。
- 这叫 Fitted Q-Iteration（FQI）：以 Bellman Backup 生成标签，用监督学习拟合价值函数，然后用新网络重新生成标签。它揭示了深度 Q-learning 的一个核心事实：Critic 的训练从形式上是回归，但标签不是固定真值，而是网络自身的 Bootstrap 估计。

完整推导、公式与案例见课程原文：[Q 学习 / SAC · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL (arXiv:1801.01290)](https://arxiv.org/abs/1801.01290)
- [TD3: Addressing Function Approximation Error in Actor-Critic Methods (arXiv:1802.09477)](https://arxiv.org/abs/1802.09477)
- [DDPG (arXiv:1509.02971)](https://arxiv.org/abs/1509.02971)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rl-pg`、`rl-mdp`、`dqn`、`a2c`、`rl-ppo`、`offline-rl`
