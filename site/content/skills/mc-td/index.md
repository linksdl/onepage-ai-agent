+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "蒙特卡洛与时序差分"
skill_id = "mc-td"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 16:07"
version = 2
description = "蒙特卡洛与时序差分：MC 预测/控制、TD(0)/TD(λ)、Sarsa vs Q-learning、Dyna-Q（模型规划与真实经验结合）、自举与采样、偏差-方差权衡与收敛性，含公式、对比表、代码与面试追问链。"
math = true
+++

# 蒙特卡洛与时序差分

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`mc-td`

## 技能概述

蒙特卡洛（MC）和时序差分（TD）是无模型强化学习估计价值函数的两大基石。MC 用完整回合的真实回报估计价值——"采样到底"，无偏但方差大；TD 用下一步的估计值自举更新——"边走边学"，有偏但方差小、可在线学习。理解二者的偏差-方差权衡，就理解了从 Sarsa/Q-learning 到 GAE 的整条脉络。

主线：**MC（完整回报）→ TD（一步自举）→ TD(λ)（多步折中）→ 控制（Sarsa/Q-learning）**。

```mermaid
flowchart TD
    A[经验采样] --> B[MC: 等回合结束<br/>G_t = Σγ^k r_{t+k}]
    A --> C[TD: 一步自举<br/>V(s_t)←V(s_t)+α[r+γV(s_{t+1})-V(s_t)]]
    B --> D[无偏 / 高方差 / 需完整回合]
    C --> E[有偏 / 低方差 / 在线学习]
    D & E --> F[TD λ: 多步回报折中<br/> eligibility traces]
    C --> G[控制: Sarsa 同策略 / Q-learning 异策略]
```

## 蒙特卡洛方法

用完整回合的回报 $G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}$ 估计 $V(s)$：
$$V(s_t)\leftarrow V(s_t)+\alpha\,[G_t - V(s_t)]$$

- 必须等回合结束才能更新（episodic 任务）。
- 无偏（用真实回报），但方差高（回报受后续随机性影响大）。
- 首次访问（first-visit）与每次访问（every-visit）两种更新方式。

## 时序差分（TD）

TD 用下一步的价值估计代替完整回报：
$$V(s_t)\leftarrow V(s_t)+\alpha\,[r_{t+1}+\gamma V(s_{t+1}) - V(s_t)]$$

其中 $r_{t+1}+\gamma V(s_{t+1})$ 是 **TD 目标**，与当前估计之差是 **TD 误差** $\delta_t$。TD 引入了"自举"（bootstrapping）——用估计更新估计，因此有偏，但方差低、可每一步在线更新、不依赖完整回合。

## 方法对比

| 方法 | 更新目标 | 偏差 | 方差 | 是否需完整回合 | 策略 |
|---|---|---|---|---|---|
| MC | 完整回报 $G_t$ | 无偏 | 高 | 是 | 同/异策略 |
| TD(0) | $r+\gamma V(s')$ | 有偏 | 低 | 否 | 同/异策略 |
| TD(λ) | λ-回报（多步加权） | 折中 | 折中 | 否 | 同/异策略 |
| Sarsa | $r+\gamma Q(s',a')$ | 有偏 | 低 | 否 | 同策略 |
| Q-learning | $r+\gamma\max_a Q(s',a)$ | 有偏 | 低 | 否 | 异策略 |

## Sarsa 与 Q-learning

- **Sarsa（同策略）**：更新用实际执行的下一动作 $a'$，学习的是"包含自身探索"的策略价值，更保守（会绕开危险区域）。
- **Q-learning（异策略）**：更新用 $\max_a Q(s',a)$，学习的是最优策略价值，与探索行为解耦，更激进。

## Dyna-Q：无模型学习与规划的桥（动手学强化学习第6章）

前面方法都是**从真实经验学习**（model-free）。**Dyna-Q** 在此基础上引入**学到的环境模型**：用真实交互更新 Q 的同时，把经历过的 $(s,a,r,s')$ 存入模型，再做若干步 **Q-planning**——从模型中随机采样过去的转移来额外更新 Q。

```
每步循环：
  ① 真实交互 s,a,r,s' → Q-learning 更新 Q(s,a)
  ② 模型更新：记录 (s,a) → (r,s')
  ③ 重复 n 次：随机取已访问过的 (s,a) → 用模型预测 (r,s') 再做一次 Q 更新
```

- **价值**：用模型"虚构"经验加速利用已有数据，样本效率显著高于纯 Q-learning——planning 步数 $n$ 越多收敛越快（但受模型准确性上限约束）；
- **前提与局限**：需离散、可枚举的表格型环境，模型误差会误导策略（模型不准时反而变差）；Dyna 系列是 model-based RL 的雏形，连到 `model-rl`、`mpc`。

## TD(λ) 与资格迹

λ-回报把 1 步到多步的回报按 $\lambda^k$ 加权，$G_t^\lambda=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}G_t^{(n)}$：
- $\lambda=0$ 退化为 TD(0)，$\lambda=1$ 等价于 MC。
- 资格迹（eligibility traces）实现在线的 TD(λ)，在偏差-方差间连续插值。

## 代码：TD(0) 与 Q-learning 更新

```python
# TD(0) 价值估计
def td0_update(V, s, r, s_next, alpha=0.1, gamma=0.99):
    td_error = r + gamma * V[s_next] - V[s]
    V[s] += alpha * td_error
    return td_error

# Q-learning 控制（异策略）
def q_learning_update(Q, s, a, r, s_next, alpha=0.1, gamma=0.99):
    target = r + gamma * max(Q[s_next])
    Q[s, a] += alpha * (target - Q[s, a])

# Sarsa 控制（同策略）
def sarsa_update(Q, s, a, r, s_next, a_next, alpha=0.1, gamma=0.99):
    target = r + gamma * Q[s_next, a_next]
    Q[s, a] += alpha * (target - Q[s, a])
```

## 面试追问链

- **Q：MC 和 TD 的核心区别？** → MC 用完整真实回报（无偏高方差、需完整回合）；TD 用下一步估计自举（有偏低方差、在线更新）。
- **Q：什么是自举（bootstrapping）？** → 用已有的价值估计去更新价值估计，而非依赖真实完整回报；带来偏差但提升效率。
- **Q：Sarsa 和 Q-learning 的区别？** → Sarsa 同策略、更新用实际下一动作，行为更保守；Q-learning 异策略、用下一状态最大 Q 值，学最优策略。
- **Q：Dyna-Q 为什么比 Q-learning 快？** → 它用学到的模型虚构额外经验做 Q-planning，同一份真实交互被反复利用，样本效率更高；但受模型准确性上限约束，模型错时反而误导。
- **Q：为什么 Q-learning 能学最优策略即使探索策略是随机的？** → 更新目标用 $\max Q$ 而非实际动作，与行为策略解耦（异策略），只要充分探索状态动作对即可收敛到最优。
- **Q：TD(λ) 的意义？** → 用 λ 在多步回报间插值，连接 TD(0) 与 MC，在偏差与方差间取得折中；资格迹让它在在线场景可用。
- **Q：TD 误差和 GAE 的关系？** → GAE 是 TD 误差的多步指数加权和（$\lambda$ 类似），本质是把 TD(λ) 思想用于优势估计，控制策略梯度的偏差-方差。

## 推荐学习资源

- [Sutton & Barto《Reinforcement Learning: An Introduction》第 5、6 章](https://incompleteideas.net/book/the-book-2nd.html)
- [David Silver RL 课程：Lecture 4 Model-Free Prediction](https://www.davidsilver.uk/teaching/)
- [TD(λ) 与资格迹讲解](https://www.youtube.com/watch?v=asrL5V6vK3s)

## 关联技能点

→ `rl-mdp`、`rl-pg`、`dqn`、`rl-ppo`、`ad-filter`

