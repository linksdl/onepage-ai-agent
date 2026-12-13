+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MDP 与值函数"
skill_id = "rl-mdp"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 16:07"
version = 2
description = "多臂老虎机（ε-greedy/UCB/汤普森采样/累积懊悔）、马尔可夫决策过程、Bellman 方程、值函数与动作值函数、策略迭代与值迭代。以动手学强化学习多臂老虎机与 MDP 章节为主体。"
math = true
+++

# MDP 与值函数

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-mdp`

## 技能概述

马尔可夫决策过程（MDP）是强化学习最核心的数学抽象：智能体在状态 $s$ 中选择动作 $a$，环境按转移概率 $P(s'|s,a)$ 给出下一状态和奖励 $r$。目标不是拟合单步标签，而是最大化长期折扣回报。值函数把"未来期望回报"压缩成一个可递归求解的量，Bellman 方程则是所有 value-based 方法的地基。

主线：**MDP 建模 → 回报与折扣 → Bellman 期望方程 → Bellman 最优方程 → 值/策略迭代**。

```mermaid
flowchart TD
    A[状态 s] --> B[策略 π 选择动作 a]
    B --> C[环境转移 P s'|s,a]
    C --> D[奖励 r 与下一状态 s']
    D --> E[值函数 V(s) / Q(s,a)]
    E --> F[Bellman 递归]
    F --> G[值迭代 / 策略迭代]
    G --> H[最优策略 π*]
    H --> B
```

## 前置：多臂老虎机（动手学强化学习第2章）

多臂老虎机（Multi-Armed Bandit）是**没有状态转移**的简化 RL——K 根拉杆各有未知中奖概率，每步选一根得奖励，目标是最大化累计奖励（等价于最小化**累积懊悔** $\mathrm{Regret}_T=\sum_{t=1}^T(r^*-r_t)$，$r^*$ 为最优拉杆期望奖励）。它把**探索-利用权衡**剥离到最纯粹的形式：

| 策略 | 机制 | 特点 |
|---|---|---|
| **ε-greedy** | 以 ε 概率随机探索、否则选当前估值最大的拉杆 | 简单；固定 ε 懊悔线性增长 |
| **衰减 ε-greedy** | ε 随时间衰减（如 $\epsilon_t=1/t$） | 早期多探索、后期多利用 |
| **UCB（置信上界）** | 选 $\hat r_k+c\sqrt{\frac{\ln t}{2N_k}}$ 最大的拉杆，优先尝试次数少的 | 乐观面对不确定性，懊悔对数级；凭经验自信地探索 |
| **汤普森采样** | 每根拉杆维护 Beta 后验 $Beta(\alpha_k,\beta_k)$，采样后取最大者 | 贝叶斯式随机探索，实测常优于 UCB |

增量更新估值：$\hat r_k\leftarrow\hat r_k+\frac{1}{N_k}(r-\hat r_k)$。Bandit 与 MDP 的区别：**无状态、无转移、单步奖励**——是 MDP 在 $\mathcal{S}$ 退化为一个状态时的特例。

## 核心概念

### 1. MDP 五元组

$$
\mathcal{M}=(\mathcal{S},\mathcal{A},P,R,\gamma)
$$

- $\mathcal{S}$：状态集合，可离散也可连续。
- $\mathcal{A}$：动作集合。
- $P(s'|s,a)$：状态转移概率。
- $R(s,a,s')$：奖励函数。
- $\gamma\in[0,1]$：折扣因子，决定未来奖励权重。

折扣回报：
$$
G_t=\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}
$$

### 2. 值函数与 Bellman 方程

状态值函数：
$$
V^\pi(s)=\mathbb{E}_\pi\left[\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}\mid S_t=s\right]
$$

动作值函数：
$$
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]
$$

Bellman 期望方程：
$$
V^\pi(s)=\sum_a\pi(a|s)\sum_{s',r}P(s',r|s,a)\big[r+\gamma V^\pi(s')\big]
$$

Bellman 最优方程：
$$
V^*(s)=\max_a\sum_{s',r}P(s',r|s,a)\big[r+\gamma V^*(s')\big]
$$
$$
Q^*(s,a)=\sum_{s',r}P(s',r|s,a)\big[r+\gamma\max_{a'}Q^*(s',a')\big]
$$

### 3. 值迭代与策略迭代

- **策略迭代**：反复做策略评估与策略改进，通常迭代次数少但每轮计算重。
- **值迭代**：直接对 $V$ 做贝尔曼最优备份， simplicity 更高，但每轮隐含一次策略改进。
- **广义策略迭代（GPI）**：评估与改进不必完全收敛，实践中常交替进行。

## 代码骨架：网格世界值迭代

```python
def value_iteration(P, R, gamma=0.9, tol=1e-6):
    # P[s][a] = list of (prob, s_next, reward, done)
    V = {s: 0.0 for s in P}

    while True:
        delta = 0.0
        for s in P:
            best = -float("inf")
            for a in P[s]:
                q = sum(p * (r + gamma * (0.0 if done else V[s2]))
                        for p, s2, r, done in P[s][a])
                best = max(best, q)
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < tol:
            break

    pi = {s: max(P[s], key=lambda a: expected_q(P[s][a], V, gamma))
          for s in P}
    return V, pi
```

注意：
- Terminal state 的值通常固定为 0。
- 折扣因子过小会短视，过大则方差高、收敛慢。
- 连续状态/动作时无法精确枚举，需要函数逼近与采样方法。

## 对比表

| 概念 | 回答的问题 | 典型算法 |
|---|---|---|
| MDP | 环境如何建模 | 动态规划、model-based RL |
| POMDP | 状态不可完全观测怎么办 | 信念状态、滤波、记忆策略 |
| Bandit | 没有状态转移时如何选动作 | ε-greedy、UCB、Thompson Sampling |
| semi-MDP | 动作持续时间不固定 | 分层强化学习、option framework |
| Value-based | 学 Q/V 再取 argmax | Q-learning、DQN |
| Policy-based | 直接优化策略参数 | REINFORCE、PPO |

## 面试追问链

- **Q：马尔可夫性质是什么？** → 未来只依赖当前状态，与更早历史无关；若观测不完整，需要用 POMDP 或记忆机制补足。
- **Q：为什么需要折扣因子？** → 保证无限时域回报收敛，也表达"近期奖励更确定/更重要"的偏好。
- **Q：Bellman 方程为什么成立？** → 长期回报可拆成当前奖励加上下一状态的最优后续回报，这是动态规划的核心。
- **Q：值迭代和策略迭代差别？** → 值迭代直接逼近最优值；策略迭代在评估与改进之间交替，通常收敛更快但单步更贵。
- **Q：Q 和 V 的区别？** → V 评价状态，Q 评价状态-动作对；有模型时 Q 用于选动作，无模型时 Q-learning 直接学 Q。
- **Q：连续动作空间为什么不能直接 argmax Q？** → 动作无限多，需用策略梯度、确定性策略梯度或采样优化。
- **Q：ε-greedy 的累积懊悔为什么线性增长？** → 固定 ε 每步都以恒定概率选次优拉杆，错误次数随步数线性累积；衰减 ε（如 1/t）或 UCB 能把懊悔压到对数级。
- **Q：UCB 和汤普森采样的探索方式有何本质不同？** → UCB 是确定性的"乐观估计"——给尝试少的拉杆加置信上界后取最大；汤普森采样是贝叶斯随机化——从各拉杆的后验分布采样后取最大，用随机性实现探索。

## 推荐学习资源

- [Sutton & Barto: Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- [OpenAI Spinning Up: Part 1 Key Concepts](https://spinningup.openai.com/en/latest/)
- [David Silver RL Course: Markov Decision Processes](https://www.davidsilver.uk/teaching/)
- [Gymnasium 官方文档](https://gymnasium.farama.org/)

## 关联技能点

→ `rl-pg`、`dqn`、`a2c`、`rl-ppo`、`offline-rl`、`sparse-reward`

