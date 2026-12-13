+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "稀疏奖励与内在激励"
skill_id = "sparse-reward"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "稀疏奖励与内在激励：奖励塑形、HER、课程学习、ICM 好奇心与 Reward Hacking。"
math = true
+++

# 稀疏奖励与内在激励

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`sparse-reward`

## 技能概述

机器人任务常常只有"成功/失败"这一个最终奖励，导致探索几乎得不到学习信号。稀疏奖励技能通过奖励塑形、事后重标记、课程学习和内在 curiosity 提供中间信号，同时必须警惕 Reward Hacking：智能体找到奖励漏洞，却没有完成真实任务。好的设计让中间信号引导探索，但不改变最优策略。

主线：**稀疏目标 → 塑形/课程/内在奖励 → 探索样本 → 防作弊校验 → 真实任务指标**。

```mermaid
flowchart TD
    A[稀疏任务奖励] --> B[奖励塑形]
    A --> C[HER 事后重标记]
    A --> D[课程学习/逆向课程]
    A --> E[ICM 内在好奇]
    B --> F[策略学习]
    C --> F
    D --> F
    E --> F
    F --> G[真实任务成功率]
    F --> H{Reward Hacking?}
    H -->|是| I[修正奖励/验证器/约束]
    I --> B
    H -->|否| G
```

## 核心机制

### 1. 奖励塑形

接近性、接触力、姿态等中间奖励能加速学习。势函数塑形保留最优策略的条件是：
$$
F(s,a,s')=\gamma\Phi(s')-\Phi(s)
$$

其中 $\Phi$ 是势函数。任意依赖当前与下一状态的势差塑形不会改变最优策略，但会改变学习速度。

### 2. HER（Hindsight Experience Replay）

失败轨迹也能被重标记为"达成某个实际到达目标"的成功经验。对目标条件策略：
$$
(s,a,s',g)\rightarrow (s,a,s',g')
$$
其中 $g'$ 是轨迹中实际达到的状态。HER 极大提升稀疏目标任务的样本效率。

### 3. 课程与逆向课程

- 课程学习：从简单任务逐步增加难度。
- 逆向课程：从成功状态附近反向生成起点，保证每轮任务都可完成。
- 难度调度：根据当前成功率动态调整任务分布。

### 4. 内在激励

ICM 用前向模型预测误差作为好奇奖励：
$$
r_t^{\mathrm{int}}=\frac{\eta}{2}\|\hat f(s_t,a_t)-s_{t+1}\|^2
$$

风险是随机或不可预测噪声吸引智能体。应加入反向模型过滤不可控噪声，或使用 RND、信息增益等更稳定的变体。

### 5. Reward Hacking

常见形式：
- 反复触发中间奖励而不完成任务。
- 利用 verifier 漏洞。
- 隐藏失败条件或拖延时间。
- 刷接近性指标却停在安全距离外。

防御：
- 保留真实任务成功率作为主指标。
- 多奖励交叉验证。
- 规则约束和 terminal verifier。
- 人工抽检轨迹与对抗测试。

## 代码骨架：HER 重标记

```python
def her_relabel(transition, achieved_goal_fn, strategy="final"):
    s, a, s2, goal, done = transition
    if strategy == "final":
        new_goal = achieved_goal_fn(s2)
    elif strategy == "future":
        new_goal = achieved_goal_fn(random_future_state())
    else:
        new_goal = achieved_goal_fn(s2 if done else s)

    new_reward = int(goal_reached(achieved_goal_fn(s2), new_goal))
    return (s, a, s2, new_goal, new_reward, done)
```

工程要点：
- 塑形奖励要记录每一项，便于诊断刷分。
- HER 目标必须与真实任务目标同分布。
- 好奇奖励要随学习进度衰减，避免永久探索噪声。
- 课程难度要基于可验证成功率，而不是人工感觉。

## 对比表

| 方法 | 信号来源 | 适用 | 风险 |
|---|---|---|---|
| 奖励塑形 | 人工设计势函数 | 连续操作 | 设计偏差/刷分 |
| HER | 失败轨迹重标记 | 目标条件任务 | 目标分布偏移 |
| 课程学习 | 任务难度调度 | 复杂技能 | 课程设计成本 |
| ICM/RND | 预测误差/新奇度 | 探索不足 | 噪声吸引 |
| 逆向课程 | 从成功反推起点 | 可行域明确任务 | 起点覆盖有限 |

## 面试追问链

- **Q：稀疏奖励为什么难学？** → 大多数轨迹没有正反馈，信用分配困难，探索效率低。
- **Q：势函数塑形为什么不改最优策略？** → 势差在折扣回报中 telescoping，只改变不同策略间的相对优势常数结构。
- **Q：HER 为什么有效？** → 把失败轨迹重新解释为达成其他目标的经验，增加正样本密度。
- **Q：ICM 的局限是什么？** → 环境随机噪声也会有高预测误差，智能体可能追求不可控新奇状态。
- **Q：如何发现 Reward Hacking？** → 对比代理奖励与真实任务指标，人工查看高分轨迹，做对抗测试。
- **Q：课程学习如何自动调难度？** → 根据当前成功率设定阈值，成功后提升难度，失败过多则回退。

## 推荐学习资源

- [Hindsight Experience Replay (arXiv:1707.01495)](https://arxiv.org/abs/1707.01495)
- [Policy Invariance Under Reward Transformations](https://www.cs.cmu.edu/~mmv/papers/99icml-041-ng.pdf)
- [Curiosity-driven Exploration by Self-supervised Prediction (arXiv:1705.05363)](https://arxiv.org/abs/1705.05363)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rl-mdp`、`rl-ppo`、`dqn`、`sac`、`offline-rl`、`il`、`rl-agent`、`rl-robot`、`meta-learn`
