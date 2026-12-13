+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PPO 与 TRPO"
skill_id = "rl-ppo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "PPO：重要性采样、裁剪目标、信任域直觉、KL 惩罚与多 epoch 离线复用。"
math = true
+++

# PPO 与 TRPO

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-ppo`

## 技能概述

PPO（Proximal Policy Optimization）解决策略梯度里"更新一步太大导致策略崩塌"的问题。TRPO 用 KL 约束严格限制新旧策略距离，但求解复杂；PPO 用裁剪目标或自适应 KL 惩罚近似信任域，保留稳定性的同时可以用普通 SGD/Adam 多次复用同一批轨迹。它既是机器人强化学习常用基线，也是 RLHF 后训练的默认优化器之一。

主线：**采样轨迹 → 计算优势 → 重要性比 → 裁剪/Penalty → 多 epoch 小批量更新**。

```mermaid
flowchart TD
    A[旧策略 π_old 采样轨迹] --> B[计算回报与优势 A_t]
    B --> C[新策略 π_θ 重算概率比 r_t]
    C --> D{PPO 变体}
    D -->|Clip| E[L^CLIP = min(rA, clip(r)A)]
    D -->|Penalty| F[L = rA - β KL]
    E --> G[多 epoch 小批量更新]
    F --> G
    G --> H[更新策略并刷新 π_old]
```

## 核心机制

### 1. 重要性采样

用旧策略采样、新策略优化时，需要概率比修正分布偏移：
$$
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t|s_t)}
$$

朴素策略梯度目标：
$$
L^{\mathrm{PG}}(\theta)=\mathbb{E}_t\big[r_t(\theta)\hat A_t\big]
$$

若 $r_t$ 偏离 1 太大，重要性权重方差爆炸，训练不稳定。

### 2. PPO-Clip

裁剪目标把概率比限制在 $[1-\epsilon,1+\epsilon]$：
$$
L^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\Big[\min\big(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\big)\Big]
$$

直觉：
- 当优势为正时，限制"把好动作概率继续推高"的收益，防止过更新。
- 当优势为负时，限制"把坏动作概率继续压低"的收益，避免策略剧烈偏移。
- min 操作形成悲观下界，过于激进的更新不会得到奖励。

### 3. PPO-Penalty

另一种方式是直接把 KL 放进目标：
$$
L(\theta)=\mathbb{E}_t[r_t\hat A_t]-\beta\,\mathrm{KL}(\pi_{\theta_{\mathrm{old}}}\Vert\pi_\theta)
$$

$\beta$ 自适应调整：KL 大于目标值就增大惩罚，小于目标值就减小。

### 4. 优势估计

常用 GAE：
$$
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
$$
其中 $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$。$\lambda$ 在偏差和方差之间折中。

## 代码骨架

```python
def ppo_clip_loss(logp, old_logp, adv, eps=0.2, vf_coef=0.5, ent_coef=0.01):
    ratio = torch.exp(logp - old_logp)
    surrogate1 = ratio * adv
    surrogate2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv
    policy_loss = -torch.min(surrogate1, surrogate2).mean()
    value_loss = vf_coef * ((values - returns) ** 2).mean()
    entropy_bonus = ent_coef * entropy.mean()
    return policy_loss + value_loss - entropy_bonus
```

训练要点：
- 采样用旧策略，更新时固定 `old_logp`。
- 同一批 rollout 通常做多个 epoch，但要监控 KL 与 clip fraction。
- observation/value normalization 对稳定性影响很大。
- 奖励缩放、guardrails 与早停同样关键。

## 对比表

| 算法 | 约束方式 | 实现难度 | 采样效率 | 典型问题 |
|---|---|---:|---:|---|
| Vanilla PG | 无约束 | 低 | 低 | 更新大时崩溃 |
| TRPO | 硬 KL 约束 | 高 | 中 | 需二阶优化/共轭梯度 |
| PPO-Clip | 概率比裁剪 | 中 | 中 | 对 clip 范围敏感 |
| PPO-Penalty | 自适应 KL 惩罚 | 中 | 中 | β 调整策略影响大 |
| SAC | 熵正则 + off-policy | 中 | 高 | 连续动作更适合 |

## 面试追问链

- **Q：PPO 为什么要裁剪？** → 限制策略更新幅度，降低重要性权重方差，避免一次更新把策略推到采样分布之外。
- **Q：clip 是硬约束吗？** → 不是。它只是目标函数上的悲观截断，不直接保证 KL 小于某值。
- **Q：PPO 为什么能多 epoch 复用数据？** → 裁剪和 KL 控制降低了分布偏移风险，但复用过多仍会过拟合。
- **Q：GAE 的 γ 和 λ 各管什么？** → γ 是 MDP 折扣；λ 控制优势估计中多步回报的偏差-方差折中。
- **Q：PPO 在 LLM RLHF 里为什么常用？** → 它稳定、易实现、支持小批量更新，并能兼容奖励模型与 KL 到参考模型的约束。
- **Q：clip fraction 很高说明什么？** → 新旧策略差异大或学习率过高，需要降低学习率、减少 epoch 或增大 clip 范围谨慎调整。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：PPO / 行动者–评论家（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 5「PPO / 行动者–评论家」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`PPO 完整推导与设计动机`、`第一部分　从预期回报到策略梯度`、`1. 定义强化学习优化问题`、`2. 利用 Log-Derivative Trick 推导 Policy Gradient`、`3. 因果性与 Reward-to-Go`、`第二部分　Baseline、Value 与 Advantage`、`4. 为什么可以减去 Baseline？`、`5. 为什么使用 Value Function 作为 Baseline？`、`第三部分　性能差分、Surrogate Objective 与重要性采样`、`6. 旧数据为什么不能无限重复使用？`、`7. Performance Difference Lemma 的逐步证明`、`8. 将真实性能改进近似为 Surrogate Objective`、`9. Importance Sampling 推导 Probability Ratio`、`第四部分　TRPO：用 Trust Region 控制更新`、`10. 直接最大化 CPI 为什么危险？`、`11. KL Divergence 与 TRPO 约束`、`12. TRPO 局部二阶近似与 Natural Gradient`、`第五部分　PPO-Clip 的核心推导`、`13. 从 KL Penalty 到 Clipped Surrogate`、`14. 正 Advantage：好动作不能无限被奖励`、`15. 负 Advantage：坏动作也不能无限被压低`、`16. 为什么一定要有 min，而不是只用 clip？`、`17. 从梯度看 PPO 在何处停止更新`、`18. PPO 不能保证 Ratio 或 KL 被硬性约束`

**讲义核心判断**：
- 阅读目标：逐步理解 PPO 为什么这样设计，而不仅仅是记住其损失函数。本文覆盖完整数学推导、各步骤的设计动机、数值示例、实现要点，以及在机器人连续控制与残差策略学习中的用法。
- 提高好动作的概率、降低坏动作的概率，同时避免一次策略更新过大，使得根据旧策略数据建立的局部性能模型仍然可信。
- 记号约定：主要考虑折扣无限时域 MDP，$\gamma\in[0,1)$；$J(\theta)$ 表示从初始状态分布出发的折扣回报。涉及实际 PPO 的时间步平均时，会明确说明与严格折扣占用分布之间的区别。$\hat A_t$ 是利用旧策略 Rollout 计算、在本轮策略更新中固定的 Advantage 估计。
- 只有当 $\pi_\theta$ 不远离 $\pi_{\mathrm{old}}$ 时，这种状态分布替换才比较可信。这为后面的 Trust Region 和 Clipping 提供了动机。
- “计算 GAE 的旧 Value”与“当前要训练的 $V_\phi$”是两个时间快照；PPO 一轮优化中，$\hat A_t$、$\hat R_t^\lambda$ 和旧动作 Log Probability 均固定，即使 Critic 参数已更新也不在同一轮内偷偷重算它们。
- 研究层面的核心结论：PPO 并不是一个新的环境梯度计算方法。它使用 Policy Gradient 确定局部性能改进方向，用 Importance Sampling 在旧数据上构造代理目标，用 Clipping 抑制过度优化，并用 GAE 改善 Advantage 估计。GAE 主要解决梯度估计质量的问题；Clipping 主要解决策略更新稳定性的问题。二者功能不同、相互补充。

完整推导、公式与案例见课程原文：[PPO / 行动者–评论家 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Proximal Policy Optimization Algorithms (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347)
- [Trust Region Policy Optimization (arXiv:1502.05477)](https://arxiv.org/abs/1502.05477)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation (arXiv:1506.02438)](https://arxiv.org/abs/1506.02438)
- [Stable-Baselines3 PPO 文档](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)

## 关联技能点

→ `rl-pg`、`rl-mdp`、`a2c`、`rl-lib`、`rl-agent`、`dpo`
