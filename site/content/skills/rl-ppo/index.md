+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PPO 与 TRPO"
skill_id = "rl-ppo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [Proximal Policy Optimization Algorithms (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347)
- [Trust Region Policy Optimization (arXiv:1502.05477)](https://arxiv.org/abs/1502.05477)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation (arXiv:1506.02438)](https://arxiv.org/abs/1506.02438)
- [Stable-Baselines3 PPO 文档](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)

## 关联技能点

→ `rl-pg`、`rl-mdp`、`a2c`、`rl-lib`、`rl-agent`、`dpo`

