+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RLHF 机器人策略对齐"
skill_id = "rlhf-robot"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "机器人策略偏好对齐：成对轨迹反馈、奖励模型、PPO/GRPO 更新与安全约束。"
math = true
+++

# RLHF 机器人策略对齐

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`rlhf-robot`

## 技能概述

机器人很难手写完整奖励函数：什么叫"抓得稳"、什么叫"动作自然"、什么叫"人类舒服"，往往只能由示教者比较两条轨迹后判断。RLHF 机器人策略对齐把这种成对偏好转成奖励模型，再用强化学习优化策略。它比单纯模仿学习更接近人类意图，但也引入偏好噪声、奖励误泛化和安全风险。

主线：**收集轨迹对 → 人类偏好标注 → 训练奖励模型 → 策略优化 → 在线反馈闭环**。

```mermaid
flowchart TD
    A[当前策略采样轨迹 τ1 τ2] --> B[人类/自动评估给出偏好]
    B --> C[偏好数据集 D = x, τ+, τ-]
    C --> D[训练奖励模型 r_φ]
    D --> E[PPO/GRPO 优化策略 π]
    E --> F[新策略采样]
    F --> B
    E --> G[安全约束与人工接管]
    G --> A
```

## 核心机制

### 1. 偏好到奖励

给定同一任务的两条轨迹 $\tau^+$ 和 $\tau^-$，Bradley-Terry 模型假设：
$$
P(\tau^+\succ\tau^- \mid x)=\sigma\big(r_\phi(x,\tau^+)-r_\phi(x,\tau^-)\big)
$$

训练目标是最小化负对数似然：
$$
\mathcal{L}_\phi=-\mathbb{E}_{(x,\tau^+,\tau^-)}\log\sigma(r_\phi(x,\tau^+)-r_\phi(x,\tau^-))
$$

奖励模型可以是：
- 轨迹级 MLP：手工特征 + 总结向量。
- Transformer 奖励模型：直接看状态-动作序列。
- 多模态奖励模型：结合图像、力觉和语言反馈。

### 2. 策略优化

有了 $r_\phi$ 后，用 PPO/GRPO 等算法优化期望奖励：
$$
\max_\theta \mathbb{E}_{\tau\sim\pi_\theta}[r_\phi(\tau)]-\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})
$$

机器人场景通常还要叠加：
- 安全硬约束：关节限位、碰撞、速度限制。
- 任务成功奖励：状态机或规则 verifier。
- 效率项：时间、能耗、平滑度。
- KL 到参考策略，防止行为漂移。

### 3. 反馈类型

| 反馈类型 | 标注成本 | 信号密度 | 适用 |
|---|---:|---:|---|
| 轨迹成对偏好 | 中 | 中 | 整段行为质量 |
| 片段偏好 | 中 | 中高 | 长任务局部纠错 |
| 干预/接管 | 高但自然 | 高 | 遥操作安全闭环 |
| 数值打分 | 高 | 中 | 明确量纲指标 |
| 语言反馈 | 低 | 不定 | 风格与意图补充 |

## 代码骨架

```python
def preference_loss(reward_model, batch):
    pos = reward_model.score(batch["task"], batch["tau_pos"])
    neg = reward_model.score(batch["task"], batch["tau_neg"])
    return -torch.nn.functional.logsigmoid(pos - neg).mean()

def rlhf_step(policy, reward_model, ref_policy, rollouts):
    rewards = reward_model.score_trajectories(rollouts)
    advantages = gae_with_model_reward(rollouts, rewards)
    loss = ppo_clip_loss(policy, ref_policy, rollouts, advantages)
    policy.update(loss)
```

工程建议：
- 奖励模型与策略分开更新，避免奖励漂移。
- 保留规则安全层，奖励模型不能作为唯一安全机制。
- 对标注者一致性做检验，剔除冲突严重的样本。
- 用留出偏好集监控奖励模型准确率，而不只看训练奖励上升。

## 对比表

| 方法 | 需要什么 | 优点 | 局限 |
|---|---|---|---|
| BC | 专家动作 | 简单稳定 | 分布偏移、不会纠错 |
| IRL / GAIL | 示范轨迹 | 学隐式奖励 | 奖励不可解释、训练不稳 |
| RLHF-robot | 成对偏好/干预 | 对齐主观意图 | 标注噪声、奖励 hacking |
| 规则奖励 RL | 手写奖励 | 可解释、可验证 | 难覆盖复杂行为质量 |
| Human-in-the-loop RL | 在线人工反馈 | 纠错及时 | 人力成本高 |

## 面试追问链

- **Q：为什么机器人需要 RLHF？** → 任务成功之外的质量难写成奖励，例如自然度、舒适度、抓取稳度和人类偏好。
- **Q：RLHF 和 IRL 的区别？** → IRL 从专家示范反推奖励；RLHF 从比较/评分/干预等反馈中学习偏好。
- **Q：奖励模型过拟合会怎样？** → 策略会利用奖励模型漏洞产生"看似高分、实际糟糕"的行为，需要 KL 约束和真实评估集。
- **Q：成对偏好为什么用 Bradley-Terry？** → 它给出简单的概率模型，把偏好关系转成可微的奖励差目标。
- **Q：如何处理标注者不一致？** → 建模标注者置信度、多人投票、剔除低一致性样本，或分层奖励模型。
- **Q：安全如何保证？** → 规则安全层、可达集屏蔽、人工接管和形式化约束必须独立于学习奖励存在。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：具身 Agent：后训练（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 23「具身 Agent：后训练」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`具身智能 Agent（四）：具身 Agent：后训练`、`Part IV. 具身 Agent：后训练`、`32. 具身 Agent 的完整训练 Pipeline`、`Fast-RUA 为什么需要模型后训练？`、`固定什么、训练什么？`、`HexaShell 与 Fast-RUA 的关系`、`33. Expert Agent Trajectory Collection`、`Teacher 真正运行环境，而不是直接生成一段标准答案`、`34. Robot-use SFT Dataset`、`和通用 SFT 完全对应，只是输入变成多模态`、`源码与实际入口`、`35. Concise Reasoning 与 Non-thinking SFT`、`为什么不能简单地关闭 Thinking Mode？`、`The measured target is valid. Approach from above.`、`Conceptual API only, not a real motion command.`、`36. VQA Co-training 与能力保持`、`一个模型为何要训练两类输出？`、`37. Online Robot Agent RL Environment`、`在线 RL 和专家数据生成有什么不同？`、`38. Episode Reward 与 Token-level Optimization`、`八次尝试怎样产生训练信号？`、`39. Group Filtering 与 Adaptive Sampling`、`Group Filtering 不是只保留成功轨迹`、`40. Distributed Rollout 与 GRPO Training`

完整推导、公式与案例见课程原文：[具身 Agent：后训练 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Deep Reinforcement Learning from Human Preferences (arXiv:1706.03741)](https://arxiv.org/abs/1706.03741)
- [Training language models to follow instructions with human feedback (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155)
- [Hugging Face RLHF 课程](https://huggingface.co/learn/llm-course/chapter12/1)
- [Stable-Baselines3 官方文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rlhf`、`dpo`、`il`、`gail`、`dagger`、`rl-ppo`
