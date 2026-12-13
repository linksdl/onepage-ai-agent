+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "GRPO"
skill_id = "grpo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "GRPO 组相对策略优化：无 critic 的组基线优势、PPO 式裁剪更新、可验证奖励与推理强化，以及 DAPO/Dr.GRPO/GSPO/VAPO/CISPO 等改进方向。"
math = false
+++

# GRPO

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`grpo`

## 技能概述

GRPO（Group Relative Policy Optimization）是大模型强化学习后训练中的策略优化方法。它对同一个问题采样一组答案，用这组答案的奖励均值/标准差构造相对优势，从而**不再需要训练独立的 value/critic 网络**。在推理模型训练中，GRPO 常配合可验证奖励（答案正确性、格式、工具调用是否成功）使用，显著降低显存与工程复杂度，代表路线包括 DeepSeekMath/DeepSeek-R1 一类推理强化。

主线是：**同一 prompt 采样一组 → 规则/模型打分 → 组内相对优势 → 裁剪更新 → KL 约束参考模型**。

```mermaid
flowchart TD
    P[prompt] --> S[采样一组回答 o1...oG]
    S --> R[奖励模型/规则验证器打分]
    R --> A[组内归一化优势<br/>Ai = ri - mean/std]
    A --> U[GRPO 策略更新<br/>ratio + clip + KL]
    U --> P
```

## 关键要点（联网核实）

- GRPO 在 DeepSeekMath 工作中提出，用于数学推理强化；DeepSeek-R1 进一步展示了规则奖励 + RL 激发长链推理的可能性。
- PPO 需要 actor、critic、reward model、reference model；GRPO 去掉 critic，用 group baseline 估计优势，减少显存和训练组件。
- 对每个 prompt 采样 G 个输出，奖励为 `r_i`，优势可写成 `A_i = (r_i - mean(r)) / std(r)`（原始形式），再做 PPO 式 clipped surrogate 更新。
- GRPO 依赖“组内方差”：如果一组答案奖励全相同，优势为 0 或不稳定，训练信号会消失。
- 推理 RL 常用 outcome reward + format reward，避免只用主观偏好；但也会带来长度偏置、奖励 hacking 和可验证任务覆盖有限的问题。

## 目标函数直觉

PPO 的核心是限制新旧策略概率比：

`ratio_i(θ) = πθ(o_i|q) / π_old(o_i|q)`

GRPO 对每个组内样本计算相对优势 `A_i`，用 `min(ratio * A, clip(ratio) * A)` 做保守更新，并加入对 reference model 的 KL 约束：

`J(θ) ≈ E[min(ratio·A, clip(ratio, 1-ε, 1+ε)·A)] - β·KL(πθ || π_ref)`

直觉上：

- 组内答得更好的样本提高概率；
- 答得差的样本降低概率；
- 不做逐 token value 估计，省掉 critic；
- KL 防止策略为拿奖励而偏离语言模型太远。

## GRPO 与 PPO/DPO 对比

| 方法 | 是否需要 critic | 优势来源 | 主要数据 | 优点 | 局限 |
| --- | --- | --- | --- | --- | --- |
| PPO/RLHF | 需要 | GAE + value model | prompt + reward model | 稳定成熟 | 显存与工程复杂 |
| DPO | 不需要 | 偏好对隐含奖励 | chosen/rejected | 简单离线 | 依赖偏好数据质量 |
| GRPO | 不需要 | 组内相对奖励 | 同 prompt 多采样 | 省 critic，适合可验证任务 | 组内无方差时信号弱 |
| RLOO | 不需要 | leave-one-out baseline | 多采样 | 基线无偏性更好 | 方差与采样成本仍在 |
| REINFORCE++ | 不需要 | 归一化回报 + baseline | 多采样 | 实现轻 | 稳定性依赖技巧 |

## 推理强化训练流程

1. **任务集构建**：选择可自动判定正确答案的任务，如数学、代码单测、逻辑题、工具调用结果。
2. **奖励设计**：正确性奖励为主，格式奖励为辅；避免奖励项过多导致目标漂移。
3. **分组采样**：每个 prompt 采样 G 个候选输出，控制 temperature、max tokens 与长度惩罚。
4. **打分与归一化**：规则验证器或 reward model 打分，计算组内相对优势。
5. **策略更新**：执行 GRPO clipped update，保留 ref KL，监控 entropy、KL、length、reward。
6. **过滤与反思**：去除过长截断、格式错误、奖励作弊样本；必要时做 rejection sampling 或 SFT 冷启动。
7. **评测**：独立测试集上评估 pass@k、平均长度、格式合规率与泛化任务表现。

## 常见改进方向

| 方向 | 关注问题 | 核心思路 |
| --- | --- | --- |
| DAPO | GRPO 中 clip、长度、采样偏差问题 | 动态采样、clip-higher、token-level 损失、长度惩罚 |
| Dr.GRPO | 长度偏置与方差归一化副作用 | 修改优势归一化与 KL 处理，减少“越短越占优/越长越占优”偏差 |
| GSPO | token 级 vs 序列级更新粒度 | 从序列层面稳定重要性采样与策略更新 |
| VAPO | value 辅助与训练稳定 | 在保留无 critic优点的同时引入可变价值估计或稳定项 |
| CISPO | 重要性采样权重控制 | 对离策略样本权重做裁剪/修正，降低方差 |

这些方向共同说明：GRPO 不是“简单去掉 critic”就完事，真正的难点在**优势估计、长度偏置、采样偏差、KL 约束和奖励可信度**。

## 工程要点

- **冷启动很重要**：完全从 base model 做推理 RL 可能不稳定；可用高质量 SFT 建立格式和基本推理能力。
- **奖励必须可验证**：规则奖励越清晰越不易 hacking；模型打分需单独评测一致性与偏差。
- **组内样本数权衡**：G 越大，基线估计越稳，但生成成本线性增加。
- **长度失控监控**：推理模型容易越训越长，需跟踪长度分布、截断率、每 token 奖励密度。
- **熵坍缩**：策略过快变确定会丧失探索；可监控 entropy 并调整 temperature/clip/KL。
- **拒绝采样与 RL 结合**：高质量正确轨迹可回流做 SFT/回放，形成闭环（见 `data-loop`、`forgetting`）。

## 面试追问链

1. **Q**：GRPO 为什么不需要 critic？
   **A**：它对同一个 prompt 采样一组回答，用组内奖励均值/标准差当相对基线，直接估计每个样本的优势，因此不需要学习 value function 来估计 baseline。

2. **Q**：GRPO 的主要缺陷是什么？
   **A**：组内奖励全相同时优势接近零，训练信号消失；采样组带来额外生成成本；长度和方差归一化会引入偏置；奖励设计不当会诱发 hacking。

3. **Q**：为什么推理任务特别适合 GRPO？
   **A**：数学、代码、逻辑等任务常有可自动验证的正确答案，可以构造低噪声规则奖励；同题多采样天然适合组内比较，且不需要昂贵人工偏好标注。

4. **Q**：PPO 和 GRPO 的联系是什么？
   **A**：GRPO 保留了 PPO 的概率比裁剪和保守更新思想，但把 PPO 中依赖 critic 的优势估计替换为组内相对奖励优势，因此结构和显存开销更轻。

5. **Q**：如何解决推理越训越长的问题？
   **A**：可在奖励中加入长度约束、设置 max tokens 与截断惩罚、使用 Dr.GRPO/DAPO 类修正，并监控 pass@k 与平均长度，避免只优化格式或长度而非正确性。

## 推荐学习资源

- [DeepSeekMath: GRPO 方法背景 (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)
- [PPO 论文 (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347)
- [DAPO 论文检索](https://arxiv.org/search/?query=DAPO+GRPO&searchtype=all)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

`rl-agent`（强化学习对齐）、`dpo`（偏好优化）、`algo-adv`（策略梯度）、`distill`（蒸馏）、`eval-protocol`（评测协议）、`fast-token`（高效推理）、`rl-lib`（强化学习库）、`data-loop`（数据闭环）。
