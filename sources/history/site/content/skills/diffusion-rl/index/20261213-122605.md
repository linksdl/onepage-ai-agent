+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "扩散策略 RL 微调"
skill_id = "diffusion-rl"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "扩散策略 RL 微调：DPPO（去噪链 MDP 化+链内 PPO-Clip）、ReinFlow（注入噪声算精确似然、BC→RL）、FPO/FQL 免似然路线，含对比表与面试追问链。"
math = false
+++

# 扩散策略 RL 微调

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`diffusion-rl`

## 技能概述

扩散策略（Diffusion Policy，见 `dp`）擅长模仿学习，但它**只会克隆、不会超越**——要进一步提升需引入 RL 微调（用任务奖励优化）。难点是扩散模型的**似然难以计算**（去噪过程涉及多步），传统 PPO 的策略梯度需要 $\log\pi(a|s)$，无法直接用。近年的解法：**DPPO** 把去噪链视为 MDP 并在链内做 PPO-Clip；**ReinFlow** 注入噪声使似然可精确计算，实现 BC→RL 平滑过渡；**FPO/FQL** 走免似然路线（flow/能量匹配）。这是扩散策略从"模仿"迈向"自主优化"的前沿方向（见 `rl-agent`、`diffusion-policy`）。

主线：**扩散策略的似然难题 → DPPO（去噪链 MDP）→ ReinFlow（精确似然）→ FPO/FQL（免似然）→ 路线对比**。

```mermaid
flowchart TD
    A[预训练扩散策略 BC] --> B{RL 微调}
    B --> C[DPPO<br/>去噪链当作MDP<br/>链内PPO-Clip]
    B --> D[ReinFlow<br/>注入噪声→精确似然<br/>BC→RL]
    B --> E[FPO/FQL<br/>免似然/流匹配]
    C & D & E --> F[奖励优化后的策略]
```

## 核心难题：扩散的似然

PPO 等策略梯度需要策略的**可计算对数概率** $\log \pi_\theta(a|s)$，但扩散策略生成动作是逐步去噪的随机过程，其边缘似然 $\pi(a|s)$ 涉及对所有去噪路径积分，**难以精确计算**。这是把 RL 用到扩散策略的根本障碍。

## 主要方法对比

| 方法 | 核心思路 | 似然 | 特点 |
| --- | --- | --- | --- |
| DPPO | 把去噪链建模为 MDP，在每个去噪步用 PPO-Clip 优化 | 链内逐步（条件高斯可算） | 复用 PPO，稳定 |
| ReinFlow | 训练时注入可控噪声，构造可精确计算的似然 | 精确 | BC→RL 自然过渡 |
| FPO / FQL | 用流匹配/能量匹配等免似然目标 | 不需似然 | 前沿，理论新 |
| DPOK / DDPO | 把扩散模型当作 RL 策略（图像生成常用） | 近似 | 生成领域先驱 |

**DPPO（Diffusion-PPO）**：把"从噪声逐步去噪成动作"的 K 步过程看成一条 MDP 轨迹，状态是中间带噪动作，动作是下一步去噪，奖励只在最后一步（真实环境奖励）给出，去噪步内部用 PPO-Clip 优化。这样绕开了边缘似然难题，但信用分配链变长。

**ReinFlow**：通过构造性注入噪声让策略变成**可精确算似然**的分布，从而能直接用标准 RL 目标，并从 BC 预训练平滑过渡到 RL 微调。

**FPO / FQL**：走免似然（likelihood-free）路线，用流匹配/一致性目标直接优化策略使奖励提高，避免似然计算。

## 工程要点

- **先 BC 后 RL**：扩散策略通常先用示范数据 BC 预训练（见 `dp`、`diffusion-policy`），再加奖励微调，从已知好策略出发更稳定；
- **奖励来源**：任务成功率、可验证奖励（见 `rl-agent`），或学习式奖励模型；
- **采样成本**：扩散策略每步要多次去噪，rollout 慢，RL 采样昂贵；
- **稳定性**：RL 微调可能破坏 BC 学到的行为，需 KL 约束/保守更新（见 `rl-agent` 的策略漂移）；
- **评测**：任务成功率 + 与 BC 基线对比，确认微调真的带来提升（见 `eval-protocol`）。

## 面试追问链

1. **Q**：为什么扩散策略难以直接做 RL 微调？
   **A**：PPO 等需要策略的可计算对数概率 $\log\pi(a|s)$，但扩散生成动作是逐步去噪的随机过程，其边缘似然要对所有去噪路径积分，难以精确计算。
2. **Q**：DPPO 怎么绕过似然难题？
   **A**：把去噪链看作一条 MDP 轨迹——状态是中间带噪动作、动作是下一步去噪，每步的条件分布是简单高斯（似然可算），于是能在链内用 PPO-Clip 优化，环境奖励在链末端给出。
3. **Q**：ReinFlow 的思路是什么？
   **A**：通过注入可控噪声把策略构造成似然可精确计算的分布，这样能直接用标准 RL 目标优化，并实现从行为克隆到 RL 的平滑过渡。
4. **Q**：为什么扩散策略 RL 微调要先 BC 预训练？
   **A**：扩散策略采样慢、RL 采样昂贵，从随机初始化直接 RL 效率低且不稳。BC 先学到合理行为分布，RL 只需在此基础优化奖励，更稳定高效。

## 推荐学习资源

- [Diffusion Policy 论文 (arXiv:2303.17792)](https://arxiv.org/abs/2303.17792)
- [DPPO 论文 (arXiv:2407.03754)](https://arxiv.org/abs/2407.03754)
- [ReinFlow 相关研究](https://arxiv.org/search/?query=ReinFlow+diffusion+policy+RL&searchtype=all)
- [DDPO 论文 (arXiv:2305.13301)](https://arxiv.org/abs/2305.13301)

## 关联技能点

`dp`（Diffusion Policy）、`diffusion-policy`（扩散策略）、`rl-agent`（RL for Agent）、`a2c`（Actor-Critic/PPO）、`offline-rl`（离线 RL）、`il`（模仿学习）、`eval-protocol`（评测协议）、`dl-gen`（生成模型数学）。
