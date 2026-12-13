+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Diffusion Policy"
skill_id = "dp"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Diffusion Policy：扩散策略动作去噪、多模态动作分布建模、动作分块与滚动时域控制，含对比表与面试追问链。"
math = false
+++

# Diffusion Policy

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`dp`

## 技能概述

Diffusion Policy 把**扩散模型用于机器人策略**：策略不直接回归动作，而是学"从噪声去噪生成动作序列"的条件扩散过程 $\pi(a|o)$。相比直接回归（MSE）或分类式策略，它能**表达多模态动作分布**（同一观测下多种合理动作），训练稳定、生成质量高。配合**动作分块**（一次生成未来一段动作）与**滚动时域控制**（receding horizon，每步重新规划），兼顾长程一致性与闭环响应。它是近年机器人模仿学习的 SOTA 范式（见 `diffusion-policy`、`dl-gen`、`act`）。

主线：**为什么用扩散 → 条件去噪生成动作 → 视觉条件与动作表示 → 分块与滚动时域 → 与 BC/ACT 对比**。

```mermaid
flowchart TD
    A[观测 o<br/>图像+本体感受] --> B[条件扩散模型]
    C[高斯噪声 a_K] --> D[迭代去噪<br/>预测噪声/动作]
    B --> D
    D --> E[动作块 a_t..a_t+k]
    E --> F[执行前几步]
    F --> G[滚动时域: 新观测重新生成]
    G --> B
```

## 为什么用扩散做策略

- **多模态**：行为克隆用 MSE 回归会把多种合理动作平均成"四不像"；扩散能建模多峰分布，采样得到一种合理动作（见 `dl-gen`、`act` 的 CVAE 对比）；
- **稳定训练**：扩散的去噪损失是简单的监督信号，比 GAN 式或自回归动作预测更稳定；
- **高维动作**：适合高维连续动作空间（双臂、灵巧手）。

## 条件去噪生成动作

- **前向**：给真实动作块加噪 $a^k=\sqrt{\bar\alpha_k}a^0+\sqrt{1-\bar\alpha_k}\epsilon$；
- **反向**：训练去噪网络 $\epsilon_\theta(a^k,k,o)$ 预测噪声（条件于观测 o）；采样时从噪声 $a^K$ 迭代去噪得到动作（DDPM/DDIM，见 `dl-gen`）；
- **条件注入**：图像用 CNN/ViT 编码、本体感受拼接，通过 FiLM/交叉注意力注入去噪网络（见 `vlm`、`proprio-fusion`）；
- **动作表示**：可预测绝对动作或相对/残差动作，配合归一化。

## 动作分块与滚动时域

- **动作分块（Action Chunking）**：一次生成未来 k 步动作序列，降低决策频率、缓解复合误差（见 `act`）；
- **滚动时域控制（Receding Horizon）**：每次只执行生成动作块的前几步（或一步），然后用新观测重新生成——保持闭环响应，避免长开环漂移；
- **时间集成（Temporal Ensembling）**：多个重叠动作块的预测加权平均，平滑输出（见 `act`）。

## 与其它策略对比

| 方法 | 动作分布 | 分块 | 特点 |
| --- | --- | --- | --- |
| 单步 BC | 单峰（MSE） | 否 | 简单，多模态差 |
| ACT | CVAE 多峰 | 是 | 高频双臂，稳定 |
| Diffusion Policy | 扩散多峰 | 是 | 表达力强、SOTA |
| RL 策略 | 依算法 | 视情况 | 需奖励（见 `rl-agent`） |

## 工程要点

- **去噪步数**：步数多质量高但慢，DDIM/一致性蒸馏可减少步数（见 `distill`、`latency-tuning`）；
- **实时性**：控制周期有限，扩散采样开销需控制（见 `deploy-codesign`、`edge-infer`）；
- **观测历史**：常输入多帧历史提升时序理解（见 `ctx-window` 的时序思想）；
- **RL 微调**：扩散策略可用 DPPO/ReinFlow 等做奖励微调（见 `diffusion-rl`）；
- **评测**：LIBERO/CALVIN 等基准的成功率（见 `bench-embodied`）。

## 面试追问链

1. **Q**：Diffusion Policy 相比 MSE 行为克隆的优势？
   **A**：MSE 把多模态动作平均成折中动作（可能不可行）；扩散能建模多峰动作分布，采样得到一种合理动作，表达力更强，训练也更稳定。
2. **Q**：什么是动作分块 + 滚动时域？
   **A**：分块是一次生成未来 k 步动作（降低决策频率、减复合误差）；滚动时域是只执行前几步就用新观测重新生成，保持闭环响应，避免长开环漂移。
3. **Q**：扩散策略为什么采样慢，怎么加速？
   **A**：生成动作要迭代多步去噪，每步都过网络。加速：DDIM 少步采样、一致性模型/蒸馏减少步数（见 `distill`）、轻量网络与部署优化（见 `edge-infer`）。
4. **Q**：扩散策略如何条件于观测？
   **A**：把图像（CNN/ViT）与本体感受编码成条件特征，通过 FiLM 调制或交叉注意力注入去噪网络，引导去噪朝着符合当前观测的动作生成。

## 推荐学习资源

- [Diffusion Policy 论文 (arXiv:2303.17792)](https://arxiv.org/abs/2303.17792)
- [DDPM 论文 (arXiv:2006.11239)](https://arxiv.org/abs/2006.11239)
- [Hugging Face Diffusers 文档](https://huggingface.co/docs/diffusers/)
- [Diffusion Policy 官方代码](https://github.com/columbia-ai-robotics/diffusion_policy)

## 关联技能点

`diffusion-policy`（扩散策略）、`dl-gen`（生成模型数学）、`act`（动作分块）、`diffusion-rl`（扩散策略 RL 微调）、`il`（模仿学习）、`proprio-fusion`（本体感受融合）、`bench-embodied`（具身评测基准）、`deploy-codesign`（部署共设计）。
