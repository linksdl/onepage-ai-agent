+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA"
skill_id = "vla"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "VLA 视觉-语言-动作模型：把预训练 VLM 的视觉语义能力迁移为机器人动作策略。含 RT-1/RT-2/OpenVLA/π0 技术路线对比、动作专家与动作分块、flow matching 生成动作、残差 VLA（冻结骨干 + RL 残差修正）、效率优化与工程要点。"
math = true
+++

# VLA 视觉-语言-动作模型

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla`

## 技能概述

VLA（Vision-Language-Action）模型把预训练视觉语言模型（VLM）的**视觉感知与语义理解能力**迁移到机器人控制上：输入一张图像 + 一句自然语言指令，直接输出机器人的动作序列。它让机器人"看懂场景、听懂指令、做出动作"，是具身智能通向通用策略的核心范式。

核心思路是：**不在零开始训机器人策略，而是站在 VLM 的肩膀上做适配**。VLM 在海量多模态数据上学到的世界知识，正好补上机器人策略最缺的泛化能力——跨物体、跨场景、跨任务的迁移。

一句话记住 VLA：**VLM 负责"看懂听懂"，动作专家负责"怎么动"，两者拼成一个端到端策略**。

## 从 VLM 到 VLA：技术脉络

VLA 的演进是一条"把动作 token 化、并入自回归/生成式框架"的路线：

| 模型 | 关键思路 |
| --- | --- |
| **RT-1** | 用 Transformer 把图像+指令映射成离散动作 token，开创端到端机器人 Transformer |
| **RT-2** | 把动作也当作"文本 token"，与互联网知识一起做 co-fine-tune，动作与语言共享词表，显著提升语义泛化 |
| **OpenVLA** | 开源 7B VLA，用 Llama2 + SigLIP/ DINOv2 主干，离散动作 token 自回归生成，LVIS 数据训练 |
| **π0** | 用流匹配（flow matching）的**连续动作专家**替代离散 token，支持高频、灵巧的连续控制 |
| **SmolVLA** | 轻量社区路线：小 VLM + flow matching 动作专家，单卡可训、CPU 可部署 |

可以归纳出两条动作建模路线：

- **离散 token 自回归**（RT-2、OpenVLA）：把动作离散化成 token，像生成文本一样逐 token 生成，复用 LLM 的成熟框架，但精度受离散化粒度限制。
- **连续动作生成**（π0、SmolVLA）：用扩散或流匹配直接生成连续动作，精度和频率更高，适合灵巧操作。

## VLA 的整体架构

以带动作专家的现代 VLA（π0 / SmolVLA 一类）为例，架构由三部分拼成：

```mermaid
flowchart LR
  A[RGB 图像序列] --> V[VLM 视觉编码器<br/>SigLIP/DINOv2]
  B[语言指令] --> T[Tokenizer]
  C[机器人本体状态] --> P[线性投影成单 token]
  V --> F[VLM 主干<br/>自注意力融合]
  T --> F
  P --> F
  F -->|VLM 特征| X[动作专家 Action Expert<br/>交错 Cross/Self Attention]
  D[噪声动作] --> X
  X -->|flow matching 去噪| E[动作块 a_t..a_t+n]
```

- **VLM 主干**：视觉编码器（如 SigLIP）把图像编码成视觉 token，与语言 token、本体状态 token 拼接后送入语言模型主干，输出融合特征。
- **动作专家（Action Expert）**：一个独立的 Transformer，以 VLM 特征为条件，生成动作。π0/SmolVLA 用**交错排列的 cross-attention 与 self-attention**：cross-attention 让动作 token 读取 VLM 特征，self-attention 让动作 token 之间互相建模（带因果掩码，只看块内之前的动作）。
- **动作分块（action chunking）**：一次生成未来 n 步的动作块 $(a_t,\dots,a_{t+n})$，而不是一步步出动作——减少累积误差、提升控制平滑度与频率。

## 流匹配：连续动作怎么生成

流匹配（Flow Matching）训练一个向量场 $v_\theta$，把噪声逐步"流"成真实动作。给定真实动作块 $A_t$，加噪得到 $A_t^\tau = \tau A_t + (1-\tau)\epsilon$（$\epsilon\sim\mathcal{N}(0,I)$），训练目标是让模型预测的速度场逼近目标场：

$$
\mathcal{L}_\tau(\theta) = \mathbb{E}\left[\left\|v_\theta(A_t^\tau, o_t) - u(A_t^\tau \mid A_t)\right\|^2\right],\quad u = \epsilon - A_t
$$

其中 $o_t$ 是 VLM 在第 N 层提取的特征。推理时从纯噪声出发，沿学到的向量场积分若干步，得到干净的动作块。相比 DDPM 式扩散，流匹配的路径更直、采样步数更少，适合机器人高频控制。

对比离散 token 方案：流匹配直接输出连续值，没有离散化精度损失，但需要配套连续动作 head 与积分采样；离散 token 复用 LLM 生成框架、实现简单，但动作粒度受词表限制。

## 效率优化：让 VLA 跑得动

VLA 落地最大障碍是推理成本——机器人控制要求高频（几十 Hz），大模型推理太慢。SmolVLA 给出了几个可复用的优化思路：

- **层跳过（layer skipping）**：不使用 VLM 最后一层特征，而是取前 $N = L/2$ 层的特征——下游任务的最佳特征未必在最后一层，这样能省掉一半的 LLM 与动作专家计算。
- **视觉 token 压缩**：用 pixel shuffle 把每帧视觉 token 限制在 64 个，避免高分辨率图像带来的 token 爆炸。
- **异步推理栈**：把"感知 + 动作预测"与"动作执行"解耦——上一块动作在执行时，后端已在算下一块，从而提高控制频率。
- **缩小动作专家**：动作专家隐藏维度取 VLM 的 0.75 倍，降低参数与计算。

这些优化让小型 VLA 用单卡训练、消费级 GPU 甚至 CPU 部署，同时保持接近大 10 倍模型的性能——**"小而精 + 异步"是 VLA 工程落地的关键路线**。

## 残差 VLA：冻结骨干 + RL 修正

另一个重要范式是**残差 VLA**：把预训练 VLA 冻结作为基础策略，在其上叠加一个小的残差动作修正项，用强化学习专门优化这个残差：

$$
a = \pi_{\text{VLA}}(o) + \Delta a_{\text{RL}}(o)
$$

这样做的动机：VLA 提供了很强的通用先验，但在具体任务上未必最优；直接用 RL 微调整个 VLA 既慢又容易破坏其通用能力。冻结骨干、只训残差，既保留通用性，又能针对特定任务（精度、成功率、安全性）做在线提升。这也是"模仿学习打底 + RL 精修"在具身领域的体现。

## 常见陷阱与面试追问链

- **核心区别**：VLM 输出文字、VLA 输出动作；离散 token 路线 vs 连续生成路线（flow matching/diffusion）。
- **追问链**：VLA 是什么（VLM+动作）→ 为什么用 VLM 初始化（语义泛化）→ 动作怎么建模（离散 token / flow matching）→ 为什么要 action chunking（减累积误差、提频率）→ 怎么提速（层跳过、token 压缩、异步）→ 残差 VLA 解决什么（通用先验 + 任务精修）。
- **概念辨析**：action chunking 一次出多步但要注意块内的因果依赖；流匹配比扩散采样步数少；冻结骨干是为了不破坏通用能力。
- **落地要点**：高频控制要求推理速度，异步推理栈是工程关键；小模型 + 社区数据也能达到可用性能。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：GR00T 与 SONIC（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 10「GR00T 与 SONIC」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`人形机器人 System 1（VLA）与 System 0（全身运动控制）`、`1. 整体架构：两个系统分别解决什么问题`、`1.1 为什么不能只靠一个模型？`、`1.2 核心区别`、`1.3 两个闭环，而不是一个开环`、`2. System 1：GR00T 如何理解任务并生成动作`、`2.1 VLA 是什么？`、`2.2 GR00T 的两部分结构`、`2.3 为什么一次预测多个动作？`、`2.4 Flow Matching 的直觉解释`、`2.5 VLA 输出可以如何表示？`、`2.6 GR00T 的训练分为哪几步？`、`3. System 0：SONIC 如何学习全身运动控制`、`3.1 什么是全身运动控制（WBC）？`、`3.2 先认识一条常见替代路线：下半身 RL + 上半身 IK`、`3.3 SONIC 的核心任务：Motion Tracking`、`3.4 SONIC 的网络：编码器 + Motion Token + 控制解码器`、`3.5 SONIC 如何从 token 得到关节控制？`、`3.6 SONIC 的强化学习训练：PPO + 跟踪奖励`、`3.7 SONIC 学到的是什么，又没有学到什么？`、`4. 两个系统如何通过 Motion Token 连接`、`4.1 最关键的接口公式`、`4.2 官方实例中的准确维度`、`4.3 两种控制频率如何配合？`

完整推导、公式与案例见课程原文：[GR00T 与 SONIC · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [RT-2 论文：Vision-Language-Action Models](https://arxiv.org/abs/2307.15809)
- [OpenVLA 论文](https://arxiv.org/abs/2406.09246)
- [π0 / Flow Matching 策略论文](https://arxiv.org/abs/2412.02637)
- [SmolVLA 论文](https://arxiv.org/abs/2506.01844)

## 关联技能点

→ `il`、`rl-robot`、`embodied-data`、`e2e-vla`、`world-model`、`e2e-ad`
