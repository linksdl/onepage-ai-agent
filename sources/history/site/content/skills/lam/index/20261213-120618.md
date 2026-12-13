+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LAM"
skill_id = "lam"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "LAM（Latent Action Models）：从无动作标注视频学习潜在动作表征，VLA 与视频预测结合，含对比表与面试追问链。"
math = false
+++

# LAM

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`lam`

## 技能概述

机器人数据的瓶颈之一是**动作标注昂贵**：遥操作、示教采集的动作标签难以规模化，而互联网和机器人视频却海量存在。**LAM（Latent Action Models，潜在动作模型）** 的核心思想是：从相邻视频帧中**自监督地学出"发生了什么动作"的离散潜在编码**——把帧间变化压缩成一小组有限 token（latent action），再用这些伪动作标签训练一个视频条件的动作策略。这样绕开了显式动作标注，把"预测下一帧"和"生成动作"解耦为两阶段。代表工作有 Latent Action Models (LAM)、V-JEPA 类表征、以及 Genie 式的"可交互环境" latent action。

主线：**视频帧对 → 自监督学潜在动作 → 用 latent action 训练策略 → 推理时映射到真实动作**。

```mermaid
flowchart TD
    A[视频帧 o_t, o_t+1] --> B[Inverse Dynamics<br/>编码器 q(z|o_t,o_t+1)]
    B --> C[离散潜在动作 z<br/>codebook 量化]
    C --> D[训练: 用 z 监督策略<br/>π(a|o,z) 对齐真实动作]
    C --> E[训练视频模型<br/>p(o_t+1|o_t,z)]
    D & E --> F[推理: 从目标帧反推 z<br/>再解码为真实动作]
```

## 核心机制

1. **逆动力学编码器**：给定相邻两帧 $(o_t, o_{t+1})$，编码器 $q_\phi(z \mid o_t, o_{t+1})$ 输出潜在动作 $z$。因为帧间差异主要由"执行的动作"造成，所以 $z$ 承接了动作信息；
2. **离散化**：把 $z$ 量化到有限 codebook（类似 VQ-VAE），得到离散 token，便于建模与泛化；
3. **正向视频模型**：$p_\theta(o_{t+1}\mid o_t, z)$ 学会"在状态 $o_t$ 执行潜在动作 $z$ 会得到什么观测"，相当于学了一个 latent 世界模型；
4. **动作解码/对齐**：用少量带真实动作的数据，把每个 latent action 对齐到真实动作空间，训练最终策略（或让策略直接以 $z$ 为条件，再用轻量映射输出关节指令）。

数学上可看作：在**没有 $a_t$ 标注**时，用 $z_t$ 作为 $a_t$ 的替代监督信号，让策略学习 $\pi(a_t \mid o_t, z_t)$。

## 与相关范式对比

| 范式 | 动作监督 | 数据来源 | 特点 |
| --- | --- | --- | --- |
| 行为克隆 BC | 真实动作 $a_t$ | 示教轨迹 | 简单，依赖动作标注（见 `il`） |
| 潜在动作 LAM | 自监督 $z_t$ | 无标注视频 | 数据规模大，但需对齐真实动作 |
| 世界模型 / JEPA | 预测未来表征 | 视频 | 学表征，不直接出动作 |
| 视频生成式策略 | 生成未来帧 | 视频+少量动作 |  planning 与生成结合（见 `t2v`、`diffusion policy`） |

LAM 的价值在于**把海量无标注视频变成可用的"动作监督"**，缓解机器人数据稀缺；局限是潜在动作不一定与物理动作一一对应，对齐精度决定能否真正控制机器人。

## 训练与落地要点

- **帧采样间隔**：间隔太大，帧间变化包含太多无关因素；太小则动作信号微弱，需选择合适的 $\Delta t$；
- **codebook 大小**：太大难学、泛化差，太小表达力不足，是精度与泛化的权衡；
- **遮挡与静态帧**：几乎静止的帧对没有有效动作信号，需要过滤或降权；
- **从仿真验证**：先在可控仿真里验证 latent action 是否对应真实控制，再迁移真实数据（见 `domain-rand`）；
- **与 VLA 结合**：把 latent action token 作为 VLM 输出的"动作词表"，统一视觉-语言-动作空间。

## 面试追问链

1. **Q**：LAM 解决的核心问题是什么？
   **A**：解决机器人动作标注昂贵、数据量不足的问题。它从无动作标注的视频里自监督学出潜在动作编码，把视频数据转化为可训练策略的监督信号。
2. **Q**：为什么相邻帧能学出"动作"？
   **A**：在短时间间隔内，观测变化主要由智能体执行的动作引起（环境相对静态），因此帧间差携带动作信息，逆动力学编码器可把它压缩成潜在动作。
3. **Q**：latent action 如何变成机器人能执行的动作？
   **A**：用少量带真实动作标注的数据做对齐，训练一个解码/映射把 latent action 对应到真实动作空间，或让策略以 latent action 为条件直接输出控制指令。
4. **Q**：LAM 和世界模型的区别？
   **A**：世界模型学"状态如何演化"（预测未来观测/表征），目的是表征或规划；LAM 特别强调把帧间变化编码成**离散、可作为动作替代**的 token，用于监督策略学习。

## 推荐学习资源

- [Latent Action Models 论文](https://arxiv.org/search/?query=latent+action+models&searchtype=all)
- [V-JEPA 论文 (arXiv:2306.07631)](https://arxiv.org/abs/2306.07631)
- [Genie: Generative Interactive Environments](https://arxiv.org/abs/2402.15332)
- [Behavior Cloning 综述](https://arxiv.org/abs/2306.09317)

## 关联技能点

`il`（模仿学习）、`diffusion-policy`（扩散策略）、`vlm`（视觉语言模型）、`t2v`（视频生成）、`rl-robot`（机器人 RL）、`domain-rand`（域随机化）、`offline-rl`（离线 RL）。
