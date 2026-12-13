+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ACT"
skill_id = "act"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "ACT：CVAE 动作分块、高频双臂模仿、Action Chunking 与时序聚合，缓解模仿学习的因果混淆与复合误差，含对比表与面试追问链。"
math = false
+++

# ACT

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`act`

## 技能概述

ACT（Action Chunking with Transformers）是机器人模仿学习的经典方法，核心是**一次预测一段动作序列（action chunk）而非单步动作**。它用 **CVAE（条件变分自编码器）**建模人类示教的多模态性，用 Transformer 作为骨干，并以**高频（如 50Hz）双臂遥操作数据**训练。动作分块带来两大好处：缓解**因果混淆**（causal confusion，单步 BC 难以判断当前动作到底由哪个观测引起）、减少**复合误差**（compounding error，逐步误差累积导致轨迹漂移）。与之配套的是**时序聚合（temporal ensembling）**，对多个重叠 chunk 的预测加权平均，让执行更平滑。

主线：**行为克隆的困境 → 动作分块 → CVAE 多模态建模 → 时序聚合 → 高频双臂实践**。

```mermaid
flowchart TD
    A[观测: 图像+关节角] --> B[CVAE 编码器<br/>条件 on 观测]
    B --> C[潜变量 z ~ N 0,I]
    C --> D[Transformer 解码器]
    D --> E[动作块 a_t..a_t+k<br/>一次预测k步]
    E --> F[时序聚合<br/>多chunk加权平均]
    F --> G[执行 + 高频反馈]
```

## 为什么需要动作分块

传统单步行为克隆 $\pi(a_t \mid o_t)$ 有两个顽疾：

- **因果混淆**：观测变化可能是上一动作造成的，模型错误地把当前动作归因于无关特征；
- **复合误差**：每步小误差累积，轨迹越走越偏（分布外状态），最终失败。

动作分块改为预测 $\pi(a_{t:t+k} \mid o_t)$——一次输出未来 $k$ 步动作，减少决策频率、平滑轨迹，显著降低复合误差。代价是响应变化变慢，因此 $k$ 不能太大，并配合高频反馈。

## CVAE 的作用

人类示教是**多模态**的：同一个场景可能有多种合理动作（从左/从右抓取）。直接用 MSE 回归会平均出一个"四不像"动作。CVAE 用潜变量 $z$ 显式建模这种多峰分布：

- **编码器** $q_\phi(z \mid o, a_{t:t+k})$：把"观测+动作块"编码成潜变量分布；
- **解码器** $\pi_\theta(a_{t:t+k} \mid o, z)$：给定观测与采样 $z$，生成动作块；
- **训练**：最大化证据下界（ELBO），同时约束 $z$ 接近标准正态先验；
- **推理**：$z$ 从先验 $\mathcal{N}(0,I)$ 采样，得到一种合理的动作模式。

## 时序聚合（Temporal Ensembling）

由于每个时刻都会基于当前观测生成一个新的动作块，多块之间会重叠。ACT 对这些重叠预测做**加权平均**（常用指数权重，越新的块权重越高）：对每一步动作，把所有"覆盖到它"的 chunk 的预测按权重融合。这让输出更平滑、减少抖动，相当于一种隐式的闭环校正。

## 与其它模仿学习方法对比

| 方法 | 输出 | 多模态处理 | 特点 |
| --- | --- | --- | --- |
| 单步 BC | 单步动作 | MSE 平均 | 简单，但因果混淆+复合误差 |
| ACT | 动作块 + CVAE | 潜变量 | 平滑、稳定，双臂高频 |
| Diffusion Policy | 动作块 + 扩散 | 扩散多模态 | 表达力更强（见 `diffusion-policy`） |
| DAgger | 单步 + 专家纠偏 | 交互式数据 | 缓解分布偏移（见 `il`） |

## 工程要点

- **高频遥操作**：ACT 依赖 50Hz 级双臂数据，硬件与数据采集门槛较高；
- **观测选择**：图像 + 本体感受（joint angles），多相机视角提升鲁棒性（见 `proprio-fusion`）；
- **chunk 长度权衡**：太短退化为单步、太长响应迟钝，$k$ 需按任务频率调；
- ** SIM 数据**：可用仿真批量生成示教降低采集成本（见 `simd`、`domain-rand`）。

## 面试追问链

1. **Q**：动作分块解决了模仿学习的什么问题？
   **A**：降低决策频率、平滑轨迹，缓解因果混淆（不必每步重新判断因果）和复合误差（一步预测多步，减少逐步累积偏差）。
2. **Q**：为什么用 CVAE 而不是直接 MSE 回归动作？
   **A**：人类示教是多峰的（同一状态多种合理动作），MSE 会把多模态平均成模糊的折中动作；CVAE 用潜变量 $z$ 建模多峰分布，采样 $z$ 得到一种合理模式。
3. **Q**：时序聚合为什么能让执行更平滑？
   **A**：多个重叠 chunk 对同一步动作都有预测，加权平均相当于隐式集成，抵消单次预测的抖动，同时用较新 chunk 更高权重实现闭环校正。
4. **Q**：ACT 和 Diffusion Policy 都做 action chunking，区别？
   **A**：ACT 用 CVAE + Transformer 一次回归动作块；Diffusion Policy 用扩散模型迭代去噪生成动作块，表达更复杂分布的能力更强但采样更慢。

## 推荐学习资源

- [ACT 论文 (arXiv:2304.13705)](https://arxiv.org/abs/2304.13705)
- [DAgger 论文](https://www.ri.cmu.edu/pub_files/2011/4/Ross-Algorithms-Incurring-Expert-Annotations.pdf)
- [Diffusion Policy 论文 (arXiv:2303.17792)](https://arxiv.org/abs/2303.17792)

## 关联技能点

`il`（模仿学习）、`diffusion-policy`（扩散策略）、`lam`（潜在动作模型）、`proprio-fusion`（本体感受融合）、`domain-rand`（域随机化）、`dexterous`（灵巧手）、`rl-robot`（机器人 RL）。
