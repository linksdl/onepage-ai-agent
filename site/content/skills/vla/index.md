+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA"
skill_id = "vla"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 20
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


<!-- course-full-migration:foundation-of-embodied-ai -->
## GR00T 与 SONIC

<!-- course-meta:start -->

| 项目 | 说明 |
|---|---|
| 适用范围 | SONIC 论文集成：GR00T N1.5；文档 G1 工作流：N1.7、78 维动作、2.5 Hz 推理 / 50 Hz 动作流。Checkpoint 与观测配置须匹配 |
| 文档核验日期 | 2026-10-18 |
| 许可 | CC BY 4.0 · Xiong Zeng and contributors |

<!-- course-meta:end -->

<!-- course-toc:start -->
### 1. 整体架构：两个系统分别解决什么问题

<a id="course-section-02"></a>

#### 1.1 为什么不能只靠一个模型？

人形机器人同时面临两类难题：一类是**语义与任务问题**，例如识别水杯、理解“把杯子放进箱子”，并选择合理的动作；另一类是**动力学与接触问题**，例如双腿站稳、重心移动、落脚和弯腰时不跌倒。

在实际系统中，一种有效的工程思路是将它们分成两个层次：

- **System 1 / VLA（高层）：** 处理相机图像、语言指令和机器人状态，预测未来动作或运动潜变量。
- **System 0 / WBC（低层）：** 处理运动参考、关节角、关节速度、IMU 等，实时生成全身关节控制目标。

```mermaid
flowchart TD
    A[语言指令 + 相机图像 + 状态] --> B[System 1: GR00T VLA]
    B -->|Motion Token| C[System 0: SONIC Policy]
    D[IMU / 关节位置 / 关节速度] --> C
    C --> E[目标关节位置]
    E --> F[PD / 电机控制]
    F --> G[人形机器人与环境]
    G -.视觉反馈.-> A
    G -.本体反馈.-> D
```

**重点：** GR00T 不只是传统任务规划器，它可直接生成短时动作序列；SONIC 也不只是被动执行预设轨迹，它会结合实时机器人状态不断调整关节目标。

<a id="course-section-03"></a>

#### 1.2 核心区别

| 对比维度 | System 1：GR00T | System 0：SONIC |
|:---|:---|:---|
| 核心目标 | 理解任务，生成合适动作 | 跟踪动作，维持动态稳定 |
| 主要输入 | 图像、语言、机器人状态 | 运动目标、关节状态、IMU |
| 主要输出 | 未来 Action Chunk | 全身关节目标位置 |
| 典型模型 | VLM + Flow Matching DiT | Motion Encoder + RL Controller |
| 典型训练 | 大规模预训练、模仿微调 | Motion Tracking + PPO |
| 主要挑战 | 泛化、感知误差、长时任务 | 接触、平衡、运动耦合、抗扰 |
| 典型反馈 | 相机与任务状态，较低频 | 本体感觉，高频 |

<a id="course-section-04"></a>

#### 1.3 两个闭环，而不是一个开环

VLA 可以根据新相机图像周期性地重规划；SONIC 则在每个控制周期利用新的关节和 IMU 状态调整动作。分层设计的目的，不是让高层忽略物理，而是使高层不必在每一次视觉推理中重新解决复杂的全身动态控制。

---

<a id="course-section-05"></a>

### 2. System 1：GR00T 如何理解任务并生成动作

<a id="course-section-06"></a>

#### 2.1 VLA 是什么？

**VLA = Vision-Language-Action Model（视觉-语言-动作模型）。** 它比普通 VLM 多了一项能力：将感知和语言理解转换为机器人动作。

普通 VLM 往往输出文字：

$$
(\text{Image},\text{Language})\longrightarrow \text{Text}.
$$

VLA 则输出动作：

$$
(\text{Image},\text{Language},\text{Robot State})\longrightarrow \text{Action}.
$$

例如指令“拿起桌子上的水杯”，VLA 需要判断杯子在哪里、机器人处于什么姿态，并预测伸手、接近、抓取等动作。

<a id="course-section-07"></a>

#### 2.2 GR00T 的两部分结构

以 **GR00T N1.7** 为例，其主要由两个部分构成。[R3]

**1. Vision-Language Backbone（VLM）**

接收视觉和语言信息，提供多模态条件特征。N1.7 公开代码使用基于 Qwen3-VL 架构的 **Cosmos-Reason2-2B** 作为视觉语言骨干；它与早期 N1.5 / N1.6 的配置不同。

**2. Flow Matching Action Head**

以 VLM 特征和机器人本体状态为条件，用基于 **Diffusion Transformer（DiT）** 的动作头生成动作序列。这里的 Flow Matching 用来学习动作分布，而不是替代底层的物理控制器。

```mermaid
flowchart TD
    A[图像 / 语言] --> B[VLM Backbone]
    B --> C[多模态条件特征]
    D[机器人本体状态] --> E[Flow Matching DiT]
    C --> E
    N[随机动作噪声] --> E
    E --> F[未来动作序列 Action Chunk]
```

<a id="course-section-08"></a>

#### 2.3 为什么一次预测多个动作？

GR00T 不是只能输出单个瞬时动作。动作头通常预测长度为 $H$ 的短时序列：

$$
A_t=[a_t,a_{t+1},\ldots,a_{t+H-1}].
$$

这里 $a_t$ 表示一个动作时间步，$H$ 表示 **Action Horizon**。N1.7 的默认长度为 **40 步**。[R3]

**Action Chunk 的好处：** 一次推理产生连续动作，减少每个电机控制周期都调用大型 VLA 的开销。**但不能理解为必须把 40 步全部执行完才再次观察环境。** 实际系统可以使用滚动时域控制（Receding Horizon）提前更新下一段动作。

<a id="course-section-09"></a>

#### 2.4 Flow Matching 的直觉解释

GR00T 的生成式动作头可以在条件观测下构造一段动作块。这里最需要掌握的是：生成式**速度场不是机器人的关节速度**，动作块需要经接口映射给 System 0，并处理推理频率与执行频率。**条件 Flow Matching、连续性方程、ODE 和目标函数的数学推导统一见 [Flow Matching 专章](Flow_Matching_详细推导_精简版.md)**。

<a id="course-section-10"></a>

#### 2.5 VLA 输出可以如何表示？

| 动作空间 | 含义 | 适用情况 / 限制 |
|:---|:---|:---|
| Joint Action | 直接预测关节角或增量 | 接口直接；依赖具体机器人机构 |
| End-Effector Pose | 预测手部目标位姿 | 方便操作；需 IK / WBC 接口 |
| Whole-Body Pose | 预测全身姿态 | 表达力强；物理可执行性难保证 |
| Latent Action | 预测学得的运动潜变量 | 与预训练运控衔接；必须匹配解码器 |

**GR00T + SONIC 的关键选择是 Latent Action。** VLA 不必直接回归每个全身关节，而是学习 SONIC 所定义的 **Motion Token 接口**，再由 SONIC 生成全身运动。

<a id="course-section-11"></a>

#### 2.6 GR00T 的训练分为哪几步？

1. **预训练：** 用多机器人示教和人类视频学习视觉、语言及动作先验。N1.7 的公开介绍强调人类视频预训练和跨本体的相对末端动作表示；这些是通用 GR00T 能力，并不意味着所有本体都使用 SONIC latent action。[R3]
2. **任务微调：** 采集带有图像、语言、状态和动作标签的目标任务示教数据，使用监督式动作生成损失训练。
3. **部署评估：** 将新图像送入策略，不断生成与更新动作序列，记录任务成功率及失败原因。

训练数据可以抽象为：

$$
\mathcal D=\{(I_t,l,s_t,a_t)\}_{t=1}^{N}.
$$

在 SONIC 场景中，$a_t$ 可以是 Motion Token 与双手动作的组合，而不是原始的全身关节角。

数据采集、BC/ACT 和生成式动作块的训练目标集中见[模仿学习和VLA](Data_Imitation_Learning_ZH.md)，本章只保留 SONIC 接口与任务微调的区别。

**注意：** 模仿学习是这一官方工作流的主要 VLA 微调方式；VLA 后训练也可以研究在线强化学习，但它不是部署 SONIC 的必要前提。

---

<a id="course-section-12"></a>

### 3. System 0：SONIC 如何学习全身运动控制

<a id="course-section-13"></a>

#### 3.1 什么是全身运动控制（WBC）？

对固定机械臂而言，控制器主要保证末端执行器达到目标。对人形机器人而言，伸手时还要协调双腿、腰部、脚底接触以及全身重心；走路、爬行、弯腰、用脚踩踏板都要求身体各部分协同。

因此，**Whole-Body Control 不等于把所有关节 PID 放在一起**。它关心全身耦合动力学以及与环境的接触。

<a id="course-section-14"></a>

#### 3.2 先认识一条常见替代路线：下半身 RL + 上半身 IK

NVIDIA 在 GR00T N1.5/N1.6 中提供过 **Decoupled WBC**：下半身强化学习用于行走和平衡，上半身逆运动学（IK）用于双臂跟踪。[R4]

其优点是模块清楚、容易调试；局限是上肢动作与步态可能需要额外协调，尤其在大幅弯腰、单腿支撑抓取和脚部操作时。

SONIC 则把多样全身运动映射到**统一的强化学习跟踪策略**。严格地说，SONIC 是学习式的通用全身运动跟踪控制器，并不是传统基于 QP 的 WBC 求解器。

<a id="course-section-15"></a>

#### 3.3 SONIC 的核心任务：Motion Tracking

SONIC 的研究假设是：与其逐个设计“跑步策略”“蹲下策略”“爬行策略”，不如让同一个策略跟踪足够广泛的人体运动参考，逐渐学会通用的全身协调方式。[R1]

基本训练过程：

1. 收集人体动捕（Motion Capture）轨迹。
2. 对人体动作进行 **Retargeting**，转换为机器人的运动参考。
3. 在物理仿真中随机初始化机器人，要求策略跟踪参考运动。
4. 用 PPO 更新策略，使跟踪更准确、姿态更稳定、动作更平滑。
5. 加入动力学参数扰动和外力等 Domain Randomization，提高 Sim-to-Real 鲁棒性。

论文报告的规模约为 **700 小时动捕、超过一亿帧训练数据、最大约 4200 万参数、约 2.1 万 GPU 小时**。这些是论文的研究规模，不是复现一个可用控制器的最低门槛。[R1]

<a id="course-section-16"></a>

#### 3.4 SONIC 的网络：编码器 + Motion Token + 控制解码器

SONIC 将不同来源的动作命令转换为共同的运动潜空间：

- **Robot Encoder：** 接收机器人关节运动参考。
- **Human Encoder：** 接收人体姿态 / SMPL 运动参考。
- **Hybrid / Teleop Encoder：** 接收头部、双手等关键点及其他运动约束。

这些编码器的输出由 **FSQ（Finite Scalar Quantization，有限标量量化）** 转换成共享的 **Universal Motion Token**。随后控制解码器根据 token 和机器人本体状态生成关节目标。[R1–R2]

```mermaid
flowchart TD
    A[Robot Motion] --> D[Robot Encoder]
    B[Human / SMPL Motion] --> E[Human Encoder]
    C[Head + Hands / Teleop] --> F[Hybrid Encoder]
    D --> G[FSQ Shared Motion Tokens]
    E --> G
    F --> G
    G --> H[SONIC Control Decoder]
    I[IMU + q + dq] --> H
    H --> J[Whole-body Joint Targets]
```

**最重要的直觉：** 运动输入可以来自真人、VR、运动规划器或 VLA；只要它被编码为兼容的 Motion Token，就能调用同一个低层控制器。

<a id="course-section-17"></a>

#### 3.5 SONIC 如何从 token 得到关节控制？

可以把 SONIC 写成：

$$
\boxed{q_t^{\mathrm{target}}=\pi_{\mathrm{SONIC}}(s_t,z_t)}.
$$

- $s_t$：当前本体感觉状态（关节位置、关节速度、IMU 等）。
- $z_t$：期望运动对应的 Motion Token。
- $q_t^{\mathrm{target}}$：全身目标关节位置。

SONIC 在官方 Unitree G1 配置中控制 **29 个身体关节**。[R2]

随后底层伺服系统可以使用 PD 控制跟踪关节目标。若目标关节速度设为 0，一种简化表达为：

$$
\tau_t=K_p(q_t^{\mathrm{target}}-q_t)-K_d\dot q_t.
$$

这只是**关节控制的示意公式**，不是 SONIC 网络本身的训练目标；实际电机控制还有安全限幅、硬件增益、通信延迟等因素。

<a id="course-section-18"></a>

#### 3.6 SONIC 的强化学习训练：PPO + 跟踪奖励

SONIC 类全身运控策略采用运动跟踪奖励和强化学习优化，将高层运动指令转成可执行的低层动作。本节的重点是 tracking reference、奖励与控制接口；**PPO 数学推导见 [PPO 专章](PPO_完整推导与设计动机_中文.md)**，运控训练方案与 Sim-to-Real 问题见[运动控制 RL](Embodied_Motion_Control_RL_Tutorial_ZH.md)。

<a id="course-section-19"></a>

#### 3.7 SONIC 学到的是什么，又没有学到什么？

SONIC 学到的是：在特定机器人动力学约束下，对丰富运动参考进行全身协调跟踪。

SONIC **不会单凭语言自行完成目标识别、任务规划和物体检测**。这些任务仍需高层 VLA、运动生成器、规划器或遥操作人员提供目标。

---

<a id="course-section-20"></a>

### 4. 两个系统如何通过 Motion Token 连接

<a id="course-section-21"></a>

#### 4.1 最关键的接口公式

GR00T 生成运动 token 与手部控制量；SONIC 接收 token 并输出身体关节目标：

$$
\begin{aligned}
(z_t,h_t)&=\pi_{\mathrm{GR00T}}(I_t,l,s_t),\\
q_t^{\mathrm{target}}&=\pi_{\mathrm{SONIC}}(s_t,z_t).
\end{aligned}
$$

其中 $h_t$ 是由动作接口单独提供给双手的指令，**不要把 14 维手部动作误当成 SONIC 的 29 维身体关节输出**。

<a id="course-section-22"></a>

#### 4.2 官方实例中的准确维度

针对公开的 **Unitree G1 + SONIC + GR00T N1.7** 示例：[R4–R5]

$$
\underbrace{a_t^{\mathrm{VLA}}}_{78}
=\big[\underbrace{z_t}_{64},
\underbrace{h_t^{L}}_{7},
\underbrace{h_t^{R}}_{7}\big].
$$

| 项目 | 配置 / 含义 |
|:---|:---|
| Motion Token | 64 维全身运动潜表示 |
| 左手动作 | 7 维 |
| 右手动作 | 7 维 |
| 合计 VLA 输出 | 每步 78 维 |
| Action Horizon | 40 个动作步 |
| SONIC 身体关节 | 29 个关节目标 |

这里的 **64 维**是共享运动表示的向量维度，不是 64 个“走路、转身、蹲下”这样的固定技能标签；其潜变量由 SONIC 的量化编码器学习得到。

<a id="course-section-23"></a>

#### 4.3 两种控制频率如何配合？

官方 N1.7 工作流提供以下示例配置：[R4–R5]

| 模块 | 示例频率 | 对应时间 |
|:---|---:|:---|
| GR00T VLA 推理 | 2.5 Hz | 约每 400 ms 更新一次 Action Chunk |
| 动作发布 / SONIC | 50 Hz | 约每 20 ms 更新一次运动目标与关节动作 |
| Action Horizon | 40 步 | 按 50 Hz 计，预测窗口 0.8 s |
| 电机伺服 | 依硬件实现 | 可能比策略更高频，不应混同 |

注意 **0.8 s 是单次预测窗口，不是必须无反馈地执行 0.8 s**。例如每 0.4 s 更新一批新动作，上一批动作可被部分使用并由新动作接替。

**跨章节说明：** 如果要解决高延迟推理导致的块间停顿或轨迹跳跃，可以评估 [Real-Time Chunking（RTC）](Data_Imitation_Learning_ZH.md) 的异步推理与前缀条件生成；这是一种需要额外集成和验证的方案，不表示当前 GR00T/SONIC 官方示例默认使用 RTC。

```mermaid
flowchart TD
    A[Camera + Prompt] --> B[GR00T: 2.5 Hz]
    B --> C[40-step x 78-D Action Chunk]
    C --> D[Action Stream: 50 Hz]
    D --> E[SONIC: 50 Hz]
    F[Proprioception] --> E
    E --> G[29-D Body Joint Targets]
    G --> H[Robot Servo]
```

<a id="course-section-24"></a>

#### 4.4 为什么这种分层结构更容易泛化？

如果 VLA 直接预测全身关节角，那么它需要同时学会视觉条件动作、身体协调和动态平衡。Latent Action 接口将后两项中的许多能力交给已经预训练的 SONIC。

对于某些突然的外力或落脚误差，即使高层 token 没有变化，SONIC 仍可因 $s_t$ 改变而生成不同的关节目标。**但如果 VLA 给出了不可执行的目标，SONIC 不能保证一定挽救任务。**

<a id="course-section-25"></a>

#### 4.5 分层接口必须处理的工程细节

- **时间同步：** 图像、动作 chunk 和本体状态应有一致的时间戳。
- **关节顺序与单位：** 明确 rad / deg，左右手和 29 维关节映射。
- **模型版本匹配：** VLA 微调权重、SONIC checkpoint、编码器和观测配置必须相互兼容。
- **延迟与切换：** 新旧动作 chunk 切换时避免不连续；推理延迟过大时进入安全策略。
- **安全边界：** 实现急停、关节限位、失联保护、落地保护以及仿真先行测试。

---

<a id="course-section-26"></a>

### 5. 完整例子：走路、抓取、踩踏板、投放

<a id="course-section-27"></a>

#### 5.1 示例任务

**语言指令：** “走到桌边拿起易拉罐，走向垃圾桶，用脚踩开踏板，把易拉罐投进去。”

这是一项典型的 **Loco-Manipulation（移动操作）**：机器人既需要双手操作，也要移动、保持平衡并进行脚部接触。

<a id="course-section-28"></a>

#### 5.2 各模块分别做什么？

| 阶段 | GR00T / System 1 | SONIC / System 0 |
|:---|:---|:---|
| 找到易拉罐 | 根据视觉确定目标与接近方向 | 不负责识别物体 |
| 走向桌子 | 生成短时全身动作序列 | 跟踪步态、协调支撑 |
| 伸手抓取 | 预测手臂动作 | 协调躯干、双臂、双腿 |
| 走向垃圾桶 | 根据视觉持续更新动作 | 行走和平衡反馈 |
| 用脚踩踏板 | 给出相关脚部和身体动作意图 | 单腿支撑、姿态与接触协调 |
| 投入易拉罐 | 生成投放动作 | 稳定全身动作执行 |

SONIC 论文报告，该复杂的“易拉罐到垃圾桶”任务在 **10 次试验中成功 60%**；多类 VLA 移动操作任务的平均成功率约为 **75%**。这些结果展示了方案可行性，同时也表明其可靠性尚未达到不受约束的真实环境部署要求。[R1]

<a id="course-section-29"></a>

#### 5.3 一个容易混淆的边界

SONIC 可以稳定执行“把脚移动到某个动作参考所对应的位置”，却不会仅凭一句“踩踏板”就自行完成视觉定位并推断落脚目标。高层提供什么动作意图，依然十分重要。

---

<a id="course-section-30"></a>

### 6. 从零训练、采集数据与真机部署

<a id="course-section-31"></a>

#### 6.1 Step 1：获得可用的 System 0

**推荐优先复用官方 SONIC checkpoint**，在仿真与受控真机环境中验证，再决定是否从头训练。

若从头训练，核心路径是：

```text
人体动捕 / 机器人运动
       ↓ Retargeting + 数据筛选
机器人参考运动库
       ↓ Isaac Lab 并行仿真
PPO Motion Tracking + Auxiliary Loss
       ↓ 验证 / Sim2Sim / Sim2Real
SONIC Actor + Motion Encoder
```

官方公开了 SONIC 的训练指南、配置以及 BONES-SEED 相关数据处理流程。[R2] **注意：** BONES-SEED 等公开资源和论文所述 700 小时完整动捕数据不应视为完全相同的数据集。

建议先检查：直立稳定、行走/转身、弯腰和单腿支撑、外力恢复、动作切换是否连续，再进入 VLA 数据采集。

<a id="course-section-32"></a>

#### 6.2 Step 2：通过 SONIC 进行 VR 遥操作示教

人类操作员通过 VR / 动捕提供人体动作，SONIC Encoder 将其转换为 Motion Token；SONIC Controller 执行这些 token 驱动机器人。同步记录：

- 机器人相机图像（最好覆盖目标和手部接触区域）；
- 任务语言标签、时间戳、机器人状态；
- SONIC Motion Token（64 维）及双手动作（7+7 维）；
- 每一条示教的成败、复位与中断状态。

官方工作流支持导出 **LeRobot** 格式示教数据，并建议先采集足量成功轨迹，再进行清洗与任务微调。[R4]

<a id="course-section-33"></a>

#### 6.3 Step 3：微调 GR00T，让它输出 SONIC 动作

目标从原始关节角监督变为：

$$
(I_t,l,s_t)\longmapsto (z_t,h_t).
$$

以官方 N1.7 的任务流程为例，需要使用匹配的 embodiment tag：

```bash
# 官方仓库中的示例参数，需先安装 Isaac-GR00T 并准备数据
uv run python gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path /path/to/lerobot_dataset \
  --embodiment-tag UNITREE_G1_SONIC \
  --modality-config-path gr00t/configs/data/embodiment_configs.py \
  --num-gpus 4 \
  --output-dir /path/to/output
```

命令仅展示关键接口，具体其余训练参数、软件依赖和脚本路径，以当前官方文档和代码版本为准。[R4]

<a id="course-section-34"></a>

#### 6.4 Step 4：通过 PolicyServer + SONIC 部署

可以使用 GPU 计算机运行 GR00T PolicyServer；机器人侧读取相机、本体反馈，接收动作块并通过 SONIC 控制器执行。[R5]

```text
GPU 计算机：GR00T PolicyServer
     ↕ 视觉 / 状态 / Action Chunk
机器人计算单元：VLA Client + SONIC C++ 推理
     ↕ 高频本体感知、关节目标
电机伺服 + 人形机器人
```

真实部署时先做 **Sim2Sim**，再做低速、受限空间的真机验证。官方提供了 MuJoCo 仿真流程和 C++ 推理栈，不建议将首次运行直接放到无保护的真实环境。[R2, R5]

<a id="course-section-35"></a>

#### 6.5 Step 5：如何评价整体系统？

| 层次 | 建议评价指标 | 主要帮助定位的问题 |
|:---|:---|:---|
| VLA | Task Success Rate、泛化、动作生成延迟 | 是否理解并选择正确动作 |
| Motion Token | 重建误差、接口适配、动作平滑性 | 潜表示是否表达目标运动 |
| SONIC | Motion Tracking Success、关键点误差、跌倒率 | 动作是否被稳定执行 |
| 系统 | 端到端成功率、延迟、恢复能力、安全事件 | 模块交互与真实部署可靠性 |

**排查失败要分层：** 先看 VLA 是否生成正确运动，再看 token 是否能表达该运动，最后看 SONIC 是否稳健地执行。不能把所有任务失败都归咎于 VLA。

---

<a id="course-section-36"></a>

### 7. 研究方向与常见误区

<a id="course-section-37"></a>

#### 7.1 应该分别改进什么？

| 研究目标 | 优先改进模块 | 常用思路 |
|:---|:---|:---|
| 少示教、跨物体泛化 | System 1 | 数据增强、预训练、模仿微调 |
| 长时任务与视觉纠错 | System 1 | 反馈重规划、任务级后训练 |
| 更自然的全身动作 | System 0 | 大规模 Motion Tracking |
| 更好的抗扰 / Sim-to-Real | System 0 | PPO、Domain Randomization、系统辨识 |
| 脚手协同的复杂接触 | 两层与接口 | 接触丰富的数据、联合评价 |
| 更稳定的高低层衔接 | 接口与部署 | Token 设计、时序对齐、安全过滤 |

<a id="course-section-39"></a>

#### 7.3 五个常见误区

1. **“System 1 是语言规划器，System 0 才生成动作。”** 不完全正确。VLA 本身可以直接生成短时动作序列。
2. **“SONIC 能理解任务和识别物体。”** 不正确。SONIC 是运动控制模型，通常不负责高层视觉语义。
3. **“Motion Token 就是预定义的技能编号。”** 不正确。这里是学习得到的量化运动潜空间。
4. **“一个 40 步 Action Chunk 就是 0.8 秒开环控制。”** 不正确。窗口长度与实际执行长度可不同。
5. **“换一个 SONIC checkpoint，VLA 输出可以直接通用。”** 不能保证。编码器、潜空间和观测配置改变会造成接口不匹配。

---

<a id="course-section-40"></a>

### 8. 总结与参考资料

<a id="course-section-41"></a>

#### 8.1 最值得记住的三条结论

**第一，分工：** GR00T 将视觉和语言条件转换为机器人未来动作，SONIC 根据实时状态稳定地执行全身运动。

**第二，接口：** Motion Token 是连接高层智能和低层运动技能的桥梁。在已公开的 G1 + SONIC 配置中，它是 64 维；加上双手动作后，VLA 每步输出 78 维。

**第三，训练：** SONIC 主要依靠大规模 Motion Tracking + PPO 学习全身运动能力；GR00T 主要通过多模态预训练和任务示教微调学习高层动作生成。

可将整个系统概括为：

$$
\boxed{
(I_t,l,s_t)\xrightarrow{\;\mathrm{GR00T}\;}(z_t,h_t)
\xrightarrow[\,s_t\,]{\;\mathrm{SONIC}\;}q_t^{\mathrm{target}}
\xrightarrow{\;\mathrm{Servo}\;}\text{Robot}
}.
$$

<a id="course-section-42"></a>

#### 8.2 参考论文与官方资源

- **[R1] SONIC 论文与项目主页：** Luo et al., *SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control*, *Science Robotics* 11(117), 2026. [项目主页](https://nvlabs.github.io/GEAR-SONIC/) · [arXiv](https://arxiv.org/abs/2511.07820) · [DOI](https://doi.org/10.1126/scirobotics.aed4592)
- **[R2] SONIC 官方文档与训练指南：** [GR00T-WholeBodyControl 文档](https://nvlabs.github.io/GR00T-WholeBodyControl/) · [Training Guide](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/training.html)
- **[R3] GR00T N1.7 官方仓库：** [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- **[R4] GR00T + SONIC 官方 VLA 工作流：** [VLA Workflow: Collect, Fine-tune, Deploy](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_workflow.html)
- **[R5] SONIC VLA 推理与部署：** [VLA Inference Guide](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_inference.html)
- **[R6] WBC 代码库：** [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)

*整理日期：2026 年 10 月 16 日。本文的尺寸、频率与模型版本针对上述公开实现，不代表所有人形机器人系统的统一标准。*

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-995c6138 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 0 第一章 VLA基础介绍

具身智能视觉语言动作VLA
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 VLA模型概述
2 VLA的数据基础1--仿真环境
3 VLA的数据基础2--真实数据集
4 VLA的评测指标与部署相关

VLA模型概
述
01

VLA模型概述
具身智能之心
www.zdjszx.com
传统感知智能系统 感知决策一体化具身智能系统
将 通用人工智能从数字世界拓展到物理世界
传统机器人决策系统背景
V+L
A
VLA

VLA模型概述
具身智能之心
www.zdjszx.com
工业
进展
银河通用
宇树 傅立叶
在工业界上已经出现了大量的机
器人初创公司,收获了大量的融
资,将当前的VLA技术应用到商业
落地场景里面

VLA模型概述
具身智能之心
www.zdjszx.com
学术
进展
在学术上已经应用于机械臂、
四足机器人和人形机器人等
多种平台

VLA模型概述
具身智能之心
www.zdjszx.com
Ma, Y., Song, Z., Zhuang, Y., Hao, J., & King, I. (2024). A Survey on Vision-Language-Action Models for
Embodied AI. ArXiv, abs/2405.14093.
VLA是具身智能领域的新范式,从给定的语言指令和视觉信号,直接生成出机器人可执行的动作。
定义

VLA模型概述
具身智能之心
www.zdjszx.com
整体
流程

VLA模型概述
具身智能之心
www.zdjszx.com
Ma, Y., Song, Z., Zhuang, Y., Hao, J., & King, I. (2024). A Survey on Vision-Language-Action Models for
Embodied AI. ArXiv, abs/2405.14093.
得益于当前的视觉语言模型和动作模型的快速发展,为VLA模型的构建提供了很好的技术基础
主体
要素
V
L
A

VLA模型概述
具身智能之心
www.zdjszx.com
要素
V
基础视觉框架 大规模视觉基座模型
多模态大模型

VLA模型概述
具身智能之心
www.zdjszx.com
要素
L
大模型技术持续发展

VLA模型概述
具身智能之心
www.zdjszx.com
要素
A
Diffusion Policy
ACT
Visualmotor policy的基石工作提供了基础

VLA模型概述
具身智能之心
www.zdjszx.com
Ma, Y., Song, Z., Zhuang, Y., Hao, J., & King, I. (2024). A Survey on Vision-Language-Action Models for
Embodied AI. ArXiv, abs/2405.14093.
进而形成了当前的两类通用VLA方案:
工业界常用的分层方案 和 学术界的端到端方案
现有
方案
工业方案(Figure等)
学术方案(Deepmind等)

VLA模型概述
具身智能之心
www.zdjszx.com
进而形成了当前的两类通用VLA方案:
工业界常用的分层方案 和 学术界的端到端方案
工业
方案
工业分层方案(Figure)
感知决策独立训练,
分层调用
感知没有赋能决策端的训练
过程,
最终的决策只能是技能库中
已有的动作的组合

VLA模型概述
具身智能之心
www.zdjszx.com
Padalkar, Abhishek et al. “Open X-Embodiment: Robotic Learning Datasets and RT-X Models.” ArXiv
abs/2310.08864 (2023).
进而形成了当前的两类通用VLA方案:
工业界常用的分层方案 和 学术界的端到端方案
学术
方案
学术端到端方案(Deepmind)
感知决策端到端训练,
一步生成
我们希望能够利用V和L的
充分研究基础,去赋能A的
生成。因而在本课程我们
主要关注这类方案

VLA模型概述
具身智能之心
www.zdjszx.com
分类
1. 隐式端到端VLA 2. 显式端到端VLA

VLA模型概述
具身智能之心
www.zdjszx.com
分类
3. 分层端到端VLA
4. 其他特定需求的端到端VLA

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
适用
构型
RoboCasa
GR-Scenes
全构型
机械臂
habitat isacgym
轮式/足式

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
Zhou, Hongkuan et al. “Bridging Language and Action: A Survey of Language-
Conditioned Robot Manipulation.” (2023).

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
仿真
环境
Ma, Y., Song, Z., Zhuang, Y., Hao, J., & King, I. (2024). A Survey on Vision-
Language-Action Models for Embodied AI. ArXiv, abs/2405.14093.

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
PyBullet 基于著名的开源物理引擎 bullet 开发,
封装成了 Python 的一个模块,用于机器人仿真
和学习。
PyBullet 支持加载 URDF、SDF、MJCF 等多种机
器人描述文件,并提供正/逆向运动学、正/逆
向动力学、碰撞检测、射线相交查询等功能。
除此之外,还提供了不少机器人的例程和实用
的调试工具(滑动条、按钮、文本)等。
仿真环境

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
Mujoco 是旨在促进机器人、生物力学、图形和
动画等需要快速准确模拟领域研究和开发的物
理引擎,常来作为连续空间强化学习算法的基
准测试环境。它是一系列环境的集合(共有 20
个子环境),常用的子环境有 Ant, Half Cheetah,
Hopper, Huanmoid, Walker2D等等,下图所示为
其中 Hopper 游戏。
仿真环境

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
CoppeliaSim(原V-REP)是一款强大的3D机器人
仿真软件,它为用户提供了一个直观的图形化
界面来设计、测试和优化机器人行为。
COLOSSEUM
仿真环境

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
SAPIEN是一款先进的物理模拟器,支持强化学习
和机器人技术,提供了纯Python接口。它能够模
拟机器人、刚体及关节对象,并支持多种视觉
效果如深度图、法线图等。
Maniskill系列
Robotwin系列
仿真环境

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
Isaac Sim/Gym 是 NVIDIA Omniverse 平台的分布
式模拟器,提供了针对机器人模拟的强大功能
,并与现有的 ROS 和 ROS2 兼容,能够通过
ROS/ROS2 进行与仿真相关的操作。
仿真环境

VLA的数据基础2--真实数据集
具身智能之心
www.zdjszx.com
数据
构成
Open X-Embodiment
RH-20T

VLA的数据基础2--真实数据集
具身智能之心
www.zdjszx.com
数据
量级
Open X-Embodiment
RH-20T

VLA的数据基础2--真实数据集
具身智能之心
www.zdjszx.com
数据
处理
Open X-Embodiment
RDT
参考RDT,HPT,Octo的工作即可
https://github.com/thu-ml/RoboticsDiffusionTransformer
https://github.com/liruiw/HPT
https://github.com/octo-models/octo
Octo

VLA的数据基础2--真实数据集
具身智能之心
www.zdjszx.com
数据
处理
RH20T
利用好RH20T的API
https://github.com/rh20t/rh20t_api

VLA的评测指标与部署相关
具身智能之心
www.zdjszx.com
测评
指标
SR
不同于传统CV任务,VLA的核心指标只有成功率success rate(SR)
以下四个方面,基本上概括了SR考量的不同维度

VLA的评测指标与部署相关
具身智能之心
www.zdjszx.com
测评
指标
SR
不同于传统CV任务,VLA的核心指标只有成功率success rate(SR)
但是考虑到对于任务的不同需求,进而又产生了一些新的指标
Avg.Len
长时任务中
平均执行
轨迹长度

VLA的评测指标与部署相关
具身智能之心
www.zdjszx.com
测评
指标
SR
不同于传统CV任务,VLA的核心指标只有成功率success rate(SR)
但是考虑到对于任务的不同需求,进而又产生了一些新的指标
PSNR/FVD
显式VLA中
对于Goal
生成质量
的指标

VLA的评测指标与部署相关
具身智能之心
www.zdjszx.com
测评
指标
SR
不同于传统CV任务,VLA的核心指标只有成功率success rate(SR)
但是考虑到对于任务的不同需求,进而又产生了一些新的指标
Inference
Time
执行时间/
频率

VLA评测指标与部署相关
具身智能之心
www.zdjszx.com
部署
相关
遥操作数据采集
pre-train模型微调
机器设备的准备
(相机,控制系统)

学后收货
具身智能之心
www.zdjszx.com
• 能够掌握VLA模型的基本原理和实际应用;
• 能够理解如何将视觉、语言和行动结合,以提升机器人系统的智能化水平;
• 获得实用的技能,包括模型训练、数据处理和多任务学习的基本方法;
• 无论是工程落地还是科学研究都能有所收获;
• 学习课程后,达到1-2年左右VLA从业经验;

适合人群
具身智能之心
www.zdjszx.com
• VLA领域的从业人员,需要进一步进阶提升;
• 从事具身智能研究的本科、硕士、博士生;
• 希望从传统计算机视觉(CV)或自动驾驶领域转行进入具身智能的专业人士;
• 对具身智能领域感兴趣的其他人员;

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-a2535fe3 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 1&2.2

第二章 隐式端到端VLA

端到端VLA的分类
Openvla
Pi 0
Octo RDT
市面上有这么多VLA
没有一个系统的分类
初学者的难题

端到端VLA的分类
市面上有这么多VLA
没有一个系统的分类
初学者的难题
抛弃掉一切模型架构上的差异,我们从模型功能上进行分类
???1. 黑盒
2. 可解释
明确生成了未来机械臂如何运动的图像

端到端VLA的分类
市面上有这么多VLA
没有一个系统的分类
初学者的难题
抛弃掉一切模型架构上的差异,我们从模型功能上进行分类
???1.
2.
明确生成了未来机械臂如何运动的图像
???
显式
隐式
3.      至于分层端到端后面再给大家讲,防止引发混淆

2.1 隐式端到端VLA基础模块介绍
• 2.1.1 视觉特征提取模块
• 2.1.2 视觉语言的联合特征学习
• 2.1.3 视觉语言动作的联合训练
V
V+L
V+L+A

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
通常情况
Diffusion Policy的选择
ACT的选择
在没有特殊需求的情况下,ResNet-18就足够满足需求了

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
预训练模型
VC-1
R3M
Voltron
Theia [CORL24]

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
预训练模型
ResNets-18
Voltron & Perceiver

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
预训练模型
ResNets-18
Voltron & Perceiver
提一嘴Perceiver
核心:使用交叉注意力的
方式将token减少

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
预训练模型
ResNets-18
Voltron & Perceiver
ResNets-18的输
出是1维向量
Voltron等模型输
出都是Ntoken,
即N个向量
因此往往需要利
用下采样的方式
去减少token,
Perceiver结构是
最常见的一种

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
追求速度
RT-1严选
处理多帧

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
为了用大模型
CLIP SigLIP

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 特征提取器的选择
为了和文本好对齐

2.1.1 视觉特征提取模块 (V)
对于机器人任务
一般怎么编码视觉信息?
1. 通常情况: ResNet-18
2. 预训练模型: R3M, VC-1, Voltron, Theia
3. 追求速度: Efficienet
4. 为了和文本好对齐: CLIP
5. 为了用大模型: CLIP, SigLIP
1. 特征提取器的选择

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
1. 小模型的选择
FiLM
FiLM层:特征线性调制层

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
1. 小模型的选择
FiLM
FiLM层:特征线性调制层
核心:用网络学一个仿射变换

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
1. 小模型的选择
FiLM
语言向量作为输入,学习放射变化的参数,自适
应调整视觉特征哪一块部分和文本是对应的

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
1. 小模型的选择
依旧可以用Perceiver结构
GNFactor
核心还是利用交叉注意力机制+
Learnable query features

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
1. 小模型的选择
依旧可以用Perceiver结构 Manigaussian
核心还是利用交叉注意力机制+
Learnable query features

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
2. 大模型的选择
MLLM基座
MLLM模型的
视觉语言能力
本来就具备
? 但是哪个大
模型好用呢

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
2. 大模型的选择
MLLM基座
MLLM模型的
视觉语言能力
本来就具备
? 但是哪个大
模型好用呢
https://arxiv.org/pdf/2412.14058
Paligemma!!!!!
值得一提的是,Pi0的基座模型也是这个

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
2. 大模型的选择
MLLM基座
MLLM模型的
视觉语言能力
本来就具备
? 但是哪个大
模型好用呢
https://arxiv.org/pdf/2412.14058
Paligemma!!!!!
值得一提的是,Pi0的基座模型也是这个
得益于Gemma的效果,且模型量级更小

2.1.2 视觉语言的联合特征学习 (V+L)
对于机器人任务
如何处理同时处理
视觉和文本信息呢?
1. 小模型的选择:FiLM, Perceiver
2. 大模型的选择:  Paligemma

2.1.3 视觉语言动作的联合训练 (V+L+A)
对于机器人任务
如何得到
VL--A的映射呢?
找到V中对action 有用
的区域
这就是 端到端VLA要做的事情,不过可以给大家一个直观的感受
https://arxiv.org/pdf/2312.12444
WHAT MAKES PRE-TRAINED VISUAL
REPRESENTATIONS SUCCESSFUL FOR ROBUST
MANIPULATION?

2.2 隐式端到端VLA的方案分类
• 2.2.1 模型大小:大模型/小模型VLA
• 2.2.2 架构差异:Transformer-based/Diffusion-based
• 2.2.3 新的工作:架构思路逐渐趋同

2.2.1 大模型/小模型VLA
为什么要根据
模型大小去区分?
泛化性和通用性有差距
1B 以上 1B 以下
OpenVLA/RT-2
Pi0
RDT
Octo
MDT
Roboflamnigo
RT-1

2.2.2 Transformer-based/Diffusion-based&Flow-based
为什么要根据
模型架构去区分?
架构的优化机制不同
Transformer-based Diffusion-based&Flow-based
OpenVLA/RT-2
RDT
Octo
MDT
Roboflamnigo
RT-1
Pi0

2.2.3 新的工作:架构思路逐渐趋同
为什么要根据
模型架构去区分?
架构的优化机制不同
但是目前的趋势是架构
逐渐趋同
CogACT
Pi0

2.2.3 新的工作:架构思路逐渐趋同
为什么要根据
模型架构去区分?
架构的优化机制不同
但是目前的趋势是架构
逐渐趋同
Diff-VLA
https://diffusion-vla.github.io/

2.2.3 新的工作:架构思路逐渐趋同
为什么要根据
模型架构去区分?
架构的优化机制不同
但是目前的趋势是架构
逐渐趋同
https://arxiv.org/pdf/2412.14803
VPP

2.2.3 新的工作:架构思路逐渐趋同
为什么要根据
模型架构去区分?
架构的优化机制不同
但是目前的趋势是架构
逐渐趋同
Moto
https://chenyi99.github.io/moto/

2.2.3 新的工作:架构思路逐渐趋同
为什么要根据
模型架构去区分?
架构的优化机制不同
但是目前的趋势是架构
逐渐趋同
https://chenyi99.github.io/moto/
提特征 + policy head (yyds!)

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-b0c38648 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 3

2.3 RT-1算法详解
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

RT-1的背景
具身智能之心
www.zdjszx.com
在VLA之前,大家一般只关注 policy [注意没有s]
Motivati
on

RT-1的背景
具身智能之心
www.zdjszx.com
即使多任务的学习其实也只是觉得,表征统一就行,
每个任务就用一个各自的Policy head 就行了
Motivati
on

RT-1的背景
具身智能之心
www.zdjszx.com
这种搞法的背景是什么呢?
Parameter-Efficient Finetuning (PEFT)
Motivati
on

RT-1的背景
具身智能之心
www.zdjszx.com
核心是什么呢?
不想管 下游head   !!!!!!!!!!!!
Motivati
on

RT-1的背景
具身智能之心
www.zdjszx.com
在VLA之前,大家一般只关注 policy [注意没有s]
policy 在大家看来,不需要通用,一个任务一个head 就行
Motivati
on

RT-1的背景
具身智能之心
www.zdjszx.com
其实也是和文本模态的发展有关联
一直到22年,CLIP和文本结合的工作还在各大小领域发顶会
Motivati
on

RT-1的背景
具身智能之心
www.zdjszx.com
可是,机器人任务这么多, 每个任务训练一个policy 太过cost
且泛化性其实很差
Motivati
on
能不能训练一个policys呢?
这就是VLA的一切来源

RT-1的背景
具身智能之心
www.zdjszx.com
Motivati
on
另外一个问题,数据太少了
(和Vision,Language相比)
❌

RT-1的背景
具身智能之心
www.zdjszx.com
Motivation
1. 先前的工作只是关注 policy, 而不是 policys
2. 先前的工作没有能够支撑训练policys的数据
❌

RT-1的背景
具身智能之心
www.zdjszx.com
Motivation
1. 先前的工作只是关注 policy, 而不是 policys
2. 先前的工作没有能够支撑训练policys的数据
❌
训练一个能够完成多任务的policys
花钱采数据!

主体结构02

RT-1的主体结构
具身智能之心
www.zdjszx.com
问题
定义
the policy π is presented with a language instruction        and an initial image observation
=

RT-1的主体结构
具身智能之心
www.zdjszx.com
关键词
三个关键词:
1. FiLM
2. TokenLearner
3. Transformer
感知
压缩
动作生成

RT-1的主体结构:感知
具身智能之心
www.zdjszx.com
背景
语言指令被编码为一个512维度的向量
每一帧图像挨个过一个 EfficientNet-B3,
最后一层

RT-1的主体结构:感知
具身智能之心
www.zdjszx.com
FiLM
FiLM层:特征线性调制层
核心:用网络学一个仿射变换

RT-1的主体结构:感知
具身智能之心
www.zdjszx.com
V+L
每一帧图像挨个过一个 EfficientNet-B3,
每一层输出一个 feature map
��
�=  f (��)
�=h(��)
𝐹𝑖(��,��)= (1+�)��+�
公式略有不同

RT-1的主体结构:感知
具身智能之心
www.zdjszx.com
V+L
每一帧图像挨个过一个 EfficientNet-B3,
每一层输出一个 feature map
��
�=  f (��)
�=h(��)
𝐹𝑖(��,��)= (1+�)��+�
公式略有不同

RT-1的主体结构:压缩
具身智能之心
www.zdjszx.com
压缩

RT-1的主体结构:压缩
具身智能之心
www.zdjszx.com
压缩

RT-1的主体结构:压缩
具身智能之心
www.zdjszx.com
压缩
每一帧输出为 [8, 512]
6帧就是 [48, 512 ]

RT-1的主体结构:动作生成
具身智能之心
www.zdjszx.com
Decoder-
only
动作本身是离散的
怎么去当作token呢?

RT-1的主体结构:动作生成
具身智能之心
www.zdjszx.com
Decoder-
only
动作本身是离散的
怎么去当作token呢?
x = 0.9      x最小值: 0.1  x最大值:1.3
token过程: (x -  x最小值)/(x最大值 - x最小值)= 0.666667
假设整个动作空间为 256, 则 256* 0.66667= 170.667 ~= 171

RT-1的主体结构:动作生成
具身智能之心
www.zdjszx.com
Decoder-
only
动作本身是离散的
怎么去当作token呢?
action=171     x最小值: 0.1  x最大值:1.3; 假设整个动作空间为 256
detoken过程: 171/256 *(x最大值 - x最小值)+ 最小值 = 0.9015925

RT-1的主体结构:动作生成
具身智能之心
www.zdjszx.com
Decoder-
only
Softargmax
其实很多工作里面已经有这种做法的影子,不过一般做法都是离散变连续

RT-1的主体结构:动作生成
具身智能之心
www.zdjszx.com
Decoder-
only
Softargmax
其实很多工作里面已经有这种做法的影子,不过一般做法都是离散变连续

损失函数03

RT-1的损失函数
具身智能之心
www.zdjszx.com
CE loss

RT-1的损失函数
具身智能之心
www.zdjszx.com
CE loss

RT-1的损失函数
具身智能之心
www.zdjszx.com
CE loss

性能对比04

RT-1的性能对比
具身智能之心
www.zdjszx.com
泛化性;
异构data;
长时任务;
数据质量和多样性;
自己采集的数据

RT-1的性能对比:泛化性
具身智能之心
www.zdjszx.com
1. Overall performance across seen tasks
2. generalization to unseen tasks
3. robustness to distractors and backgrounds.

RT-1的性能对比:泛化性
具身智能之心
www.zdjszx.com
对于泛化性的定义非常清晰,后续对大家写文章很重要

RT-1的性能对比:异构data
具身智能之心
www.zdjszx.com
仿真+真实 没有用;真实对仿真有帮助

RT-1的性能对比:异构data
具身智能之心
www.zdjszx.com
跨构型的有效性

RT-1的性能对比:长时任务
具身智能之心
www.zdjszx.com
执行时间更长,意味着执行的任务更多了

RT-1的性能对比:数据数量&多样性
具身智能之心
www.zdjszx.com
数量越多,多样性越多,效果越好

RT-1的性能对比:数据质量&多样性
具身智能之心
www.zdjszx.com
执行时间更长,意味着执行的任务更多了

RT-1的性能对比:定性分析
具身智能之心
www.zdjszx.com

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-81fa3850 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 4

2.4 Roboflamnigo算法详解
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

Roboflamnigo的背景
具身智能之心
www.zdjszx.com
Motivati
on

Roboflamnigo的背景
具身智能之心
www.zdjszx.com
Motivati
on
只训练policy;
且vision encoder
一般都用机器人预训练模型
方式1

Roboflamnigo的背景
具身智能之心
www.zdjszx.com
Motivati
on
唯一不同点:
文本指令是大模型拆解出来的
方式2

Roboflamnigo的背景
具身智能之心
www.zdjszx.com
Motivati
on
RT-2 的方式: 机器人、视觉的数据一起训练
方式3

Roboflamnigo的背景
具身智能之心
www.zdjszx.com
Motivati
on
和方式3 有什么区别吗????
We seek a straightforward way of making use of existing
vision-language models (VLMs) with simple fine-tuning on
robotics data

主体结构02

Roboflamnigo的主体结构
具身智能之心
www.zdjszx.com
问题
定义

Roboflamnigo的主体结构
具身智能之心
www.zdjszx.com
关键词
三个关键词:
1. Resampler
2. Cross-attention
3. LSTM
压缩
感知
动作生成

Roboflamnigo的主体结构:压缩
具身智能之心
www.zdjszx.com
Open
flamnigo

Roboflamnigo的主体结构:压缩
具身智能之心
www.zdjszx.com
Open
flamnigo

Roboflamnigo的主体结构
具身智能之心
www.zdjszx.com
Robo
flamnig
o

Roboflamnigo的主体结构:感知
具身智能之心
www.zdjszx.com
Open
flamnigo

Roboflamnigo的主体结构:感知
具身智能之心
www.zdjszx.com
Robo
flamnigo

Roboflamnigo的主体结构:动作生成
具身智能之心
www.zdjszx.com
Open
flamnigo

损失函数03

Roboflamnigo的损失函数
具身智能之心
www.zdjszx.com
CE loss
+
MSE loss
pose 连续, gripper 离散
且这些action在算loss前就已经归一化到(-1,1)

性能对比04

Roboflamnigo的性能对比
具身智能之心
www.zdjszx.com
有效性
泛化性
消融实验
CALVIN

Roboflamnigo的性能对比:有效性
具身智能之心
www.zdjszx.com

Roboflamnigo的性能对比:泛化性
具身智能之心
www.zdjszx.com

Roboflamnigo的性能对比:消融实验
具身智能之心
www.zdjszx.com
是否和
VQA数据
联合训练?

RT-1的性能对比:定性分析
具身智能之心
www.zdjszx.com

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-8b354ee3 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 5 RT-2&OpenVLA算法详解

2.5 RT-2/OpenVLA算法详解
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

RT-2/OpenVLA的背景
具身智能之心
www.zdjszx.com
Motivati
on
RT-2的base基座大模型 OpenVLA的base基座大模型
闭源 开源
VLM模型的进展

RT-2/OpenVLA的背景
具身智能之心
www.zdjszx.com
Motivati
on
VLA小模型不足以满足泛化性的要求

RT-2/OpenVLA的背景
具身智能之心
www.zdjszx.com
Motivati
on
开创者
第一个开源的,
但是实现方式和RT-2不一样
第一个
实现方式和RT-2一样的开源

主体结构02

RT2的主体结构
具身智能之心
www.zdjszx.com
问题
定义
给定问题(Language),观测(Observation),生成最后能够让
机器人可执行的动作(Action)

RT2的主体结构
具身智能之心
www.zdjszx.com
问题
定义
给定问题(Language),观测(Observation),生成最后能够让
机器人可执行的动作(Action)
Q1 关于动作:
A1 机械臂的末端点
(End of Effect)
xyz移动和
rpy旋转
Q2 为什么只到末端点
就可以了呢?
A2 机械臂的控制算法已经
很成熟

RT2的主体结构
具身智能之心
www.zdjszx.com
问题
定义
给定问题(Language),观测(Observation),生成最后能够让
机器人可执行的动作(Action)
Q3 大模型怎么就能生成
Action了呢:
A3 本质上是通过在
机器人数据集上
训练
改变了词表的分布

RT2的主体结构
具身智能之心
www.zdjszx.com
在机器人
数据集上
训练
改变了词
表的分布
1. LLM在做什么事情?
Next token prediction!
1.1 搞清楚 tokenlizer
分词
tokenlizer
词表总长度
特征维度4096
101
4096
lm_head
词表总长度
Softmax+ 取概率最大
值的那个index

RT2的主体结构
具身智能之心
www.zdjszx.com
在机器人
数据集上
训练
改变了词
表的分布
1. RT-2在做什么事情?
举其中一个词表为例
1.1 PALI-X
词表总长度
特征维度4096
101
PALI-X的词表里面就有0-999的数字,
因此,RT-2直接将
数字额外得添加了一层机器人动作的
语义
word embedding 在这个过程中需要更新

RT2的主体结构
具身智能之心
www.zdjszx.com
在机器人
数据集上
训练
改变了词
表的分布
1. RT-2在做什么事情?
举其中一个词表为例
1.2 PALI-E
词表总长度
特征维度4096
101
PALM-E的词表里面就有0-9的数字,
因此,RT-2直接将
使用频率最少的字符额外得添加了一
层机器人动作的语义
word embedding 在这个过程中需要更新

RT2的主体结构
具身智能之心
www.zdjszx.com
如何
改变了词
表的分布
2. 参考VQA的设计思路
tokenlizer tokenlizer tokenlizer
Casual Attention
+ Cross Entropy

RT2的主体结构
具身智能之心
www.zdjszx.com
如何
改变了词
表的分布
3. 终止条件的设定

RT2的主体结构
具身智能之心
www.zdjszx.com
如何
改变了词
表的分布
4. 输出的限制
训练阶段
测试阶段
让过了softmax之后,除了0-255那几维
以外的部分,概率数值很低

RT2的主体结构
具身智能之心
www.zdjszx.com
如何
改变了词
表的分布
4. Co-finetuing
技术细节: 在dataloder的实现过程中,保证不同数据集
来源的采样比例是近似1:1就行

OpenVLA的主体结构
具身智能之心
www.zdjszx.com
Open-VLA
有什么不
同呢?
1. 语言基座和视觉基座模型不一样

OpenVLA的主体结构
具身智能之心
www.zdjszx.com
Open-VLA
有什么不
同呢?
2. 训练数据不太一样

OpenVLA的主体结构
具身智能之心
www.zdjszx.com
Open-VLA
有什么不
同呢?
3. tokenlizer的方式略有不同
通过这种方式去避免 action tokenlizer 划分时候的由于某个过大
的数值,导致整个token的分布不均匀

损失函数03

RT2的损失函数
具身智能之心
www.zdjszx.com
如何
改变了词
表的分布
2. 参考VQA的设计思路
tokenlizer tokenlizer tokenlizer
Casual Attention
+ Cross Entropy

性能对比04

RT-2的性能对比
具身智能之心
www.zdjszx.com
Baseline的选取
VC-1,R3M的
设计
都是和RT-1一致的

RT-2的性能对比
具身智能之心
www.zdjszx.com
实验场景
谷歌自己的
真机场景

RT-2的性能对比
具身智能之心
www.zdjszx.com
实验场景
谷歌自己的
真机场景
Language Table
虚拟场景

RT-2的性能对比
具身智能之心
www.zdjszx.com
细节:

RT-2的性能对比
具身智能之心
www.zdjszx.com
泛化:

RT-2的性能对比
具身智能之心
www.zdjszx.com
CoT能力:
也为下面的RT-H 做了个铺垫
RT-H: Action Hierarchies Using Language

Open-VLA的性能对比
具身智能之心
www.zdjszx.com
CoT能力:

Open-VLA的性能对比
具身智能之心
www.zdjszx.com
Bridge Data
和Google Robot:

Open-VLA的性能对比
具身智能之心
www.zdjszx.com
其他构型
上:

Open-VLA的性能对比
具身智能之心
www.zdjszx.com
训练方案:

Open-VLA的性能对比
具身智能之心
www.zdjszx.com
测试方案:

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-840dd7ff -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 6 MDT算法详解

2.6 MDT算法详解
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

MDT的背景
具身智能之心
www.zdjszx.com
Motivati
on
VLA 工作中目前来讲最有意思的一篇工作,关注的是这样一个问题:
什么叫少量语言标注呢?这就需要回到CALVIN这个数据集的构建过程

MDT的背景
具身智能之心
www.zdjszx.com
Motivati
on
什么叫少量语言标注呢?这就需要回到CALVIN这个数据集的构建过程
只有1%的数据有语言标注通过VR头显的方式采集数据

MDT的背景
具身智能之心
www.zdjszx.com
Motivati
on
只有1%的数据有语言标注
意味着只有 1% 的数据被用来训练 VLA 的模型了
如何使用剩下的99%Play data?

主体结构02

MDT的主体结构
具身智能之心
www.zdjszx.com
问题
定义
把VLA 中的L重新定义为了Goal

MDT的主体结构
具身智能之心
www.zdjszx.com
为什么
也要这
么做?
在语言标注很少的情况下,
换了一个处理问题的思路
1. 把所有的语言换成Goal图片
[假设1] 语言指令本身也是Goal的一个
表示,因此,选择未来的图片作为Goal
没有问题
2. 对于有语言标注的数据,额外引入
了一个文本指令和goal 图片的对齐loss,
由于文本和 goal 图片都可以过一个clip,
因此对齐就相对比较容易
问题的核心其实就是右边的两句话,在理解右边的话的基础上,我们继续模型的细节

MDT的主体结构
具身智能之心
www.zdjszx.com
编码器
不知道大家是否熟悉
绿色的部分
2.1&2.2的时候就
已经和大家讲过
这里的操作了
红色部分
为了方便对齐,
只用了CLIP的encoder
ResNet
Voltron & Perceiver

MDT的主体结构
具身智能之心
www.zdjszx.com
编码器
Voltron

MDT的主体结构
具身智能之心
www.zdjszx.com
Multimodal
Encoder
这个玩意儿是为了干啥列?

MDT的主体结构
具身智能之心
www.zdjszx.com
Multimodal
Encoder
1. 额外引入一个decoder,
2. 预测未来三帧的重建误差

MDT的主体结构
具身智能之心
www.zdjszx.com
Multimodal
Encoder
这个玩意儿是为了干啥列?

MDT的主体结构
具身智能之心
www.zdjszx.com
Multimodal
Encoder
用了对比学习的损失

MDT的主体结构
具身智能之心
www.zdjszx.com
Multimodal
Encoder
用了对比学习的损失

MDT的主体结构
具身智能之心
www.zdjszx.com
GPT
Diffusion
Policy
Goal + State Action noise
AdaLN block

MDT的主体结构
具身智能之心
www.zdjszx.com
GPT
Diffusion
Policy
AdaLN block
Scaling Diffusion Policy in Transformer to 1 Billion Parameters for Robotic Manipulation

损失函数03

MDT的损失函数
具身智能之心
www.zdjszx.com

性能对比04

MDT的性能对比
具身智能之心
www.zdjszx.com
实验环境

MDT的性能对比
具身智能之心
www.zdjszx.com
LIBERO

MDT的性能对比
具身智能之心
www.zdjszx.com
CALVIN

MDT的性能对比
具身智能之心
www.zdjszx.com
Real World

MDT的未来改进1:
具身智能之心
www.zdjszx.com
对齐是有问题的,会存在不同的语言
指令的Goal是一致的

MDT的未来改进2:
具身智能之心
www.zdjszx.com
在ABC-D的任务上的剧烈性能下降,虽然MDT这种做法非常有价值,但是如何把这种价值
的泛化性做上去也是一个很值得关注的点

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-3a7b494b -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 7 RDT算法详解

2.7 RDT算法详解
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

RDT的背景
具身智能之心
www.zdjszx.com
Motivati
on
1.  双臂机械臂的action的多峰

RDT的背景
具身智能之心
www.zdjszx.com
Motivati
on
2.  大数据集里面没有双臂的数据

RDT的背景
具身智能之心
www.zdjszx.com
Motivati
on
3.  异构的工作开始走向舞台
Scaling Proprioceptive-Visual Learning with Heterogeneous
Pre-trained Transformers
One Policy to Run Them All: an End-to-end Learning
Approach to Multi-Embodiment Locomotion

主体结构02

RDT的主体结构
具身智能之心
www.zdjszx.com
问题
定义

RDT的主体结构
具身智能之心
www.zdjszx.com
问题
定义
Data
Scarcity

RDT的主体结构
具身智能之心
www.zdjszx.com
问题
定义

RDT的主体结构
具身智能之心
www.zdjszx.com
Input

RDT的主体结构
具身智能之心
www.zdjszx.com
Input

RDT的主体结构
具身智能之心
www.zdjszx.com
Archite
ctur

RDT的主体结构
具身智能之心
www.zdjszx.com
Archite
ctur
QKNorm

RDT的主体结构
具身智能之心
www.zdjszx.com
Archite
ctur
RMSNorm
LayerNorm 改变信号的幅度信息
这种对幅度的改变破坏了时序中关键的趋势信息
RDT是绝对值位控

RDT的主体结构
具身智能之心
www.zdjszx.com
Archite
ctur
MLP 而不是单一线性层

RDT的主体结构
具身智能之心
www.zdjszx.com
Archite
ctur
AIC

RDT的主体结构
具身智能之心
www.zdjszx.com
United
Space

RDT的主体结构
具身智能之心
www.zdjszx.com
Data

RDT的主体结构
具身智能之心
www.zdjszx.com
Data

损失函数03

RDT的损失函数
具身智能之心
www.zdjszx.com
和Diffusion工作
loss一致

性能对比04

RDT的性能对比
具身智能之心
www.zdjszx.com
实验环境

RDT的性能对比
具身智能之心
www.zdjszx.com
实验设定
Q1: Can RDT zero-shot generalize to unseen objects and scenes?
Q2: How effective is RDT's zero-shot instruction-following capability for
unseen modalities?
Q3: Can RDT facilitate few-shot learning for previously unseen skills?
Q4: Is RDT capable of completing tasks that require delicate operations?
Q5: Are large model sizes, extensive data, and diffusion modeling helpful
for RDT's performance?
泛化性
泛化性
few-shot skill学习
更精细任务
scaling的能力

RDT的性能对比
具身智能之心
www.zdjszx.com
实验设定
Q1: Can RDT zero-shot generalize to unseen objects and scenes?

RDT的性能对比
具身智能之心
www.zdjszx.com
实验设定
Q2: How effective is RDT's zero-shot instruction-following
capability for unseen modalities?

RDT的性能对比
具身智能之心
www.zdjszx.com
实验设定
Q3: Can RDT facilitate few-shot learning for previously unseen
skills?

RDT的性能对比
具身智能之心
www.zdjszx.com
实验设定
Q4: Is RDT capable of completing tasks that require delicate
operations?

RDT的性能对比
具身智能之心
www.zdjszx.com
实验设定
Q5: Are large model sizes, extensive data, and diffusion
modeling helpful for RDT's performance?

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-77328297 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 1&3.2

3.1 显式端到端VLA
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 视频生成GOAL
2 基于GOAL的逆运动学求解

视频生成GOAL01

视频生成Goal
具身智能之心
www.zdjszx.com
市面上有这么多VLA
没有一个系统的分类
初学者的难题
抛弃掉一切模型架构上的差异,我们从模型功能上进行分类
???1. 黑盒
2. 可解释
明确生成了未来机械臂如何运动的图像

视频生成Goal
具身智能之心
www.zdjszx.com
市面上有这么多VLA
没有一个系统的分类
初学者的难题
抛弃掉一切模型架构上的差异,我们从模型功能上进行分类
???1.
2.
明确生成了未来机械臂如何运动的图像
???
显式
隐式
3.      至于分层端到端后面再给大家讲,防止引发混淆

视频生成Goal
具身智能之心
www.zdjszx.com
明确生成了未来机械臂如何运动的图像
???
显式
从控制的
角度理解

视频生成Goal
具身智能之心
www.zdjszx.com
明确生成了未来机械臂如何运动的图像
???
显式
Sora

基于Goal的
逆运动学求解01

逆运动学
具身智能之心
www.zdjszx.com
明确生成了未来机械臂如何运动的图像
???
显式
逆向运动学

3.2 UniPi: 开山之作
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

UniPi的背景
具身智能之心
www.zdjszx.com

UniPi的背景
具身智能之心
www.zdjszx.com
Motivation

UniPi的背景
具身智能之心
www.zdjszx.com
General
Purpose
!!!!

主体结构02

UniPi的结构
具身智能之心
www.zdjszx.com
Definition

UniPi的结构
具身智能之心
www.zdjszx.com
Video
Generation

UniPi的结构
具身智能之心
www.zdjszx.com
Video
Generatio
n
把第一帧也作为显示的条件

UniPi的结构
具身智能之心
www.zdjszx.com
Video
Generatio
n
保证时序的平滑

UniPi的结构
具身智能之心
www.zdjszx.com
IDM

UniPi的结构
具身智能之心
www.zdjszx.com
IDM
!!!! 重点
用于训练Inverse Dynamics的是GT而不是生成的图
像

性能对比04

UniPi的性能对比
具身智能之心
www.zdjszx.com
环境

UniPi的性能对比
具身智能之心
www.zdjszx.com
Seen/
Unseen比
较

UniPi的性能对比
具身智能之心
www.zdjszx.com
多任务

UniPi的性能对比
具身智能之心
www.zdjszx.com
Abaltion

UniPi的性能对比
具身智能之心
www.zdjszx.com
多任务

UniPi的性能对比
具身智能之心
www.zdjszx.com
对于新环
境的适应
能力
&
生成质量

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-53e5c0d7 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 3 Robodreamer算法详解

3.3 Robodreamer: 组合泛化
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

Robodreamer的背景
具身智能之心
www.zdjszx.com
ICML24

Robodreamer的背景
具身智能之心
www.zdjszx.com
ICML24
通过组合的方式学会泛化
为什么?

Robodreamer的背景
具身智能之心
www.zdjszx.com
ICML24
通过组合的方式学会泛化
为什么?
https://www.roboticsproceedings.org/rss20/p013.pdf

Robodreamer的背景
具身智能之心
www.zdjszx.com
ICML24
通过组合的方式学会泛化
通过什么角度呢?
Diffusion
Model
语言的指令 容易 让生成的视频 出错

Robodreamer的背景
具身智能之心
www.zdjszx.com
ICML24
通过组合的方式学会泛化
通过什么角度呢?
Diffusion
Model
语言的指令 容易 让生成的视频 出错
https://arxiv.org/pdf/2312.11598
类似的工作

主体结构02

RoboDreamer的结构
具身智能之心
www.zdjszx.com
Definition
1. 语言上:根据语法规则解耦
2. 视觉上:多模态

RoboDreamer的结构
具身智能之心
www.zdjszx.com
Text Parser Compositional Generation Multi-modal Composition

RoboDreamer的结构
具身智能之心
www.zdjszx.com
Text Parser
问题
方案

RoboDreamer的结构
具身智能之心
www.zdjszx.com
Compositional Generation
训了多个denoise的网络

RoboDreamer的结构
具身智能之心
www.zdjszx.com
Compositional Generation

RoboDreamer的结构
具身智能之心
www.zdjszx.com
Compositional Generation

RoboDreamer的结构
具身智能之心
www.zdjszx.com
Multi-modal Composition
处理额外的多模态的输入

性能对比04

RoboDreamer的性能对比
具身智能之心
www.zdjszx.com
1. 整个框架的zero-shot能力如何?
2. 组合泛化到底有没有用?
3. 用在机器人上怎么样?

RoboDreamer的性能对比
具身智能之心
www.zdjszx.com
1. 整个框架的zero-shot能力如何?
2. 组合泛化到底有没有用?

RoboDreamer的性能对比
具身智能之心
www.zdjszx.com
1. 整个框架的zero-shot能力如何?
2. 组合泛化到底有没有用?

RoboDreamer的性能对比
具身智能之心
www.zdjszx.com
1. 整个框架的zero-shot能力如何?
2. 组合泛化到底有没有用?

RoboDreamer的性能对比
具身智能之心
www.zdjszx.com
1. 整个框架的zero-shot能力如何?
2. 组合泛化到底有没有用?

RoboDreamer的性能对比
具身智能之心
www.zdjszx.com
3. 用在机器人上怎么样?

RoboDreamer有什么问题?
具身智能之心
www.zdjszx.com
将规则引入VLA?
目的是要泛化
但是 有很多局限性
1. 能不能把显式的规则变成隐式的?
2. 如何帮助VLA模型学会推理,meta-learning?

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-e12a9bbd -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 1&4.2

4.1 分层端到端VLA
主  讲:Perry老师
公众号:具身智能之心

分层端到端VLA
具身智能之心
www.zdjszx.com
Helix
我们为什么要
双层架构?
1. S1 泛化性太差;
2. S2推理时间太长

分层端到端VLA
具身智能之心
www.zdjszx.com
Helix
我们为什么要
双层架构?
1. S1 泛化性太差
2. S2推理时间太长

分层端到端VLA
具身智能之心
www.zdjszx.com
Helix
双层架构和pi0
有什么不同?

4.2 LCB算法
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

LCB的背景
具身智能之心
www.zdjszx.com

LCB的背景
具身智能之心
www.zdjszx.com
对比

LCB的背景
具身智能之心
www.zdjszx.com
前期的相关工作
LISA

主体结构02

LCB的主体结构
具身智能之心
www.zdjszx.com
Data Collection:
Chat-like

LCB的主体结构
具身智能之心
www.zdjszx.com
Data Collection:
Chat-like

LCB的主体结构
具身智能之心
www.zdjszx.com
Data Collection:
Reasoning

LCB的主体结构
具身智能之心
www.zdjszx.com
Data Collection:
Long-horizon

LCB的主体结构
具身智能之心
www.zdjszx.com

LCB的主体结构
具身智能之心
www.zdjszx.com

损失函数03

LCB的损失函数
具身智能之心
www.zdjszx.com
核心

性能对比04

LCB的性能对比
具身智能之心
www.zdjszx.com

LCB的性能对比
具身智能之心
www.zdjszx.com

LCB的性能对比
具身智能之心
www.zdjszx.com

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-b1a4b352 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 3 Robodual算法详解

4.3 Robodual算法详解
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&
开创性思路01

Robodual的背景
具身智能之心
www.zdjszx.com

Robodual的背景
具身智能之心
www.zdjszx.com
LCB HiRT

Robodual的背景
具身智能之心
www.zdjszx.com
LCB
上下层的衔接是
通过 迫使VLM输出的ACT token
和下游小模型的clip loss 实现上下游的
协同

Robodual的背景
具身智能之心
www.zdjszx.com
HiRT
上下层的衔接是
通过 VLM的buffer 和当前观测RGB
的相似程度衔接

Robodual的背景
具身智能之心
www.zdjszx.com
HiRT
上下层的衔接是
用OpenVLA作为 backbone,
将openvla的输出的crose action也作为
了condition,去衔接上下层

主体结构02

Robodual的主体结构
具身智能之心
www.zdjszx.com

Robodual的主体结构
具身智能之心
www.zdjszx.com

Robodual的主体结构
具身智能之心
www.zdjszx.com

Robodual的主体结构
具身智能之心
www.zdjszx.com

Robodual的主体结构
具身智能之心
www.zdjszx.com

Robodual的主体结构
具身智能之心
www.zdjszx.com

损失函数03

Robodual的主体结构
具身智能之心
www.zdjszx.com

Robodual的主体结构
具身智能之心
www.zdjszx.com

性能对比04

Robodual的性能对比
具身智能之心
www.zdjszx.com
CALVIN

Robodual的性能对比
具身智能之心
www.zdjszx.com
Real-World
1) position variation,
2) visual distractions,
3) unseen background
4) novel objects.

Robodual的性能对比
具身智能之心
www.zdjszx.com
Training Efficiency

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-ec4960ba -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 4 Pi0-CogACT算法详解

4.4 Pi0/CogACT算法详解
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机01

Pi0的动机
具身智能之心
www.zdjszx.com
3个核心
1. 大的数据
2. 合理的模型架构
3. 合理的训练策略

主体结构02

Pi0的主体结构
具身智能之心
www.zdjszx.com
架构
MoE
用两个专家实现 大脑 + 小脑的结合

Pi0的主体结构
具身智能之心
www.zdjszx.com
架构
MoE
用两个专家实现 大脑 + 小脑的结合
在处理文本和图像 token 时,用的是原模型的参数;
在处理 action token 时,则用新初始化的 action expert 的参数;

Pi0的主体结构
具身智能之心
www.zdjszx.com
架构
MoE
不同expert之间相当于是 causal attention
用两个专家实现 大脑 + 小脑的结合

Pi0的主体结构
具身智能之心
www.zdjszx.com
架构
MoE
用两个专家实现 大脑 + 小脑的结合

Pi0的主体结构
具身智能之心
www.zdjszx.com
训练策略
Pre-
training
+
Post-
training

Pi0的主体结构
具身智能之心
www.zdjszx.com
训练策略
Pre-
training
+
Post-
training

Pi0的主体结构
具身智能之心
www.zdjszx.com
额外的case:
Long-
horizon

Pi0的主体结构
具身智能之心
www.zdjszx.com
推理

性能对比04

pi0的性能对比
具身智能之心
www.zdjszx.com

pi0的性能对比
具身智能之心
www.zdjszx.com

pi0的性能对比
具身智能之心
www.zdjszx.com

pi0的性能对比
具身智能之心
www.zdjszx.com

CogACT
具身智能之心
www.zdjszx.com

CogACT
具身智能之心
www.zdjszx.com

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:具身智能VLA算法与实战教程-95273938 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250120-具身智能VLA算法与实战教程（视频+答疑）-ok · 1 VLA其他重要需求

5.1 VLA其他重要需求
主  讲:Perry老师
公众号:具身智能之心

主要内容
1 是否支持3D特征
2 是否支持跨构型泛化
3 是否需要引入中间表征

现有的架构
具身智能之心
www.zdjszx.com
输入还可以更多?
机械臂构型不一样怎么办?

是否支持3D特征
具身智能之心
www.zdjszx.com
3D Diffusion Policy:
Generalizable Visuomotor Policy Learning via Simple 3D Representations

是否支持3D特征
具身智能之心
www.zdjszx.com
RoboUniView: Visual-Language Model with Unified
View Representation for Robotic Manipulation

是否支持3D特征
具身智能之心
www.zdjszx.com

是否支持3D特征
具身智能之心
www.zdjszx.com
Closed-Loop Visuomotor Control with Generative Expectation for Robotic
Manipulation

是否支持3D特征
具身智能之心
www.zdjszx.com
SpatialVLA: Exploring Spatial Representations
for Visual-Language-Action Mode

是否支持3D特征
具身智能之心
www.zdjszx.com
PointVLA: Injecting the 3D World into Vision-Language-Action Models

是否支持跨构型泛化
具身智能之心
www.zdjszx.com

是否支持跨构型泛化
具身智能之心
www.zdjszx.com

是否需要引入中间表征
具身智能之心
www.zdjszx.com
Any-point Trajectory Modeling for Policy Learning

是否需要引入中间表征
具身智能之心
www.zdjszx.com
Flow as the Cross-Domain Manipulation Interface

是否需要引入中间表征
具身智能之心
www.zdjszx.com
Gen2Act: Human Video Generation in Novel Scenarios enables
Generalizable Robot Manipulation

是否需要引入中间表征
具身智能之心
www.zdjszx.com
General Flow as Foundation Affordance for Scalable
Robot Learning

是否需要引入中间表征
具身智能之心
www.zdjszx.com
Motion Before Action: Diffusing Object Motion
as Manipulation Condition

是否需要引入中间表征
具身智能之心
www.zdjszx.com
Diffusion Trajectory-guided Policy for Long-horizon
Robot Manipulation

More?
具身智能之心
www.zdjszx.com
更加长时的任务?
BOSS: Benchmark for Observation Space Shift in Long-Horizon Task

More?
具身智能之心
www.zdjszx.com
Reflective Planning: Vision-Language Models for Multi-Stage Long-Horizon Robotic Manipulation
需要推理?

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

