+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Diffusion Policy"
skill_id = "dp"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 9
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
- **观测历史**：常输入多帧历史提升时序理解（见 `memory` 的时序思想）；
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

<!-- course-full-migration:phyai:Diffusion-Policy算法与实战教程-视频课-a379a0d3 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250330-Diffusion Policy算法与实战教程（视频课）-ok · 1 扩散策略基础介绍

第一章 扩散策略基础介绍
1 扩散模型概述
主  讲:Herry
公众号:具身智能之心

主要内容
1 主讲人介绍
2 扩散模型的建模
3 深入理解扩散模型的条件指引
4 扩散模型在生成任务中的应用概览

主讲人介绍01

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

主讲人介绍
1. Mark, 香港大学博士,在智能机器人和人工智能领域具有深厚的学术
背景和丰富的实践经验。曾在多个顶级会议:NIPS、ICLR、CVPR、
ICML、ICRA和IROS上发表研究。丰富的具身智能实战和研究经验,运
用生动的案例和互动式教学,帮助学员深入理解复杂概念,激发对该领
域的兴趣与探索。
2. Herry, 香港大学博士生,研究方向为具身智能和生成式模型。在
CVPR、ICML等机器学习顶级国际会议上发表研究。在扩散策略方面有
多项原创成果。
具身智能之心
www.zdjszx.com

扩散模型的建模02

时光倒转万物生:扩散模型与AIGC
www.zdjszx.com
具身智能之心
生成模型是一种面向通用智能的技术

时光倒转万物生:扩散模型与AIGC
www.zdjszx.com
具身智能之心
系统介绍 深度生成模型 的在线课程

扩散模型的基本原理
www.zdjszx.com
具身智能之心
深度生成模型的核心问题

扩散模型的基本原理
www.zdjszx.com
具身智能之心

扩散模型的基本原理
www.zdjszx.com
具身智能之心

扩散模型的基本原理
www.zdjszx.com
具身智能之心

扩散模型的基本原理
www.zdjszx.com
具身智能之心

扩散模型的基本原理
www.zdjszx.com
具身智能之心
理解三:评分函数

扩散模型的基本原理
www.zdjszx.com
具身智能之心
理解三:评分函数

扩散模型的网络结构
www.zdjszx.com
具身智能之心
网络结构设计和概率表示方式是正交的两个方向

扩散模型的网络结构
www.zdjszx.com
具身智能之心

扩散模型的网络结构
www.zdjszx.com
具身智能之心
DiT
Peebles and Xie, CVPR 2023

扩散模型的高效采样
www.zdjszx.com
具身智能之心
扩散模型的瓶颈问题:采样效率低

扩散模型的高效采样
www.zdjszx.com
具身智能之心
DPM-Solver

在多个指标下领先的结果
www.zdjszx.com
具身智能之心

深入理解扩散模型
的条件指引
03

条件生成
www.zdjszx.com
具身智能之心

条件生成
www.zdjszx.com
具身智能之心

条件生成
www.zdjszx.com
具身智能之心

条件生成
www.zdjszx.com
具身智能之心

条件生成
www.zdjszx.com
具身智能之心

条件生成
www.zdjszx.com
具身智能之心

条件扩散概率模型
www.zdjszx.com
具身智能之心

条件生成
www.zdjszx.com
具身智能之心

条件生成
www.zdjszx.com
具身智能之心

扩散模型在生成任
务中的应用概览
04

图像生成
www.zdjszx.com
具身智能之心
Stable Diffusion 3.5

图像修复
www.zdjszx.com
具身智能之心

风格迁移
www.zdjszx.com
具身智能之心

图像编辑
www.zdjszx.com
具身智能之心
从非高斯噪声开始去噪

图像编辑
www.zdjszx.com
具身智能之心
EGSDE

视错觉
www.zdjszx.com
具身智能之心
Visual Anagrams
CVPR 2024

可控分子生成
www.zdjszx.com
具身智能之心

视频生成
www.zdjszx.com
具身智能之心

视频编辑
www.zdjszx.com
具身智能之心
+ with red hair
梵高风格秋天

图生3D
www.zdjszx.com
具身智能之心
A photo of a dog A dog made of glass A stone statue of a dogConditioning Images

扩散策略
www.zdjszx.com
具身智能之心

视频扩散模型用作策略
www.zdjszx.com
具身智能之心
UniPi

课程大纲概述05

课程大纲
www.zdjszx.com
具身智能之心

<!-- course-full-migration:phyai:Diffusion-Policy算法与实战教程-视频课-03f052e3 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250330-Diffusion Policy算法与实战教程（视频课）-ok · 2 扩散模型走向具身（一)

第一章 扩散策略基础介绍
2 扩散模型走向具身(一)
主  讲:Herry
公众号:具身智能之心

主要内容
1 规划任务的再建模
2 状态扩散策略基石DIFFUSER概述
3 状态扩散策略 DIFFUSER 关键模块讲解
4 状态扩散策略 DIFFUSER性能效果

规划任务的再建模01

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程
supervised learning

规划任务的再建模
www.zdjszx.com
具身智能之心
一个简单的强化学习和数据驱动控制的算法流程
supervised learning
trajectory optimization

规划任务的再建模
www.zdjszx.com
具身智能之心
神经网络+轨迹规划

规划任务的再建模
www.zdjszx.com
具身智能之心
神经网络+轨迹规划
• 基于模型的长程预测是不可靠的
• 基于神经网络的reward model会在轨迹空间产生类似对抗的样本

规划任务的再建模
www.zdjszx.com
具身智能之心
神经网络+轨迹规划
• 基于模型的长程预测是不可靠的
• 基于神经网络的reward model会在轨迹空间产生类似对抗的样本
• 所使用的神经网络模型还不够好?

规划任务的再建模
www.zdjszx.com
具身智能之心
神经网络+轨迹规划
• 基于模型的长程预测是不可靠的
• 基于神经网络的reward model会在轨迹空间产生类似对抗的样本
• 所使用的神经网络模型还不够好?
• What can RL learn from generative model success?

状态扩散策略基石
Diffuser概述02

基于生成式模型的规划任务再建模
www.zdjszx.com
具身智能之心
• Offload as much of MBRL into contemporary generative modeling as possible

基于生成式模型的规划任务再建模
www.zdjszx.com
具身智能之心
• Offload as much of MBRL into contemporary generative modeling as possible
replace prediction with big generative model

基于生成式模型的规划任务再建模
www.zdjszx.com
具身智能之心
• Offload as much of MBRL into contemporary generative modeling as possible
replace prediction and planning with big generative model

轨迹的生成式模型
www.zdjszx.com
具身智能之心
• 将轨迹建模成单通道图像

轨迹的生成式模型
www.zdjszx.com
具身智能之心
• 将轨迹建模成单通道图像
• 训练一个扩散模型来迭代式去噪得到整条轨迹

轨迹的生成式模型
www.zdjszx.com
具身智能之心
• 将轨迹建模成单通道图像
• 训练一个扩散模型来迭代式去噪得到整条轨迹
• Use (one-dimensional) convolutions for temporal
equivariance and horizon-independence
• 一维卷积对时间平移具有不变性
• 使用卷积网络使得模型可以处理不同长度的轨迹

生成式建模在轨迹规划任务中的优势
www.zdjszx.com
具身智能之心
1. 局部一致性的组合能力

生成式建模在轨迹规划任务中的优势
www.zdjszx.com
具身智能之心
2. 灵活的轨迹预测长度
• Trajectory horizon is determined by the size of the noise initialization

生成式建模在轨迹规划任务中的优势
www.zdjszx.com
具身智能之心
3. 非自回归的预测方式
• 整条轨迹的预测是同时生成的

生成式建模在轨迹规划任务中的优势
www.zdjszx.com
具身智能之心
3. 非自回归的预测方式
• 整条轨迹的预测是同时生成的

生成式建模在轨迹规划任务中的优势
www.zdjszx.com
具身智能之心
3. 非自回归的预测方式
• 整条轨迹的预测是同时生成的

Diffuser的采样过程
www.zdjszx.com
具身智能之心
• Sampling occurs by iteratively refining randomly-initialized trajectories

状态扩散策略 Diffuser
关键模块讲解03

基于组合分布理论实现条件行为生成
www.zdjszx.com
具身智能之心
• Synthesize different behaviors through conditional trajectory synthesis with different learned
guidance functions:

基于组合分布理论实现条件行为生成
www.zdjszx.com
具身智能之心
• Synthesize different behaviors through conditional trajectory synthesis with different learned
guidance functions:
See also: Model Based Planning with Energy Based Models: Du at al, CoRL 2019.
Behavior
Model
Diffusion
Model
Guidance
Function

基于组合分布理论实现条件行为生成
www.zdjszx.com
具身智能之心
• Synthesize different behaviors through conditional trajectory synthesis with different learned
guidance functions:
See also: Model Based Planning with Energy Based Models: Du at al, CoRL 2019.
Behavior
Model
Diffusion
Model
Guidance
Function
• Guidance functions transforms an unconditional trajectory model into a conditional policy for
diverse tasks.

当指引函数是连续的值函数时
www.zdjszx.com
具身智能之心
• Can use a value function to bias trajectory model to particular task

当指引函数是连续的值函数时
www.zdjszx.com
具身智能之心
• Can use a value function to bias trajectory model to particular task
∗

当指引函数是离散的硬约束时
www.zdjszx.com
具身智能之心
• Specify a guidance function over the first and goal state of a trajectory

当指引函数是离散的硬约束时
www.zdjszx.com
具身智能之心
• Specify a guidance function over the final explicit goal state of a trajectory
∗
• 通过引导,可以实现终端约束控制(goal seeking policy)

采样时指引函数可以变化
www.zdjszx.com
具身智能之心
• Can use guidance function to specify arbitrary costs on a trajectory
∗
• 可以被视作传统轨迹优化方法的基于学习的变体

状态扩散策略 Diffuser
性能效果04

连续值函数引导
www.zdjszx.com
具身智能之心

连续值函数引导
www.zdjszx.com
具身智能之心

离散状态约束
www.zdjszx.com
具身智能之心

离散状态约束
www.zdjszx.com
具身智能之心

采样时指引函数的变化
www.zdjszx.com

采样时指引函数的变化
www.zdjszx.com

采样时指引函数的变化
www.zdjszx.com

Thank you04

<!-- course-full-migration:phyai:Diffusion-Policy算法与实战教程-视频课-3cdf731e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250330-Diffusion Policy算法与实战教程（视频课）-ok · 2 扩散模型走向具身（二)

具身智能之心
www.zdjszx.com
第一章 扩散策略基础介绍
3 扩散模型走向具身(二)
主  讲:Herry
公众号:具身智能之心

具身智能之心
www.zdjszx.com
主要内容
1 动作扩散策略基石 DIFFUSION POLICY 概述
2 动作扩散策略 DIFFUSION POLICY 关键模块讲解
3 动作扩散策略 DIFFUSION POLICY性能效果

动作扩散策略基石
Diffusion Policy 概述01

具身智能之心
www.zdjszx.com
动作扩散的建模
Diffuser是对(s,a)的轨迹序列进行建模,而Diffusion Policy只建模action

具身智能之心
www.zdjszx.com
总体框架

具身智能之心
www.zdjszx.com
总体框架-视觉驱动的扩散策略

具身智能之心
www.zdjszx.com
Why is Diffusion Policy?
Simultaneously addressing a number of challenges in policy learning

具身智能之心
www.zdjszx.com
动作扩散策略的优势
1. 动作的多模

具身智能之心
www.zdjszx.com
动作扩散策略的优势
1. 动作的多模

具身智能之心
www.zdjszx.com
动作扩散策略的优势
1. 动作的多模

具身智能之心
www.zdjszx.com
动作扩散策略的优势
2. 动作空间的可扩展性

具身智能之心
www.zdjszx.com
动作扩散策略的优势
3. 训练的稳定性

具身智能之心
www.zdjszx.com
动作扩散策略的优势
3. 训练的稳定性

动作扩散策略 Diffusion
Policy 关键模块讲解02

具身智能之心
www.zdjszx.com
Diffusion Policy的数学表征

具身智能之心
www.zdjszx.com
Diffusion Policy的结构
行为克隆学习的一般范式

具身智能之心
www.zdjszx.com
Diffusion Policy的结构
Single Skill Architecture

具身智能之心
www.zdjszx.com
Diffusion Policy的结构
从U-Net到DiT

具身智能之心
www.zdjszx.com
Diffusion Policy的结构
Action Chunking
• 成功率显著提高
• 动作输出频率能达到30Hz

动作扩散策略 Diffusion
Policy性能效果03

具身智能之心
www.zdjszx.com
在仿真环境中的性能
Lift Can Square Square
Transport Push-T Block Pushing Franka Kitchen

具身智能之心
www.zdjszx.com
在真实环境中的性能
Sauce pouring and spreading Mug flipping Push-T

具身智能之心
www.zdjszx.com
抗鲁棒性能

具身智能之心
www.zdjszx.com
消融和一些Insight
更适合于Position Control
Action Chunking

Thank you04

<!-- course-full-migration:phyai:Diffusion-Policy算法与实战教程-视频课-82ad498a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250330-Diffusion Policy算法与实战教程（视频课）-ok · 2 扩散策略生成数据自进化

第二章 状态扩散策略 Diffuser 及其扩展方法
2 扩散策略生成数据自进化
主 讲:Herry
公众号:具身智能之心

主要内容
1 自进化扩散策略 ADAPTDIFFUSER动机&概述
2 自进化扩散策略 ADAPTDIFFUSER关键模块讲解
3 自进化扩散策略 ADAPTDIFFUSER性能效果
4 多任务离线场景自进化 MTDIFF概述

自进化扩散策略
AdaptDiffuser动机&概述01

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Diffusion Model for Trajectory Generation
Janner, Michael, et al. "Planning with Diffusion for Flexible Behavior Synthesis.” (ICML 2022)

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Motivation of AdaptDiffuser
Seen Unseen
Problem of Offline RL
• Performance is limited by the diversity of offline training data and it’s challenging for
planner to adapt to new tasks/goals and new environments.
Learn a self-evolving diffuser for diverse
tasks/goals without real interaction with
environments.
Insight from Diffusion Model
• Conditional diffusion model is able to generate
heterogeneous data which has a different
distribution from the training data, which can be
used to improve the diffusion model itself.
• Sampling with different guidance function could
make it adapt to multiple new tasks.

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Framework of AdaptDiffuser
• Generate a large number of synthetic
demonstration data for unseen tasks.
• Through the sampling process of the
original diffusion model with reward
guidance
• Design a rule-based discriminator with
reward and dynamics consistency
guidance, to select high-quality data
from the generated data.
• Use inverse dynamics to derive real
executable actions
• Re-train the diffusion model with
selected diverse synthetic data.
• Repeat the process multiple times.

自进化扩散策略
AdaptDiffuser关键模块讲解02

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Framework of AdaptDiffuser
Different start and goal points
Different Settings of Manipulation Tasks

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Reward-guided Synthetic Data Generation
• Continuous Reward Function
We take Ot to denote the optimality of
the trajectory at timestep t. And Ot obeys
Bernoulli distribution with
Product of Experts
• Sparse Reward Function
• We take h τ  as unit step function whose value is equal
to 1 if and only if the generated trajectory contains the
goal state.
• The gradient of this reward function is Dirac delta
function which is not a elementary function and cannot
be adopted as guidance
• But Dirac delta function has sampling properties
• Combination (Energy-function Guided)
• Many realistic tasks need these two sorts of reward
functions simultaneously. (e.g. in Maze2D, the planner
not only finds a way to the goal but also collect the coin
• Combine these two sorts of Constraints
differentiable

自进化扩散策略
AdaptDiffuser性能效果03

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
定性的实验结果
HalfCheetah Hopper Walker

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Experimental Results: Performance Enhancement on Existing Tasks

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Experimental Results: Adaptation Ability on Unseen Tasks

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Experimental Results: Adaptation Ability on Unseen Tasks
• When there is no additional reward, both methods choose the shorter path at the
bottom of the figure to reach the goal point.
• But, when additional reward is added in the (4, 2) position of the maze, both planners
change to the path walking in the middle of the figure under the guidance of rewards.
• However, at this time, the path generated by Diffuser causes the agent to collide with
the wall, while AdaptDiffuser generates a smoother collision-free path, reflecting the
superiority of our method.

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Ablation Study: Ablation on Iterative Phases
• With “Medium” dataset, due to the low quality of
the original dataset, the performance achieved
after the second phase is still significantly
improved compared with that of the first phase.
• For “Medium-Expert” dataset, because the
expert data of the dataset has covered most of
the environment, the subsequent growth is not
obvious.
• The above experiments verify the effectiveness of AdaptDiffuser for the multi-phase iterative paradigm,
and also show that the boosting effect is no longer obvious after the algorithm performance reaches a
certain level.

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Discussion: Generate Diverse Maze Layouts with ChatGPT
• Utilize LLM to assist in generating diverse Maze layouts to create a multitude of distinct maze layouts that
facilitate varied path generations, ultimately enhancing the performance and adaptability of AdaptDiffuser
Few-shot performs well.

多任务离线场景自进化
MTDiff概述04

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Motivation of MTDiff
• 虽然扩散模型也已被用于建模单任务环境下的策略或轨迹,但尚未有人研究扩散模型在多任务离线强化学
习场景中的有效性。
• 多任务离线数据通常包含嘈杂、多模态和长期轨迹,是更具挑战性的建模对象。

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
Framework of MTDiff
• 论文提出的MTDIFF模型有两个变体:
• MTDIFF-P:用于生成式规划,学习从当前状态生成最优动作序列
• MTDIFF-S:用于数据合成,可以生成高质量的转换数据用于增强离线数据集
• 这两个变体共享相似的架构,都基于Transformer骨干网络和扩散模型框架,并使用轨迹提示(trajectory
prompt)来识别任务。

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
轨迹提示
• 不同于使用单热向量(Decision Diffuser)或语言描述作为任务标识符,MTDIFF使用专家演示的轨迹片段作
为提示,包含状态和动作信息,隐式捕获转换模型和奖励函数
• 这些专家演示轨迹片段包含了关于任务环境动态和目标的隐式信息
• 与one-hot编码不同,轨迹提示能够捕捉任务间的语义相似性。相似任务的轨迹在特征空间中会更接近,这有助于模
型在未见过的任务上进行泛化。
• 在训练和推理过程中,这些轨迹提示被用作条件信息输入到模型中

AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners, ICML 2023 Oral
MTDiff 性能效果
我们注意到S4RL在两个未见过
的任务(即box-close和bin-
picking)上表现最佳,这是因
为它利用整个数据集来训练Q
函数并获得增强状态。然而,
我们使用的信息要少得多(即
单一轨迹作为提示)用于增强。

Thank you04

<!-- course-full-migration:phyai:Diffusion-Policy算法与实战教程-视频课-414eca5a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250330-Diffusion Policy算法与实战教程（视频课）-ok · 3 轻量化Diffuser

第二章 状态扩散策略 Diffuser 及其扩展方法
3 轻量化扩散策略
主 讲:Herry
公众号:具身智能之心

主要内容
1 轻量化扩散策略 DIFFUSERLITE 动机&概述
2 轻量化扩散策略 DIFFUSERLITE 关键模块讲解
3 轻量化扩散策略 DIFFUSERLITE 性能效果

轻量化扩散策略
DiffuserLITE 动机&概述01

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Motivation of DiffuserLite
Overview
• 扩散规划方法虽然能有效生成高质量的长期轨迹,但现有方法的决策频率太低
(Diffuser约1.3Hz,而Decision Diffuser仅有0.4Hz),无法满足实时机器人控制和游
戏AI等应用的需求。

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Motivation of DiffuserLite
Problem of Diffuser Model
• 昂贵的迭代采样成本:需要对长期轨迹分布进行去噪处理,需要多次前向传递复杂神
经网络
• 生成完整长期轨迹的冗余信息:实验表明,轨迹中远期部分具有高度冗余信息
• 实际应用中,智能体往往难以达到规划的远期状态
• 决策频率低:主流框架如Diffuser(1.3Hz)和DD(0.4Hz)速度太慢,无法应用于实时场景

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Motivation of DiffuserLite
Problem of Diffuser Model
• 昂贵的迭代采样成本:需要对长期轨迹分布进行去噪处理,需要多次前向传递复杂神
经网络
• 生成完整长期轨迹的冗余信息:实验表明,轨迹中远期部分具有高度冗余信息
• 实际应用中,智能体往往难以达到规划的远期状态
• The details in closer parts are
more crucial.

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Overview of DiffuserLite
Plan Refinement Process (PRP)
• 首先进行"粗略"规划,只考虑相隔较远的关键状态点,忽略中间状态
• 然后逐步细化规划的前部分,关注更接近当前状态的步骤
• 通过这种方式,逐渐将规划细化到步骤级别
三大优势
• 减少扩散模型生成的序列长度,简化概率分
布拟合的复杂性
• 显著减少规划搜索空间,使规划者更容易找
到良好轨迹
• 由于每一步只执行第一个动作,远期步骤的
粗略规划不会导致明显的性能下降

轻量化扩散策略
DiffuserLITE 关键模块讲解02

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Framework of DiffuserLite
多层次扩散模型
• 训练L个扩散模型对应L个规划层级
• 使用DiT作为噪声预测器骨干网络
• 每个层级生成不同时间粒度的轨迹,only the first planned intervals are refined in
the next level

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Framework of DiffuserLite
Plan Refinement Process (PRP)
• 第0层:固定当前状态o0,生成多个候选轨迹
• 使用评价函数选择最优轨迹,其关键点传递给下一层
• 这个过程持续到最后一层,时间跳变为1
• 最后使用逆动力学模型提取执行动作
PRP ensures that long-term planning maintains foresight while alleviating the burden of modeling redundant information.

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Framework of DiffuserLite
评价函数设计
• 累积奖励作为条件(需要一个单独训练的reward function)
• 对于稀疏奖励,confuse diffusion models for short-horizon plans
• 引入折扣奖励和最后状态价值的组合作为条件

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Framework of DiffuserLite
Further speedup with rectified flow
• The most significant difference is that rectified flow learns a straight-line flow and
can continuously straighten the ODE through reflow.
• This straightness property allows for consistent and stable gradients throughout the
flow, enabling the generation of trajectories with very few sampling steps (in our
experiments, we found that one-step sampling is sufficient to produce good results).
课后阅读:Flow Straight and Fast: Learning to Generate and Transfer Data
with Rectified Flow
重要

轻量化扩散策略
DiffuserLITE 性能效果03

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Experiment Results
Figure shows the detailed runtime
and performance comparison in
Franka Kitchen. The y-axis
represents the number of completed
tasks (maximum of 4), and the x-axis
represents the required wall-clock
time. Task success rates are
presented in colored circles. All
results are averaged over 250 rollouts.
DiffuserLite demonstrates significant
advantages in both wallclock time
and success rate.

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Runtime Cost

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Experiment Results

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Flexible Plugin

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Ablation Study
How to choose the number of planning levels L and the temporal horizons H_l? We compared the
performance of DiffuserLite with 2/3/4 planning levels and with four different temporal horizon designs.
The list in the first row represents the temporal horizon for each level, with larger values on the left
indicating more planning at a coarser granularity, while larger values on the right indicate more planning at
a finer granularity. For planning level design, results show a performance drop with 2 planning levels,
particularly in Antmaze, and a consistently excellent performance with 3 or 4 planning levels. This suggests
that for longer-horizon tasks, it is advisable to design more planning levels. For temporal horizon design,
results show a performance drop when the temporal horizon of one level becomes excessively long. This
suggests the temporal horizon of each level is supposed to be similar and stay close.

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Ablation Study
Has the last level (short horizon) of DiffuserLite already performed well in decision making? The notable
performance drop demonstrates the importance of a long-enough planning horizon.
Can decision-making be effectively accomplished without progressive refinement planning (PRP)? The
large standard deviation and the significant performance drop provide strong evidence for the limitations of one -
shot generation planning, having difficulties in modeling the distribution of detailed long-horizon trajectories.
However, DiffuserLite can maintain high performance with fast decision-making frequency due to its lite
architecture and simplified fitted distribution.

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Visualizations

DiffuserLite: Towards Real-time Diffusion Planning, NeurIPS 2024
Visualizations
DiffuserLite-D DiffuserLite-R1 DiffuserLite-R2
Diffuser Decision Diffuser

Thank you04

<!-- course-full-migration:phyai:Diffusion-Policy算法与实战教程-视频课-6a7ef965 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250330-Diffusion Policy算法与实战教程（视频课）-ok · 4 从状态扩散策略到以图片作为状态的扩散策略

第二章 状态扩散策略 Diffuser 及其扩展方法
4 从状态扩散策略到以图片作为状态的扩散策略
主 讲:Herry
公众号:具身智能之心

主要内容
1 以图片作为状态的扩散策略基石UNIPI动机&概述
2 分层方案的改进SKILLDIFFUSER关键模块讲解
3 分层方案的改进SKILLDIFFUSER性能效果

以图片作为状态的扩散策略
基石UniPi动机&概述01

Motivation of UniPi
Overview
• 传统的强化学习方法在不同环境中往往难以泛化,因为不同环境具有不同的状态空间和动作
空间,使得知识共享和跨任务学习变得困难。此外,为不同环境设计奖励函数也是一个挑战。
• 该方法将顺序决策问题转化为文本条件下的视频生成问题。通过使用文本作为目标描述和视
频作为通用接口,UniPi能够在不同的环境中实现组合泛化、多任务学习和从互联网数据中进
行知识迁移。
无法直接利用预训练视觉和语言模型中的知识

Method of UniPi
• 条件视频合成:训练视频扩散模型,以
当前帧和文本描述为条件生成未来帧
• 轨迹一致性:通过在时间上复制观察帧
作为上下文,确保环境在视频序列中保
持一致
• 层次化规划:先生成粗略的行为轨迹,
再通过时间超分辨率进行细化
• 行为调制:可以在测试时引入额外约束
来指导生成的计划
• 逆动力学:训练一个小型模型,从生成
的视频帧中推断机器人动作
这种方法将视频(图像序列)作为表达行
为的通用界面,利用文本来表示不同任务,
从而解决环境多样性和奖励指定的挑战。
(LAPA)

Experiments of UniPi

互联网数据预训练,真机微调

互联网数据预训练,真机微调
Our approach is further able to generate videos of robot behaviors given unseen natural
language instructions. Note that pretraining on a large online dataset of text/videos significantly
helps generalization to unseen natural language queries.

分层方案的改进
SkillDiffuser关键模块讲解02

Background: Diffusion Planner with a Pre-defined Skill Library
10
Ajay, Anurag, et al. "Is conditional generative modeling all you need for decision-making?." (ICLR 2023)
(pre-defined skill library)
• Generating coherent trajectories from abstract instructions is challenging, especially for long-range
composition tasks requiring multiple sequential skills.
• Previous approaches tackle intricate tasks by decomposing complex tasks into simpler sub-skills, organized
within a predefined skill library.

Motivation of SkillDiffuser
Motivation
• Previous approaches using a pre-defined skill library encounter
difficulties in autonomously learning end-to-end from a wide
range of datasets, which hinders their scalability and ability.
• A hierarchical planning framework unifying high-level skill
learning with low-level conditional diffusion-based
execution.
Achieve end-to-end skill learning with diffusion models
that can interpret and execute learned skills.
11
• Decompose ambitious instructions into learnable subgoals and skills that better enables diffusion
policies to follow logical step sequences, respect task structures, and transfer common procedures.

Overview of SkillDiffuser
• SkillDiffuser is a hierarchical planning
model that leverages the cooperation of
skill learning at the higher level and a
conditional diffusion model at the lower
level for task execution.
• The high-level skill abstraction is achieved
through a skill predictor and a vector
quantization operation, generating sub-
goals (skill set).
• The low-level diffusion model is employed
to determine the appropriate future states.
• Future states are converted to actions
using an inverse dynamics model.
12

High Level Interpretable Skill Abstractions
• We build a skill abstraction component upon a
horizon-based skill predictor adapted from GPT-2,
as each instruction may be broken down into
different-length sub-skills, which are not explicitly
delineated within the instruction itself.
• VQ enforces each learnt skill z to lie in C, similar to
utilizing k-means algorithm on the language
embeddings. This acts as an information bottleneck,
aiding in the learning of discrete skill codes.
• In our approach, we apply a consistent skill code z
across a defined number of time steps, termed the
horizon.
13
High-level
skill learning
module

Classifier-free Diffusion Guidance
• The classifier-guided diffusion model requires an accurate estimation of guidance gradient
based on the trajectory classifier, which may not be feasible and needs to introduce a
separate dynamic programming procedure to estimate a Q-function in the training process.
• Classifier-free guidance augments the trajectory generation process with a guidance signal
that amplifies the features of high-reward or optimal characteristic that are implicitly
present in the data.
• The loss function to minimize can be rewritten as,
where ω is the guidance scale, and ∅ represents the absence of guidance. Setting ω = 0
removes the classifier-free guidance towards an unconditional diffusion model.
14

Low Level Skill-conditioned Diffusion Planning
15

Training the SkillDiffuser
• We engineered a threefold loss function for
SkillDiffuser.
• Firstly, for the inverse dynamics model which
is task-specific, we employ a behavior cloning
loss to train our inverse MLP.
• For the high-level skill abstraction module, we
apply a VQ loss to refine the skill predictor.
• Lastly, for the low-level state-only skill-
conditioned diffusion execution, we
incorporate a diffusion loss.
16

分层方案的改进
SkillDiffuser性能效果03

Dataset Descriptions
LOReL Sawyer Dataset
Meta-World Dataset
• 100 trajectories for each task of MT10
and form the expert dataset of 1000
trajectories
• Release our dataset with image
observations on
https://skilldiffuser.github.io
• Originating from a reinforcement learning buffer generated by a
random policy
• Approximately 50,000 language-annotated trajectories
18

Evaluation Results on LOReL Sawyer Dataset
Task-wise Performance on LOReL Dataset
• We employ random policy, language conditioned
imitation learning (LCBC), language conditioned
Q-learning (LCRL), Lang-DT and state-of-the-art
skill-learning method LISA as our baselines.
• This demonstrates the model’s robustness in
handling varied skill representations, marking a
notable advancement in skill-conditioned
diffusion model.
19

Evaluation Results on LOReL Sawyer Dataset
Rephrasal-wise Performance on LOReL Dataset
• Our method’s average performance on 5 rephrases is nearly 10 percentage points higher than the previous SOTA,
which demonstrates its strong robustness against ambiguous language instructions.
20

Performance on LOReL Compositional Tasks
Settings
• We follow the same settings of unseen composition tasks of LISA with 12 composition instructions in Tab. 3.
• Detailed instructions are listed below in Tab. 7. We extend the max number of episode steps from
customary 20 to 40.
• SkillDiffuser achieves 2x the performance of non-
hierarchical baseline (i.e. w/o skill abstraction) and also
improves about 25% over LISA, highlighting its effectiveness.
• MPC-based LOReL planners are unable to perform as well in
open scenarios like composition tasks.
Results
21

Ablation Study on Meta-World Dataset
Settings
• We evaluate our method against three baselines, all modified from existing models. We also use visual
observations only. We use R3M as the visual encoder for all of these methods on Meta-World.
• The first, Flat R3M, is adapted from R3M paper’s planner. As the original one utilizes the first four terms of
robot proprioception, we eliminate them and make the planner focus exclusively on visual observations.
• The second baseline is a variant of our SkillDiffuser, lacking the high-level skill abstraction module but
retaining the low-level conditional diffusion-based planner to assess the impact of skill abstraction.
• The last baseline is our re-implemented LISA.
22

Ablation Study on Reusability and Interpretability of Learned Skills
Reusability
• We calculate the average number of different skills used for a single instruction and the total number of
instructions using each skill of LOReL Sawyer Dataset in Table 5. (With max episode step being 20, we
experiment with skill horizon 10.)
• We observe each single instruction uses 1.55 sub-skills on average and each skill is called multiple times
than the number of instructions (75 times with 5 eval episodes).
• Except a very small horizon will hurt the performance, learning sub-skills to get refined semantics helps
perform different actions at different stages.
• We also visualize resulting images from applying discrete skills to further validate skills’ interpretability.
Interpretability
23

Ablation Study on Visualization of Learned Skill Set
Settings
• We show the visualization of skill set on LOReL compositional tasks here in Fig. 4
• Out of the 20-size skill set, our method learned 11
skills (e.g. pull handle [skill 0], open counter [skill 14],
etc.) distinguished by their unique word highlights.
• These bright spots across eleven columns (changing
from only one column at initial which is default BC)
underscore the model’s ability to isolate distinct skills,
without an explicitly defined skill library.
• This indicates not only a significant interpretative
advancement over previous diffusion-based planning
but a successful abstraction of high-level skill
representations.
Results
24

Ablation Study on Visualization of Learned Skill Word Clouds
Word Cloud of Learned Skills
Word cloud of learned skills in LOReL Sawyer Dataset. We
show eight of them here with the size corresponding to the
word frequency in one skill.
Word cloud of learned skills in Meta-World MT10
Dataset. We show eight of them here with the size
corresponding to the word frequency in one skill.
• These skills demonstrate strong robustness to ambiguous language instructions. For instance, skill 4
effectively abstracts the skill of “open a drawer” from ambiguous expressions such as “open a container”,
“pull a dresser”, “pull a drawer” and random combinations of these words.
25

Ablation Study on Condition Guidance Weight
Setting
• Classifier-free guidance is widely used in generative model for its ability to act as temperature control
when setting guidance weight above 1 during inference.
• In all of our experiments, we set guidance weight to 1.2 by default. But we also conduct ablation study
on the condition guidance weight here in Tab. 9.
• From the results, we find the guidance weight slightly greater than 1 helps the planner’s performance,
while excessive weight hurts.
Results
26

Thank you04

<!-- course-full-migration:phyai:Diffusion-Policy算法与实战教程-视频课-39bf882a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250330-Diffusion Policy算法与实战教程（视频课）-ok · 1

第四章 三维空间扩散策略
1 三维空间的动作扩散策略3D Diffusion Policy
主 讲:Herry

主要内容
1 3D DIFFUSION POLICY算法动机&概述
2 3D DIFFUSION POLICY关键技术讲解
3 3D DIFFUSION POLICY性能效果

3D Diffusion Policy 算法
动机&概述01

既往方法的不足
• 2D 图像条件扩散策略需大量示范:
Diffusion Policy在真实场景通常依赖100–
200条示范,收集耗费数天时间且易失败。
• 现有3D策略(如PerAct、3D Diffuser Actor
等)多通过关键帧预测+规划,架构复杂导
致推理速度慢(<2.5FPS),且不适合高维
动作。
• 泛化能力有限:多数方法在空间、视角或
物体变化下表现不稳定,需要额外在线学
习或数据增强。(针对既有的图像(2D)
扩散策略而言)
3D Diffusion Policy (DP3)

Contributions of 3D Diffusion Policy
• 提出DP3,将稀疏点云编码为紧凑3D特征并作为扩散模型条件,显著减少示范数量。
• 在72个模拟任务和4个真实机器人任务上进行大规模评测,DP3在模拟中以10条示范即超越
基线24.2%(相对提升),真实环境中仅40条示范下成功率达85%。
• 对比多种3D表示与点云编码器,系统性地验证了简单点云+轻量MLP的优势。
• 观察到DP3在真实部署中几乎无安全违规,突显3D信息对避免硬件碰撞的帮助。
如何在离线模仿学习中,以最少的人类示范数据获得鲁棒且具泛化能力的机器人技能
将简单高效的3D视觉表示与扩散策略相结合,大幅提升数据效率与泛化能力,并在模
拟与真实环境中均取得显著性能与安全性提升。

3D Diffusion Policy 关键
技术讲解02

Overview of DP3
DP3由两大模块组成:
• 感知(Perception):利用单视角深度图生成点云,裁剪无关点,使用3层MLP + max-pooling
+ 投影头将512/1024个点编码为64维紧凑3D特征。
• 决策(Decision):将条件扩散模型作为动作生成骨干,基于DDIM噪声调度,训练时100步,
推理时10步,由随机噪声反向扩散得到动作序列,条件输入为3D特征与机器人关节位姿。

Overview of DP3
DP3由两大模块组成:
• 感知(Perception):利用单视角深度图生成点云,裁剪无关点,使用3层MLP + max-pooling
+ 投影头将512/1024个点编码为64维紧凑3D特征。
• 决策(Decision):将条件扩散模型作为动作生成骨干,基于DDIM噪声调度,训练时100步,
推理时10步,由随机噪声反向扩散得到动作序列,条件输入为3D特征与机器人关节位姿。
In the training phase, DP3 simultaneously trains its perception module and decision-making process in
an end-to-end manner using expert demonstrations. During evaluation, DP3 determines actions based
on visual observations from the environment

感知模块
• 从84×84深度图(Single View)反投影得到点云,裁剪出目标物体及操作空间内的点,再通过远
点优先采样(FPS)下采样至512/1024点。
• DP3 Encoder为三层MLP,每层后接LayerNorm和ReLU,最后通过max-pooling汇聚,再经线性
投影至64维特征向量。实验证明该轻量设计优于PointNeXt、Point Transformer等预训练模型。
DP3 perceives its environment through single-view point clouds. These are transformed into compact 3D
representations by a lightweight MLP encoder

决策模块
• 扩散决策网络:基于[Diffusion Policy]框架,定义反向扩散过程:
• 训练目标为预测加入噪声ε的均方误差。训练使用DDIM调度器与sample prediction策略,
加速收敛;Meta-World任务训练1000 epochs,其他任务3000 epochs,批量大小128。
DP3 generates actions conditioning on these 3D representations and the robot’s states, using a
diffusion-based backbone.

3D Diffusion Policy 性能
效果03

Overall Experiment
• 模拟环境:覆盖7个领域共72个任务,均使用10条示范。DP3平均成功率74.4%,相较于图像扩
散策略的59.8%提升24.2%;多数任务在约500 epochs收敛(基线缓慢或陷入次优)。

Overall Experiment
• 模拟环境:覆盖7个领域共72个任务,均使用10条示范。DP3平均成功率74.4%,相较于图像扩
散策略的59.8%提升24.2%;多数任务在约500 epochs收敛(基线缓慢或陷入次优)。

Overall Experiment
• 模拟环境:覆盖7个领域共72个任务,均使用10条示范。DP3平均成功率74.4%,相较于图像扩
散策略的59.8%提升24.2%;多数任务在约500 epochs收敛(基线缓慢或陷入次优)。

Overall Experiment
• 模拟环境:覆盖7个领域共72个任务,均使用10条示范。DP3平均成功率74.4%,相较于图像扩
散策略的59.8%提升24.2%;多数任务在约500 epochs收敛(基线缓慢或陷入次优)。

真机实验
• 真实机器人:4项任务(Roll-Up, Dumpling, Drill, Pour),各40条示范。DP3平均成功率85.0%,
远超图像(35.0%)与深度(20.0%)基线;推理安全性高,无安全违规。
Roll-up

真机实验
Dumpling
Wrap and pinch
Drill
Grasp the drill and drill the cube
Pour
Pick, pour, and place back

消融实验
• 3D表示对比:Oracle State≈Point Cloud(78.3)>RGB-D(34.7)>Image(40.7)>Depth(32.0)>Voxel(32.3)
• 点云编码器对比:DP3 Encoder(78.3)远超PointNet/++/PointNeXt/Transformer(<17)

消融实验
• Design Choice
DPM solver++ could not handle high-dimensional
control tasks well.

Thank you04

## 推荐学习资源

- [Diffusion Policy 论文 (arXiv:2303.17792)](https://arxiv.org/abs/2303.17792)
- [DDPM 论文 (arXiv:2006.11239)](https://arxiv.org/abs/2006.11239)
- [Hugging Face Diffusers 文档](https://huggingface.co/docs/diffusers/)
- [Diffusion Policy 官方代码](https://github.com/columbia-ai-robotics/diffusion_policy)

## 关联技能点

→ `dl-gen`、`act`、`diffusion-rl`、`il`、`proprio-fusion`、`bench-embodied`

