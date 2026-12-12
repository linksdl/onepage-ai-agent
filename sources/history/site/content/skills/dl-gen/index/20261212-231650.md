+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "生成模型数学"
skill_id = "dl-gen"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "ELBO 推导、重参数化、GAN 博弈、Flow Matching、扩散过程与 Score Matching、自回归 vs 扩散生成范式对比"
math = false
source = "sources/content/skills/dl-gen.md"
+++

# 生成模型数学

> **等级**：高阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-gen`

## 技能概述

ELBO 推导、重参数化、GAN 博弈、Flow Matching、扩散过程与 Score Matching、自回归 vs 扩散生成范式对比

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | flow_sde_vs_flow_noise.md | MD |
| LLMs/LLMs | 72-LLMs 对比篇.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | GAN模型基础.md | MD |
| AI Basics/动手学计算机视觉 | 17-optical-flow.ipynb | IPYNB |
| AI Basics/动手学强化学习 | cyclegan.pdf | PDF |
| AI Basics/动手学强化学习 | GAN.pdf | PDF |
| AI Basics/动手学深度学习 | ch7.pdf | PDF |
| AI Basics/动手学深度学习 | ch7.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- > 本文基于 RLinf 代码库，对比分析 `flow_sde` 与 `flow_noise` 两种噪声注入策略的核心区别，涵盖数学原理、代码实现、模块结构与配置方法。
- 背景：Flow Matching 中的噪声策略
- RLinf 的具身策略（如 OpenPI、LingbotVLA、DexboticPi）采用 **Flow Matching** 进行动作去噪。
- 在强化学习训练中，为了让策略具备探索能力，需要在去噪过程中注入随机噪声。
- `noise_method` 参数决定了注入噪声的方式：
- | `flow_ode` | 确定性去噪，无随机噪声（基线） |
- | `flow_sde` | 基于时间步的**解析式**随机微分方程噪声 |
- | `flow_noise` | 基于**神经网络**的可学习探索噪声 |
- | `flow_cps` | 余弦相位偏移噪声（另一种变体） |
- 两种方法都在 Flow Matching 的 Euler 迭代步骤中计算 `x_t_mean`（均值）和 `x_t_std`（标准差），然后执行：
- 差别在于 **`x_t_std` 如何计算** 以及 **`x1_weight`（预测噪声端点的权重）是否受σ修正**。
- x_t_std = √δ × σ_i ← 由时间步解析计算
- - `x1_weight` 相比 ODE **多了一个负修正项** `- σ_i² δ / (2t)`，这是 SDE 离散化带来的偏差补偿。
- - `x_t_std` 完全由时间步 `t_i` 和超参数 `noise_level` 解析决定，**不依赖神经网络**。
- - `noise_level` 可以是固定值，也可以随训练步数退火（`noise_anneal: true`）。
- 3 flow_noise（可学习神经网络噪声）

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/4.1.在线强化学习.pdf`（sha `d033d0f6abe9`）· 第17页

r
具身智能之心
策略优化PI-RL：针对Flowmatching的Online RL 方案论文解读
如何Flowmatching模型上做RL 微调？
1.Flow Matching 是连续流生成，没有显式的概率密度
2.PPO 必须要log π(a|s)（动作概率）才能更新策略
3.Flow Matching 生成动作是多步去噪得到的完整轨迹。
4.PPO 是单步决策：观察→ 动作→ 奖励→ 更新
PPO：需要随机探索、试错找最优策略。所以通过噪声注入随机性
就有了SDE/Noise两种形式，得到两种动作概率分布

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程配套资料/4.1运行脚本_代码注释/flow_sde_vs_flow_noise.md`（sha `e16176287c7a`）· 1. 背景：Flow Matching 中的噪声策略

RLinf 的具身策略（如 OpenPI、LingbotVLA、DexboticPi）采用 **Flow Matching** 进行动作去噪。在强化学习训练中，为了让策略具备探索能力，需要在去噪过程中注入随机噪声。`noise_method` 参数决定了注入噪声的方式：

| `noise_method` | 含义 |
|---|---|
| `flow_ode` | 确定性去噪，无随机噪声（基线） |
| `flow_sde` | 基于时间步的**解析式**随机微分方程噪声 |
| `flow_noise` | 基于**神经网络**的可学习探索噪声 |
| `flow_cps` | 余弦相位偏移噪声（另一种变体） |

两篇对应论文：

---

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程配套资料/4.1运行脚本_代码注释/flow_sde_vs_flow_noise.md`（sha `e16176287c7a`）· 6. 整体架构对比图

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Flow Matching 去噪一步                          │
│                                                                     │
│  输入: x_t (当前动作噪声), t (时间步), state (视觉/语言状态)           │
│                          │                                          │
│                   Transformer 前向传播                               │
│                          │                                          │
│               ┌──────────┴──────────┐                               │
│           x0_pred                suffix_out                         │
│           x1_pred             (动作隐状态)                            │
│               │                    │                                │
│               │           ┌────────┴────────┐                       │
│               │       flow_sde           flow_noise                  │
│               │           │                 │                       │
│               │    σᵢ = f(tᵢ, η)    ExploreNoiseNet(MLP)            │
│               │           │                 │                       │
│               │    x1_w -= σ²δ/2t   x1_w = t-δ (与ODE同)           │
│               │    std = √δ·σᵢ      std = MLP(suffix_out)           │
│               │           │                 │                       │
│               └──────┬────┴─────────────────┘                       │
│                      │                                              │
│        

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/017.第九讲课件.pdf`（sha `8d8f92e57d93`）· 第20页

实验
自动驾驶之心
Dataset
• Nuscenes
1600x900 –> 1600x800
-> 384x192
Quality evaluation.
• FID & FVD.
Multiview consistency evaluation
• KPM (Key Points Matching) score
• pre-trained matching model 计算生
成的图像和真实的图像之间的
matched key points的pairs的数量
Controllability evaluation
• Using pre-trained perception models
• Fg/bg segmentation
• 3D object detection
• Online map construction
Planning evaluation
• Open-loop evaluation metrics for end-to-
end planning
• L2-error & collision rate
Factorization 训练时, 可以随机选取一
个view作为 stitched view.
Factorization 推理时,
• 先定义好 reference views, 对应的
reference views的videos会先用joint
model 产生, 然后再基于生成的
reference videos及历史的context
frames 生成 stitched views的视频.

### 来源：`AI Basics/DeepLearning-master/DL英文.pdf`（sha `702975248b91`）· 第7页

CONTENTS
18.3 Pseudolikelihood . . . . . . . . . . . . . . . . . . . . . . . . . . . 618
18.4 ScoreMatchingandRatioMatching . . . . . . . . . . . . . . . . 620
18.5 DenoisingScoreMatching . . . . . . . . . . . . . . . . . . . . . . 622
18.6 Noise-ContrastiveEstimation . . . . . . . . . . . . . . . . . . . . 623
18.7 EstimatingthePartitionFunction. . . . . . . . . . . . . . . . . . 626
19 Approximateinference 634
19.1 InferenceasOptimization . . . . . . . . . . . . . . . . . . . . . . 636
19.2 ExpectationMaximization . . . . . . . . . . . . . . . . . . . . . . 637
19.3 MAPInferenceandSparseCoding . . . . . . . . . . . . . . . . . 638
19.4 VariationalInferenceandLearning . . . . . . . . . . . . . . . . . 641
19.5 LearnedApproximateInference . . . . . . . . . . . . . . . . . . . 653
20 DeepGenerativeModels 656
20.1 BoltzmannMachines . . . . . . . . . . . . . . . . . . . . . . . . . 656
20.2 RestrictedBoltzmannMachines . . . . . . . . . . . . . . . . . . . 658
20.3 DeepBeliefNetworks . . . . . . . . . . . . . . . . . . . . . . . . . 662
20.4 DeepBoltzmannMachines . . . . . . . . . . . . . . . . . . . . . . 665
20.5 BoltzmannMachinesforReal-ValuedData . . . . . . . . . . . . . 678
20.6 ConvolutionalBoltzmannMachines . . . . . . . . . . . . . . . . . 685
20.7 BoltzmannMachinesforStructuredorSequentialOutputs . . . . 687
20.8 OtherBoltzmannMachines . . . . . . . . . . . . . . . . . . . . . 688
20.9 Back-PropagationthroughRandomOperations . . . . . . . . . . 689
20.10 DirectedGenerat

