+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "混合精度训练"
skill_id = "pt-amp"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "FP16/BF16、GradScaler、loss scaling、FP8 训练（E4M3/E5M2、细粒度分块缩放、DeepSeek-V3）"
math = false
source = "sources/content/skills/pt-amp.md"
+++

# 混合精度训练

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`pt-amp`

## 技能概述

FP16/BF16、GradScaler、loss scaling、FP8 训练（E4M3/E5M2、细粒度分块缩放、DeepSeek-V3）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 49-图解分布式训练（五） —— AMP混合精度训练 详细解析.pdf | PDF |
| Learning/LLMs | 49-图解分布式训练（五） —— AMP混合精度训练 详细解析.pdf | PDF |
| LLMs/llm-cookbook | 6. 训练过程 Training process.ipynb | IPYNB |
| LLMs/llm-cookbook | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| LLMs/LLMs | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | AI视频训练与微调技术.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 训练数据集与性能评测.md | MD |
| AI Basics/动手学深度学习 | 第十二章_网络搭建及训练.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 图解分布式训练（五） —— AMP混合精度训练 详细解析
- 宁静致远 2023年09月29日 11:36
- 6版本今天发布了，带来的最大更新就是自动混合精度。
- Stable release of automatic mixed precision (AMP).
- 可见自动混合精度正是PyTorch 1.
- 一、什么是自动混合精度训练(AMP)
- 我们知道神经网络框架的计算核心是Tensor，也就是那个从scaler -> array -> matrix -> tensor 维度一路丰富过来
- 在PyTorch中，我们可以这样创建一个Tensor：
- 可以看到默认创建的tensor都是FloatTensor类型。
- 而在PyTorch中，一共有10种类型的tensor：
- 由此可见，默认的Tensor是32-bit floating point，这就是32位浮点型精度的Tensor。
- 自动混合精度的关键词有两个：自动、混合精度。
- 混合精度预示着有不止一种精度的Tensor，那在PyTorch的AMP模块里是几种呢？
- • 如何在PyTorch中使用自动混合精度？
- 自动预示着Tensor的dtype类型会自动变化，也就是框架按需自动调整tensor的dtype（其实不是完全自动，有些
- amp 的名字意味着这个功能只能在cuda上使用，事实上，这个功能正是NVIDIA的开发人员贡献到

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/20 3.2_Qwen2-VL.pdf`（sha `ec4eaae5d8e2`）· 第12页

 大模型训练的挑战：
➢ 随着大模型参数和数据量的增加，单机资源有限，无法满足算力与内存需求
 分布式训练概述：
➢ 定义：将训练任务拆分为子任务，并行分配至多设备：
➢ 目的：加速计算，提升训练速度
➢ 总训练速度 ∝ 单设备计算速度 × 计算设备总量 × 多设备加速比
 分布式训练的主要挑战：
➢ 计算墙：计算能力不足以支持大模型训练
• 单设备计算速度∝芯片的运算速度 × 数据 I/O能力
• 优化手段：混合精度训练、算子融合、梯度累加等
➢ 显存墙：单设备内存可能无法存储完整模型参数
➢ 通信墙：设备间频繁的参数传输与同步是瓶颈
• 分布式训练并行策略主要目标就是提升分布式训练系统中的多设备加速比
分布式训练基础回顾
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/29 3.6_本章总结.pdf`（sha `e2d471513907`）· 第3页

本章总结
 Video-LLaVA：
➢ 如何对齐图像与视频表示？
• 共享投影层
• 联合训练
 Qwen2-VL：
➢ 如何处理不同分辨率的图像与视频？
• Naive Dynamic Resolution
➢ 如何编码时间与空间维度？
• M-RoPE
 分布式训练的基础回顾：
➢ 并行训练：
• 数据并行
• 模型并行：
• 混合并行
➢ 混合精度训练
➢ ZeRO
 X-InstructBLIP：
➢ 如何用统一的框架对齐音频、3D、视频等多种模态？
➢ X-Instruct与X-LLaVA-style的输入投影有什么区别？
 MiniCPM-V：
➢ 如何设计高知识密度的端侧模型？
➢ 深层对齐 vs 浅层对齐
➢ 不同分辨率的高清图像如何编码？
➢ 训练的三个阶段如何训练，使用什么样的数据？
➢ 如何在端侧对模型进行内存与速度的优化？
 Florence2：
➢ 如何统一各类传统的视觉任务？
➢ 特殊任务如检测框、四边形、多边形如何表示？

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_robotics/drl_grasp/1802.01561.pdf`（sha `a6314455ae8d`）· 第18页

IMPALA: Importance Weighted Actor-Learner Architectures
Parameter Value
Image Width 96
Image Height 72
Action Repetitions 4
Unroll Length (n) 100
Reward Clipping
- Single tasks [-1, 1]
- DMLab-30, including experts See Figure D.1
Discount (γ) 0.99
Baseline loss scaling 0.5
RMSProp momentum 0.0
Experience Replay (in Section 5.2.2 )
- Capacity 10,000 trajectories
- Sampling Uniform
- Removal First-in-ﬁrst-out
Table D.3. Fixed model hyperparameters across all DeepMind Lab experiments.

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_robotics/drl_grasp/1802.01561.pdf`（sha `a6314455ae8d`）· 第22页

IMPALA: Importance Weighted Actor-Learner Architectures
Parameter Value
Image Width 84
Image Height 84
Grayscaling Yes
Action Repetitions 4
Max-pool over last N action repeat frames 2
Frame Stacking 4
End of episode when life lost Yes
Reward Clipping [-1, 1]
Unroll Length (n) 20
Batch size 32
Discount (γ) 0.99
Baseline loss scaling 0.5
Entropy Regularizer 0.01
RMSProp momentum 0.0
RMSProp ε 0.01
Learning rate 0.0006
Clip global gradient norm 40.0
Learning rate schedule Anneal linearly to 0
From beginning to end of training.
Population based training (only multi-task agent)
- Population size 24
- Start parameters Same as DMLab-30 sweep
- Fitness Mean capped human normalised scores
(∑ l min [1, (st −rt)/(ht −rt)]) /N
- Adapted parameters Gradient clipping threshold
Entropy regularisation
Learning rate
RMSProp ε
Table G.1. Hyperparameters for Atari experiments.
References
Bertsekas, D. P. and Tsitsiklis, J. N. Neuro-Dynamic Programming. Athena Scientiﬁc, 1996.
Dayan, P. and Sejnowski, T. J. TD(λ) converges with probability 1. Machine Learning, 14(1):295–301, 1994. doi:
10.1023/A:1022657612745.
Jaderberg, M., Dalibard, V., Osindero, S., Czarnecki, W. M., Donahue, J., Razavi, A., Vinyals, O., Green, T., Dunning, I.,
Simonyan, K., Fernando, C., and Kavukcuoglu, K. Population based training of neural networks. CoRR, abs/1711.09846,
2017.
Kushner, H. and Yin, G. Stochastic Approximation and Recursive Algorithms and Applications. Stochastic Modelling and
Applied Probability. Springer 

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大小脑论文学习资料/具身大小脑论文学习资料/VLA+强化/VLA-RL_Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning.pdf`（sha `8016399c5af6`）· 第15页

[86] Zhai, X., Mustafa, B., Kolesnikov, A., Beyer, L.: Sigmoid loss for language image pre-training.
In: Proceedings of International Conference on Computer Vision (ICCV). pp. 11975–11986
(2023) 4
[87] Zhang, H., Wang, Y., Tang, Y., Liu, Y., Feng, J., Dai, J., Jin, X.: Flash-vstream: Memory-based
real-time understanding for long video streams. arXiv preprint arXiv:2406.08085 (2024) 1
[88] Zhang, Z., Zheng, C., Wu, Y., Zhang, B., Lin, R., Yu, B., Liu, D., Zhou, J., Lin, J.: The
lessons of developing process reward models in mathematical reasoning (2025), https:
//arxiv.org/abs/2501.07301 3
[89] Zhang, Z., Zheng, K., Chen, Z., Jang, J., Li, Y., Han, S., Wang, C., Ding, M., Fox, D., Yao, H.:
Grape: Generalizing robot policy via preference alignment. arXiv preprint arXiv:2411.19309
(2024) 2, 7, 8
[90] Zhao, Y., Gu, A., Varma, R., Luo, L., Huang, C.C., Xu, M., Wright, L., Shojanazeri, H., Ott,
M., Shleifer, S., et al.: Pytorch fsdp: experiences on scaling fully sharded data parallel. arXiv
preprint arXiv:2304.11277 (2023) 6
[91] Zhu, H., Yu, J., Gupta, A., Shah, D., Hartikainen, K., Singh, A., Kumar, V., Levine, S.: The
ingredients of real-world robotic reinforcement learning. arXiv preprint arXiv:2004.12570
(2020) 2
[92] Zhu, Y., Wang, Z., Merel, J., Rusu, A., Erez, T., Cabi, S., Tunyasuvunakool, S., Kramár,
J., Hadsell, R., de Freitas, N., Heess, N.: Reinforcement and imitation learning for diverse
visuomotor skills. In: Robotics: Science and Systems (RSS) (2018) 2, 3
[93] Zhu, 

