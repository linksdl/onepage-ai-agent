+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "驾驶基础模型"
skill_id = "driving-fm"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Driving Foundation Model、大规模多城预训练"
math = false
source = "sources/content/skills/driving-fm.md"
+++

# 驾驶基础模型

> **等级**：高阶 ｜ **子领域**：端到端与学习范式 ｜ **技能 ID**：`driving-fm`

## 技能概述

Driving Foundation Model、大规模多城预训练

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 6. 训练过程 Training process.ipynb | IPYNB |
| LLMs/llm-cookbook | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| LLMs/LLMs | Movie Gen- A Cast of Media Foundation Models.pdf | PDF |
| AutoDrive/03-规划控制与预测 | Strategic decision making for automated driving on two-lane, one way roads using model predictive control.pdf | PDF |
| Learning/03-规划控制与预测 | Strategic decision making for automated driving on two-lane, one way roads using model predictive control.pdf | PDF |
| Learning/LLMs | 6. 训练过程 Training process.ipynb | IPYNB |
| Learning/LLMs | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| Learning/LLMs-Interview | 6. 训练过程 Training process.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Imagine a blue emu swimming through the ocean.
- Language Models (LLMs) (Dubey et al.
- We present Movie Gen, a cast of media generation foundation models.
- Our models are pre-trained on internet scale image, video, and audio data.
- Prompt: Biker racing through the streets of Los Angeles.
- Figure 1 Examples of the different capabilities of Movie Gen.
- To enable future benchmarking, we publicly release two benchmarks —Movie Gen Video Bench (Section 3.
- Movie Gen Audio Bench (Section 6.
- The model and training recipe are outlined in Section 6.
- Figure 2 Training recipe for Movie Gen Video.
- Our training recipe is illustrated in Figure 2.
- We use the Flow Matching training objective (Lipman et al.
- Taking sampled noise and all provided conditioning as input, our generative model produces an output latent.
- We illustrate the overview of the joint image and video generation pipeline in Figure 3.
- Spatial Upsampler can further increase the spatial resolution to produce a video in full HD 1080p resolution.
- This document has been downloaded from Chalmers Publication Library (CPL).

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/预习资料/OpenDriveVLA.pdf`（sha `fc23d54df60c`）· 第1页

OpenDriveVLA: Towards End-to-end Autonomous Driving with
Large Vision Language Action Model
Xingcheng Zhou 1 * Xuyuan Han 1 Feng Yang 1 Yunpu Ma 2 Alois C. Knoll 1
1Technical University of Munich 2Ludwig Maximilian University of Munich
Figure 1. OpenDriveVLA leverages open-source pre-trained language foundation models to generate driving actions conditioned on 3D
environmental perception, ego vehicle states, and driver commands. It achieves leading performance in both open-loop planning and
driving-related question answering, demonstrating its proficiency in driving action planning and scene understanding.
Abstract
We present OpenDriveVLA, a Vision-Language Action
(VLA) model designed for end-to-end autonomous driving.
OpenDriveVLA builds upon open-source pre-trained large
Vision-Language Models (VLMs) to generate reliable driv-
ing actions, conditioned on 3D environmental perception,
ego vehicle states, and driver commands. To bridge the
modality gap between driving visual representations and
language embeddings, we propose a hierarchical vision-
language alignment process, projecting both 2D and 3D
structured visual tokens into a unified semantic space. Be-
sides, OpenDriveVLA models the dynamic relationships be-
tween the ego vehicle, surrounding agents, and static road
elements through an autoregressive agent-env-ego interac-
*Corresponding author: xingcheng.zhou@tum.de
tion process, ensuring both spatially and behaviorally in-
formed trajectory planning. Extensive experi

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大小脑算法综述/具身导航综述/2505.01458v1.pdf`（sha `9ca3c45eba10`）· 第2页

2 • Wong Lik Hang Kenny, Xueyang Kang, Kaixin Bai, and Jianwei Zhang
in robotic navigation and manipulation in Embodied AI, highlighting the role of physics simulators. It offers
detailed insights into the functional properties of simulators, alongside an analysis of associated tasks, datasets,
evaluation metrics, and cutting-edge methodologies. This equips researchers with insights to select tools tailored
to their needs.
Fig. 1. Timeline illustrating the evolution of navigation (top) and manipulation (bottom) research in Embodied AI from
2019 onward. It highlights key methodologies—including Explicit and Latent memory, Foundation Model, World Model,
Reinforcement Learning (RL), Imitation Learning (IL), Diffusion Policy (DP), and Vision-Language-Action (VLA) approaches—
and benchmark datasets. Benchmarks provide a foundation for training and evaluating agents, and the introduction of new
benchmarks often inspires innovative methods, which together advance the field.
As illustrated in Figure 1, navigation and manipulation have undergone rapid advancements since 2019. Both
areas have seen significant progress, driven by a growing interest in data-driven approaches. The evolution
in navigation and manipulation accelerated between 2020 and 2022. The introduction of large-scale datasets
[42, 44, 92, 100, 118, 147, 149, 181], including those with extensive demonstration data, enabled better model
generalization through imitation learning [49, 58, 94, 122, 186]. From 2022 onward, t

