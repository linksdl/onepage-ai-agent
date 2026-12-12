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
