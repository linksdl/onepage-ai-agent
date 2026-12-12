+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ViT"
skill_id = "vit"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "ViT/Swin/ConvNeXt 骨干、MAE/DINOv2 自监督预训练"
math = false
source = "sources/content/skills/vit.md"
+++

# ViT

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`vit`

## 技能概述

ViT/Swin/ConvNeXt 骨干、MAE/DINOv2 自监督预训练

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 26-YOUR VIT BUT FASTER.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.1-大语言模型-vit-clip-llava.pdf | PDF |
| Learning/LLMs | 26-YOUR VIT BUT FASTER.pdf | PDF |
| Learning/LLMs-Interview | 29-ViT An Image is Worth 16x16 Words.pdf | PDF |
| Learning/LLMs-Interview | 26-Token Merging Your ViT But Faster.pdf | PDF |
| LLMs/LLMs | 28-Swin Transformer Hierarchical Vision Transformer using Shifted Windows.pdf | PDF |
| Learning/LLMs | 28-Swin Transformer Hierarchical Vision Transformer using Shifted Windows.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- The introduction of transformers (Vaswani et al.
- The reason for this trend is simple: efﬁciency.
- In this work, we present Token Merging (ToMe) to combine tokens, rather than prune them.
- Efﬁcient Transformers.
- Some focus on faster attention (Choromanski et al.
- While plenty of works prune tokens, very few combine them.
- GroupViT (Xu et al.
- TokenLearner (Ryoo et al.
- Token Pooling (Marin et al.
- Our goal is to insert a token merging module into an existing ViT (Dosovitskiy et al.
- In each block of a transformer, we merge tokens to reduce by r per layer.
- Importantly, we reduce rL tokens regardless of the image’s content.
- Before merging similar tokens, we must ﬁrst deﬁne what “similar” means.
- Figure 1: Token Merging.
- Luckily, transformers natively solve this problem with QKV self-attention (Vaswani et al.
- Thus, we use a dot product similarity metric (e.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20230420-国内首个BEV感知全栈系列学习教程/7.国内首个BEV感知全栈系列学习教程/第2章、BEV感知算法基础模块讲解/009.BEV感知算法基础模块讲解PPT.pdf`（sha `0e621fe35b4c`）· 第28页

BEV感知中的Transformer：SwinTransformer
自动驾驶之心
 什么是ViT？
➢ 对于整张图做self-attention
➢ 一直保持16倍下采样
 什么是Swin Transformer？
➢ 在window内部做self-attention
➢ 层级结构，类似FPN，抽取不同
层次的视觉特征，使其更适合分
割检测等任务。有一个分辨率逐
渐降低的过程，分别是4倍，8倍，
16倍下采样

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第1章、并行处理与GPU体系架构/1_第一章课件 并行处理、GPU体系架构与课程简介.pdf`（sha `181974884d54`）· 第11页

课程框架
Chapter 6: 实战: 部署分类器(CNN与Transformer的比较)
• 6.1 经典分类器的部署以及优化
• CNN (ResNet, VGG, EfficientNet, EfficientNetV2, ConvNeXt)
• Transformer (ViT, DeepViT, Swin Transformer, )
• CNN + Transformer (CvT, PiT, MobileViT, Cross-ViT)
• 6.2 模型瓶颈分析
• 分析影响计算密度的因素
• 分析感受野和kernel size的关系
• 深入理解attention并优化
• 6.3 Transformer部署优化
• Overlapping patch embedding
• layerNorm -> BatchNorm
• Faster QKV generation
• Optimzied Softmax

### 来源：`AutoDrive/01-感知与融合/20230908-首个基于Transformer的分割检测+视觉大模型视频课程/8.首个基于Transformer的分割检测 视觉大模型视频课程/五、Transformer分割方法在大模型与开放场景中的应用/1_五、 分割方法在大模型与开放场景中的应用PPT.pdf`（sha `8514fd8aa207`）· 第28页

视觉基础模型介绍
自动驾驶之心
研究动机：
1，使用原始的ViT 模型来探究Mask Image Modeling 在大
规模数据预训练上的效果。
2，研究发现使用75% masking的策略 也能取得比较好的
预训练效果。
3，原始的ViT 本身就是一个可以扩展的视觉大模型。

### 来源：`AutoDrive/01-感知与融合/20230908-首个基于Transformer的分割检测+视觉大模型视频课程/国内首个基于Transformer的分割检测+视觉大模型课程.pdf`（sha `607c556393b0`）· 第3页

为此 ， 在深⼊调研 ⼤ 家 的 需 求 后 ，我 们 选 择 了 ⾏ 业 主 流 的 Vision Transformer 感知的基础及应⽤算
法， 其 内容主要包 括 基 于 ViT的 分 割 、 检 测 、 ⼤ 模 型 、 以 及 在 ⾃ 动 驾驶感知的应⽤等。 从 0到 1为⼤家详
细展 开 ⽹络结构设 计 、 算 法 优 化 、实 战 等 ⽅ ⽅ ⾯ ⾯ ， 内 容 ⾮ 常 详 细 ， 梳理整个领域⼀些通⽤的设计原则
以及 研 究进展，紧 跟 22年 以 后 的 ⼀些 新 的 ⽅ 法 与 研 究 热 点 问 题 。 紧密结合实战，帮助⼤家更好地理解
算法 的 实现细节， 系 统 和 全 ⾯ 地 介绍 基 于 Transformer 的 分 割 与 检 测模型。 这 是 国 内⾸⻔完整 的 视 觉
Transformer理 论 与 实 战 教 程 ， ⼀ 骑 绝 尘 ！ 特 别 适 合刚⼊⻔的 ⼩ ⽩ 以 及 需 要 在业 务 上 从 事 ⾃ 动 驾 驶 感
知或 图 像算法的同 学 ， 也 很 适 合 想要 系 统 地 了 解 新 ⽅ 向 的 其 他 ⽅ 向 从 业⼈员。
课程 ⼤ 纲如下：

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/010.第五讲课件.pdf`（sha `72c86dc79390`）· 第29页

方法
自动驾驶之心
[29] BEIT V2: Masked Image Modeling with Vector-Quantized Visual Tokenizers
• 这里的l2-norm 出自于[34] ViT-vqgan 主要是提升codebook的利用率

