+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "FAST"
skill_id = "fast-token"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "动作序列 token 化压缩、DCT 变换"
math = false
source = "sources/content/skills/fast-token.md"
+++

# FAST

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`fast-token`

## 技能概述

动作序列 token 化压缩、DCT 变换

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/LLMs-Interview | 26-Token Merging Your ViT But Faster.pdf | PDF |
| LLMs/llm-cookbook | 2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md | MD |
| LLMs/llm-cookbook | 2.语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.ipynb | IPYNB |
| LLMs/LLMs | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf | PDF |
| LLMs/LLMs | 10-Fast and Memory-Efficient Exact Attention.pdf | PDF |
| AI Basics/动手学深度学习 | Redmon 和 Farhadi - 2016 - YOLO9000 Better, Faster, Stronger.pdf | PDF |
| AI Basics/动手学深度学习 | Ren 等。 - 2015 - Faster R-CNN towards real-time object detection w.pdf | PDF |
| AutoDrive/01-感知与融合 | 2.1-FastBEV算法详解.pdf | PDF |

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

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/4.1 online RL+vla代码实战.pdf`（sha `2d46790ae8d3`）· 第9页

r
具身智能之心
PI0-FAST前置学习
DCT Tokenization 是一种将整段动作序列用频率信息表达的token 化方法，它能更有效地压缩和建模连续动作序列
其实本质上就是期望去除震荡噪声（即高频信息），保留低频信息
BPE每一步都将最常见的一对相邻数据单位替换为该数据中没有出现过的一个新单位，反复迭代直到满足停止条件

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大小脑算法综述/VLA综述/2507.10672v1.pdf`（sha `b2e2935fb30a`）· 第13页

Vision Language Action Models a Review
Figure 8: This mind map presents the principal classes of vision encoders, language encoders, and action decoders employed
in state-of-the-art VLA models. Only those encoder and decoder classes that are utilized by at least three different models are
visualized, highlighting prevailing architectural trends across the VLA literature. The taxonomy categorizes representative models
under each component family based on their dominant backbone; for example, ViT variants (such as; CLIP, SigLIP, DINOv2)
and CNNs for vision encoding, LLaMA/Vicuna, T5-base, Qwen, and GPT-based models for language encoding, and diffusion or
autoregressive transformers, MLP, and general Token predictors for action decoding. It should be noted that some models are listed
under multiple encoder categories due to hybrid or fused architecture designs. For instance, models such as HybridVLA, OpenVLA,
and DexGraspVLA appear under both SigLIP and DINOv2, as they integrate features from both backbones to enhance visual
grounding and downstream task performance. This fusion-based design supports improved generalization, multi-view robustness,
and more flexible multimodal alignment.
Language encoders show similar architectural diversity.
LLaMA and Vicuna-based language encoders are widely
usedinmodelssuchasRevLA,OpenVLA,andHybridVLA
for instruction understanding and zero-shot reasoning. T5-
style models appear in VIMA, Octo, and FLARE, offering
flexibleencoder-decoderstructu

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/1.1 VLA模型概述bak.pdf`（sha `6d90250e72e1`）· 第16页

具身智能之心
视觉-语言-动作模型 (VLA)
16
OpenVLA 2024.6
• Transformer 架构
• 全开源
𝝅0  2024.10
• 基于Flow的动作专家
• 支持移动操纵
• FAST tokenizer
HELIX
Sys2
Infrequent
V-L
Semantic
Reasoning
7B VLM
Sys1
Fast
Reactive
Control
80M transformer
latent vector
HELIX 2025.2
• Transformer 架构
• 完整的上半身控制 (35个自由度)
• 多机器人协作
G0 Plus 2026.1
• 开放世界推理和闭环控制
的双系统

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/1.2 VLA训练范式-模仿学习30min.pdf`（sha `fdb2c8194c2d`）· 第4页

具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)
4
OpenVLA 2024.6
• Transformer 架构
• 全开源
𝝅0  2024.10
• 基于Flow的动作专家
• 支持移动操纵
• FAST tokenizer
HELIX
Sys2
Infrequent
V-L
Semantic
Reasoning
7B VLM
Sys1
Fast
Reactive
Control
80M transformer
latent vector
HELIX 2025.2
• Transformer 架构
• 完整的上半身控制 (35个自由度)
• 多机器人协作
G0 Plus 2026.1
• 开放世界推理和闭环控制
的双系统

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/4.1 online RL+vla代码实战.pdf`（sha `2d46790ae8d3`）· 第13页

r
具身智能之心
PI0.5精华解读
预训练目的：使模型适应不同的机器人任务首先在异构任务数据上进行预训练(所接触的训练样本中有97.6% 不是用“移动机器人在家庭中执行任务”的数据
所有的任务，包括带有机器人动作的任务，都用离散token 表示，可以使用FAST 的token 化来训练。
后训练：目的：使其专门用于移动操作然后通过低层动作数据和高层“语义动作”标签（如“拿起菜板”或“整理枕头”）对其进行微调，专注于移动操作任务。
将模型调整为具有一个动作专家（action expert），与PI0 一样，以便既能以更细的粒度表示动作，
又能为实时控制提供更高效的推理。
推理：分层架构推理
在运行时，每一步推理中，模型首先预测当前应执行的语义子任务（根据任务结构和场景语义做出决策），
然后再预测低层VLA 的action chunk来执行语义子任务。

