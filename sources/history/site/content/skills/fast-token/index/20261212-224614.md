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
