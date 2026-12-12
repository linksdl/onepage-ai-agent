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
