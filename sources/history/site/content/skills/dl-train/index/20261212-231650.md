+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练范式"
skill_id = "dl-train"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "正则化（Dropout/权重衰减）、优化器选择、过拟合诊断"
math = false
source = "sources/content/skills/dl-train.md"
+++

# 训练范式

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-train`

## 技能概述

正则化（Dropout/权重衰减）、优化器选择、过拟合诊断

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/DeepLearning-master | 7 深度学习中的正则化.pdf | PDF |
| AI Basics/动手学深度学习 | dropout.md | MD |
| AI Basics/动手学深度学习 | dropout_origin.md | MD |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 1.4 VLA训练范式-强化学习 40min.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 1.2 VLA训练范式-模仿学习30min.pdf | PDF |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | translate_Tensorflow+Tutorial.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Tensorflow+Tutorial.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第3页

主要内容
2 多模态大模型的结构范式
3 多模态大模型的训练范式与公开数据集
4
多模态大模型的应用——智能座舱5
课程框架介绍及预期成果展示
多模态大模型的基本概念1
多模态大模型的评估指标
8
多模态大模型的应用——具身智能6
多模态大模型的应用——自动驾驶7

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第15页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)：
• 目的：对齐X-模态与Text模态+position，且不失去预训练的知识
• MM Understation： Input Projector
• MM generation： Input Projector + Output Projector + Modality Generator
• 可训练参数/总参数的比例：约2%
➢ 指令微调(Instruction-tuning/SFT)
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第16页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)：
• 任务：caption
• 损失函数：cross-entropy loss
• 公开数据集：
• 示例：
➢ 指令微调(Instruction-tuning/SFT)
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第17页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)
➢ 指令微调(Instruction-tuning/SFT)：
• 目的：教导模型理解用户指令，并完成所要求的任务(+特殊任务的Token)
• 示例：
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第18页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)
➢ 指令微调(Instruction-tuning/SFT)：
• vs Pretrain-finetune：无需改变模型的参数，就能提升zero-shot的性能
• 多任务学习的新范式
• 公开数据集：
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

