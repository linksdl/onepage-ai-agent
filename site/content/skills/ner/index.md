+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "命名实体识别"
skill_id = "ner"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "序列标注、嵌套实体与少样本抽取"
math = false
source = "sources/content/skills/ner.md"
+++

# 命名实体识别

> **等级**：进阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`ner`

## 技能概述

序列标注、嵌套实体与少样本抽取

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| LLMs/llm-cookbook | 4.评估一个扩散模型 Evaluating a Diffusion Model.ipynb | IPYNB |
| LLMs/LLMs | 2023年  【100页】从CHAT-GPT到生成式AI(Generative AI)：人工智能新范式，重新定义生产力.pdf | PDF |
| LLMs/LLMs | Sparks of Artificial General Intelligence.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | Diffusion Planner.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 3.2-Carplanner.pdf | PDF |
| AI Basics/动手学计算机视觉 | 6-corner-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 6-corner-notebook-checkpoint.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Though promising, current learning-based planning methods still face several limitations.
- In this study, we discover that diffusion model (Ho et al.
- Its ability to model complex data distributions (Chi et al.
- Rule-based Planner.
- Learning-based Planner.
- Existing methods add extra training losses (Bansal et al.
- Diffusion-based Methods Used in Related Domain.
- There are also studies targeting planning (Hu et al.
- Unlike open-loop planning (Caesar et al.
- Diffusion Probabilistic Models (Sohl-Dickstein et al.
- • 首篇在nuPlan超越模仿学习、规则方案的RL-based planner
- • PLUTO中的rule-based筛选器应用到了训练中
- • 朴素世界模型+planner模型结合的方案
- • Mode可变自回归：轨迹稳定性差
- • 位置，朝向，速度，bbox，时间戳，类型
- • 每个polyline有��个lane，每个lane有左边界、中点、右边界三个点，共3��个点

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
