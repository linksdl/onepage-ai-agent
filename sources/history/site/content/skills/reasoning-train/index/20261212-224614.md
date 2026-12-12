+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "推理模型训练"
skill_id = "reasoning-train"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "CoT 蒸馏、test-time scaling 训练范式、R1 四阶段对齐、PRM vs ORM、安全与推理解耦"
math = false
source = "sources/content/skills/reasoning-train.md"
+++

# 推理模型训练

> **等级**：高阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`reasoning-train`

## 技能概述

CoT 蒸馏、test-time scaling 训练范式、R1 四阶段对齐、PRM vs ORM、安全与推理解耦

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 19-Scaling Language Models  Methods, Analysis.pdf | PDF |
| LLMs/LLMs | 16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Scaling diffusion policy in transformer to 1 billion parameters for robotic manipulation.pdf | PDF |
| Learning/LLMs | 19-Scaling Language Models  Methods, Analysis.pdf | PDF |
| Learning/LLMs | 16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning.pdf | PDF |
| Learning/LLMs-Interview | 17-Pythia A Suite for Analyzing Large Language Models Across Training and Scaling.pdf | PDF |
| Learning/LLMs-Interview | 19-Gopher Scaling Language Models Methods Analysis and Insights from Training Gopher.pdf | PDF |
| LLMs-Re/Transformer专题.pdf | Transformer专题.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Corresponding authors: jack.
- Game (Turing, 1950) cemented the link.
- In October 2018, BERT Large (Devlin et al.
- Transformer model (Vaswani et al.
- In-context learning (Radford et al.
- BitFit (Ben-Zaken et al.
- Recently, Pfeiffer et al.
- Figure 2: Parameter-efﬁcient ﬁne-tuning methods taxonomy.
- Adapters Adapters (Houlsby et al.
- The idea has been widely adopted (Pfeiffer et al.
- For example, LeTS (Fu et al.
- Why add parameters?
- Adaptation or LoRa (Hu et al.
- UniPELT (Section 11.
- Finally, S4 (Section 11.
- Diffusion Policy unstable.

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
