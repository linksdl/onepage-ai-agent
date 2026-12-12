+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CoT"
skill_id = "cot"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "zero-shot/few-shot CoT、自洽性、CoT 的适用边界"
math = false
source = "sources/content/skills/cot.md"
+++

# CoT

> **等级**：基础 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`cot`

## 技能概述

zero-shot/few-shot CoT、自洽性、CoT 的适用边界

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 76-思维链 Chain-of-Thought（COT）.pdf | PDF |
| LLMs/LLMs | 77-思维链 Chain-of-Thought（COT）变体篇.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | CoT-VLA_Visual_Chain-of-Thought_Reasoning_for_Vision-Language-Action_Models_CVPR_2025_paper.pdf | PDF |
| Learning/LLMs | 76-思维链 Chain-of-Thought（COT）.pdf | PDF |
| Learning/LLMs | 77-思维链 Chain-of-Thought（COT）变体篇.pdf | PDF |
| Learning/LLMs-Interview | 15-Prompt工程与CoT.md | MD |
| Learning/LLMs-Interview | 15-Prompt工程与CoT.pdf | PDF |
| AI Basics/动手学强化学习 | 18ICLR_ZERO-SHOT VISUAL IMITATION.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 宁静致远 2023年09月29日 13:47
- 思维链（Chain-of-Thought，CoT）：通过让大语言模型（LLM）将一个问题拆解为多个步骤，一步一步分析，
- 需指出，针对复杂问题，LLM直接给出错误答案的概率比较高。
- eg: 在一个算术词题的解答中,会给出每一步的计算过程,而不仅仅只给出最终答案。
- 三、思维链提示 与 标准的提示学习方法有什么不同?
- 与只给出最终输出的标准提示学习不同,“思维链提示”提供了从输入到输出的完整推理路径。
- 当语言模型足够大时,这种提示方法可以显著提升它们在需要多步推理的任务上的表现,尤其是在标准提示效果不
- 这为进一步增强语言模型的复杂推理能力提供了一条新的思路。
- 四、思维链提示 为什么可以提高语言模型的复杂推理能力?
- "思维链提示"可以提高语言模型复杂推理能力的优势主要体现在以下几个方面:
- • 思维链的本质：利用模型的生成能力和涌现能力，来解决一些复杂或特殊的问题；即将复杂任务拆解为多个
- 简单的子任务，它指的是一个思维过程中的连续逻辑推理步骤或关联的序列，是思维过程中一系列相互关联
- 思维链通常用于解决问题、做决策或进行推理。
- 织思维，将复杂的问题分解为更简单的步骤或概念，从而更好地理解和解决问题。
- 思维链可以将多步推理任务分解成多个简单的子任务,降低问题难度。
- 思维链为每一推理步骤提供了语言表达,示范了如何逐步推理。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
