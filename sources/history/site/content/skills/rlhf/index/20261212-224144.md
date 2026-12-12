+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RLHF"
skill_id = "rlhf"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "偏好数据、奖励建模、PPO 对齐训练、RLAIF/Constitutional AI、对齐税"
math = false
source = "sources/content/skills/rlhf.md"
+++

# RLHF

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`rlhf`

## 技能概述

偏好数据、奖励建模、PPO 对齐训练、RLAIF/Constitutional AI、对齐税

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 37-大模型（LLMs）强化学习——RLHF及其变种面.pdf | PDF |
| Learning/LLMs | 37-大模型（LLMs）强化学习——RLHF及其变种面.pdf | PDF |
| Learning/LLMs-Interview | 11-RLHF与对齐.md | MD |
| Learning/LLMs-Interview | 11-RLHF与对齐.pdf | PDF |
| AI Basics/动手学强化学习 | 第12章-PPO算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | PPO (v3).pdf | PDF |
| LLMs-Re/LLMs 面试之Langchain专题.pdf | LLMs 面试之Langchain专题.pdf | PDF |
| Learning/AI-Agents-in-Depth-zh-CN.pdf | AI-Agents-in-Depth-zh-CN.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 大模型（LLMs）强化学习——RLHF及其变种面
- 宁静致远 2024年01月27日 20:47
- 一、介绍一下 LLM的经典预训练Pipeline？
- • 大模型（LLMs）强化学习——RLHF及其变种面
- • 一、介绍一下 LLM的经典预训练Pipeline？
- 1 具体介绍一下 预训练（Pre-training）？
- • 三、有监督微调（Supervised Tinetuning）篇
- 1 具体介绍一下 有监督微调（Supervised Tinetuning）？
- 2 有监督微调（Supervised Tinetuning）的训练数据格式是什么样？
- 3 预训练（Pre-training） vs 有监督微调（Supervised Tinetuning）区别？
- 1 简单介绍一下 对齐（Alignment）？
- 2 如何在在预训练好的模型上进行有监督微调？
- 3 如何在有监督微调模型基础上创建一个RM模型？
- 4 如何基于RM模型使用PPO算法微调SFT模型？
- 5 instructGPT的原理，讲讲rlhf和reward？
- 2 LLaMA 2 中 Margin Loss 的 实现逻辑？

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
