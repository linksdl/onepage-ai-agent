+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Tree-of-Thought"
skill_id = "tot"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "思维树分支搜索、价值评估与回溯、IO/CoT/ToT 推理结构对比、RAP（MCTS 引入 LLM 推理）"
math = false
source = "sources/content/skills/tot.md"
+++

# Tree-of-Thought

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`tot`

## 技能概述

思维树分支搜索、价值评估与回溯、IO/CoT/ToT 推理结构对比、RAP（MCTS 引入 LLM 推理）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 1. 简介 Introduction.md | MD |
| LLMs/llm-cookbook | 5. 基于文档的问答 Question and Answer.md | MD |
| LLMs/LLMs | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf | PDF |
| LLMs/LLMs | 06-Universal Language Model Fine-tuning for Text Classification.pdf | PDF |
| AI Basics/动手学强化学习 | Billard-Grollman2012_ReferenceWorkEntry_ImitationLearningInRobots.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | CoT-VLA_Visual_Chain-of-Thought_Reasoning_for_Vision-Language-Action_Models_CVPR_2025_paper.pdf | PDF |
| Learning/LLMs | 1. 简介 Introduction.md | MD |
| Learning/LLMs | 5. 基于文档的问答 Question and Answer.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 欢迎来到**面向开发者的提示工程**部分，本部分内容基于**吴恩达老师的《Prompt Engineering for Developer》课程**进行编写。
- 《Prompt Engineering for Developer》课程是由**吴恩达老师**与 OpenAI 技术团队成员 **Isa Fulford** 老师合作授课，Isa 老师曾开发过受欢迎的 ChatGPT 检索插件，并且在教授 LLM （Large Language Model， 大语言模型）技术在产品中的应用方面做出了很大贡献。
- 她还参与编写了教授人们使用 Prompt 的 OpenAI cookbook。
- 我们希望通过本模块的学习，与大家分享使用提示词开发 LLM 应用的最佳实践和技巧。
- 网络上有许多关于提示词（Prompt， 本教程中将保留该术语）设计的材料，例如《30 prompts everyone has to know》之类的文章，这些文章主要集中在 **ChatGPT 的 Web 界面上**，许多人在使用它执行特定的、通常是一次性的任务。
- 但我们认为，对于开发人员，**大语言模型（LLM） 的更强大功能是能通过 API 接口调用，从而快速构建软件应用程序**。
- 实际上，我们了解到 DeepLearning.
- AI 的姊妹公司 AI Fund 的团队一直在与许多初创公司合作，将这些技术应用于诸多应用程序上。
- 很兴奋能看到 LLM API 能够让开发人员非常快速地构建应用程序。
- 在本模块，我们将与读者分享提升大语言模型应用效果的各种技巧和最佳实践。
- 书中内容涵盖广泛，包括软件开发提示词设计、文本总结、推理、转换、扩展以及构建聊天机器人等语言模型典型应用场景。
- 我们衷心希望该课程能激发读者的想象力，开发出更出色的语言模型应用。
- 随着 LLM 的发展，其大致可以分为两种类型，后续称为**基础 LLM** 和**指令微调（Instruction Tuned）LLM**。
- **基础LLM**是基于文本训练数据，训练出预测下一个单词能力的模型。
- 其通常通过在互联网和其他来源的大量数据上训练，来确定紧接着出现的最可能的词。
- 例如，如果你以“从前，有一只独角兽”作为 Prompt ，基础 LLM 可能会继续预测“她与独角兽朋友共同生活在一片神奇森林中”。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
