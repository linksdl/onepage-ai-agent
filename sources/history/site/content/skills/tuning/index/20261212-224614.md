+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练调参与诊断"
skill_id = "tuning"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "loss 看诊：过拟合、梯度爆炸、学习率策略"
math = false
source = "sources/content/skills/tuning.md"
+++

# 训练调参与诊断

> **等级**：进阶 ｜ **子领域**：工程优化 ｜ **技能 ID**：`tuning`

## 技能概述

loss 看诊：过拟合、梯度爆炸、学习率策略

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 8. 入门注意事项 Consideration on getting started now.md | MD |
| LLMs/llm-cookbook | requirements.txt | TXT |
| LLMs/LLMs | 06-Universal Language Model Fine-tuning for Text Classification.pdf | PDF |
| LLMs/LLMs | 22-Fine-Tuning Language Models from Human Preferences.pdf | PDF |
| AI Basics/动手学深度学习 | fine-tuning_origin.md | MD |
| AI Basics/动手学深度学习 | fine-tuning.md | MD |
| Learning/LLMs | 8. 入门注意事项 Consideration on getting started now.md | MD |
| Learning/LLMs | requirements.txt | TXT |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 好的，你已经上了最后一课，下面将为你介绍一些入门的注意事项、一些实用技巧，以及一些更高级的训练方法。
- 概括地说，首先，你要弄清自己的任务，收集与任务输入和输出相关的数据，并将其结构化。
- 如果你没有足够的数据，也没有问题，只需生成一些数据或使用提示模板来创建更多数据。
- 我建议使用一个 4 亿到 10 亿参数的模型，以了解该模型的性能如何。
- 你应该改变模型的实际数据量，以了解有多少数据会影响模型的走向。
- 然后，你就可以对模型进行评估，看看哪些地方做得好，哪些地方做得不好。
- 最后，你要收集更多的数据，通过评估来改进模型。
- 在此基础上，你现在可以增加任务的复杂度，这样就可以让任务变得更难。
- 然后，你还可以增加模型的大小，以提高在更复杂任务上的性能。
- 在任务微调方面，你已经了解了阅读任务和写作任务。
- 写作任务要难得多，这些任务的范围更广，比如聊天、写邮件、写代码，这是因为模型会产生更多的token。
- 因此，对模型来说，这是一项更难的任务。
- 更难的任务往往需要更大的模型来处理。
- 另一种更难的任务是任务组合，要求模型做一系列事情，而不是只做一项任务。
- 这可能意味着让一个agent灵活地同时做几件事，或者只做一步而不是多步。
- 现在，你对任务复杂度所需的模型大小已经有了一定的了解，基本上也有了运行模型所需的硬件方面的计算要求。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
