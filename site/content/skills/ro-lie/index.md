+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "李群与李代数"
skill_id = "ro-lie"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "SO(3)/SE(3)、hat/vee、指数/对数映射（Rodrigues）、伴随表示"
math = false
source = "sources/content/skills/ro-lie.md"
+++

# 李群与李代数

> **等级**：基础 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-lie`

## 技能概述

SO(3)/SE(3)、hat/vee、指数/对数映射（Rodrigues）、伴随表示

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | Personal User Guide c4cfa4e0683144aabf09ff955a5177be.md | MD |
| LLMs/llm-cookbook | Alexander's personal user guide e12c70a9ad9e4450924c012213e036c5.md | MD |
| Learning/LLMs | Personal User Guide c4cfa4e0683144aabf09ff955a5177be.md | MD |
| Learning/LLMs | Alexander's personal user guide e12c70a9ad9e4450924c012213e036c5.md | MD |
| Learning/LLMs-Interview | Personal User Guide c4cfa4e0683144aabf09ff955a5177be.md | MD |
| Learning/LLMs-Interview | Alexander's personal user guide e12c70a9ad9e4450924c012213e036c5.md | MD |
| LLMs/LLMs | A Systematic Study and Comprehensive Evaluation of ChatGPT on  Benchmark Datasets.pdf | PDF |
| LLMs/LLMs | Summary of ChatGPT GPT-4 Research .pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- It also gives more context and information about you, so people understand why you do things or act a certain way.
- Answering these questions is a quick way to do it.
- Below are more advanced examples.
- Share it with other leads!
- Rick wrote a blog post about it in Dutch.
- The rest of the week I start at around 09:30.
- Before that I'm spending time meditating or playing with my daughter.
- When I'm home I rarely work in the evenings.
- Working from home gives me a lot of focus, and makes it easier to spend the time on deep work being less distracted (this user guide was written on a Tuesday).
- It tells me what to do.
- All the rest comes second.
- It's the center of my communications.
- It's easy for me to turn emails in to-do's.
- If you call me, I'm going to assume it's an emercency.
- And if that's the case, by all means, feel free to call me.
- Give it to me straight.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/09-机器人学中的状态估计/1、第一章/第1讲概述.pdf`（sha `d009db484cb3`）· 第4页

State Estimation for Robotics: a Matrix Lie Group Approach
2020/4/8
状态估计简介
• 本课程内容：
• 状态估计问题的概念、方法和理解
• 三维空间下的状态估计问题
• 矩阵李群与李代数
• 状态估计的应用
• 课程使用的教材：《机器人学中的状态估计》，Tim Barfoot著
• 重点的内容：状态估计理论、李群李代数
• 忽略的内容：连续时间部分
• 在原书基础上补充一些推导过程和前后内容的串讲
• 我会根据自己体验，介绍各部分内容的用处，略过一些复杂的、实用性不大的内容
• 需要时会手推一部分公式
• 请尽可能买一本英文或中文版教材，习题主要来自教材
机器人学中的状态估计 4

