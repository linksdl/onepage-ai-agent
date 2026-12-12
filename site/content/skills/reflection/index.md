+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Reflection"
skill_id = "reflection"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "生成-评审-修正循环、批评信号设计"
math = false
source = "sources/content/skills/reflection.md"
+++

# Reflection

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`reflection`

## 技能概述

生成-评审-修正循环、批评信号设计

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 6.生成回答 Generating_Answers.ipynb | IPYNB |
| LLMs/llm-cookbook | 4. 图像生成应用程序 Image Generation APP.ipynb | IPYNB |
| LLMs/LLMs | 2023年  【100页】从CHAT-GPT到生成式AI(Generative AI)：人工智能新范式，重新定义生产力.pdf | PDF |
| LLMs/LLMs | 41-大模型（LLMs）LLM生成SFT数据方法面.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.5-生成方法串讲.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 3D数字人生成基础.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 2D数字人生成基础.md | MD |
| AI Basics/动手学强化学习 | 基于生成对抗网络与逆向强化学习的机器人汉字笔画书写方法研究_吕骥图.caj | CAJ |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter7/第七章 大模型应用.md`（sha `66741b0f039e`）· 7.3.1 什么是 LLM Agent？

简单来说，大模型Agent是一个以LLM为核心“大脑”，并赋予其自主规划、记忆和使用工具能力的系统。 它不再仅仅是被动地响应用户的提示（Prompt），而是能够：

1. 理解目标（Goal Understanding）： 接收一个相对复杂或高层次的目标（例如，“帮我规划一个周末去北京的旅游行程并预订机票酒店”）。
2. 自主规划（Planning）： 将大目标分解成一系列可执行的小步骤（例如，“搜索北京景点”、“查询天气”、“比较机票价格”、“查找合适的酒店”、“调用预订API”等）。
3. 记忆（Memory）： 拥有短期记忆（记住当前任务的上下文）和长期记忆（从过去的交互或外部知识库中学习和检索信息）。
4. 工具使用（Tool Use）： 调用外部API、插件或代码执行环境来获取信息（如搜索引擎、数据库）、执行操作（如发送邮件、预订服务）或进行计算。
5. 反思与迭代（Reflection & Iteration）： （在更高级的Agent中）能够评估自己的行为和结果，从中学习并调整后续计划。

传统的LLM像一个知识渊博但只能纸上谈兵的图书馆员，而 LLM Agent 则更像一个全能的私人助理，不仅懂得多，还能跑腿办事，甚至能主动思考最优方案。

<div align='center'>
    <p>图7.7 Agent 工作原理</p>
</div>

LLM Agent 通过将大型语言模型的强大语言理解和生成能力与规划、记忆和工具使用等关键模块相结合，实现了超越传统大模型的自主性和复杂任务处理能力，这种能力使得 LLM Agent 在许多垂直领域（如法律、医疗、金融等）都具有广泛的应用潜力，如图7.7所示 Agent 工作原理。

