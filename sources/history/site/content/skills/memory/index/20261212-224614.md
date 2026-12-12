+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "记忆与上下文管理"
skill_id = "memory"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "分层记忆、上下文压缩、会话状态持久化、CoALA 四类记忆（工作=窗口/情节=轨迹/语义=事实图谱/程序=SOP）、失效治理（被取代/陈旧/幻觉污染、级联溯源清理）"
math = false
source = "sources/content/skills/memory.md"
+++

# 记忆与上下文管理

> **等级**：进阶 ｜ **子领域**：记忆与知识 ｜ **技能 ID**：`memory`

## 技能概述

分层记忆、上下文压缩、会话状态持久化、CoALA 四类记忆（工作=窗口/情节=轨迹/语义=事实图谱/程序=SOP）、失效治理（被取代/陈旧/幻觉污染、级联溯源清理）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3. 储存 Memory.md | MD |
| LLMs/llm-cookbook | 3.储存  Memory.ipynb | IPYNB |
| LLMs/LLMs | 10-Fast and Memory-Efficient Exact Attention.pdf | PDF |
| AI Basics/动手学深度学习 | Hochreiter 和 Schmidhuber - 1997 - Long Short-Term Memory.pdf | PDF |
| Learning/LLMs | 3. 储存 Memory.md | MD |
| Learning/LLMs | 3.储存  Memory.ipynb | IPYNB |
| Learning/LLMs-Interview | 3. 储存 Memory.md | MD |
| Learning/LLMs-Interview | 3.储存  Memory.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 在与语言模型交互时，你可能已经注意到一个关键问题：它们并不记忆你之前的交流内容，这在我们构建一些应用程序（如聊天机器人）的时候，带来了很大的挑战，使得对话似乎缺乏真正的连续性。
- 因此，在本节中我们将介绍 LangChain 中的储存模块，即如何将先前的对话嵌入到语言模型中的，使其具有连续对话的能力。
- 当使用 LangChain 中的储存(Memory)模块时，它旨在保存、组织和跟踪整个对话的历史，从而为用户和模型之间的交互提供连续的上下文。
- LangChain 提供了多种储存类型。
- 其中，缓冲区储存允许保留最近的聊天消息，摘要储存则提供了对整个对话的摘要。
- 实体储存则允许在多轮对话中保留有关特定实体的信息。
- 这些记忆组件都是模块化的，可与其他组件组合使用，从而增强机器人的对话管理能力。
- 储存模块可以通过简单的 API 调用来访问和更新，允许开发人员更轻松地实现对话历史记录的管理和维护。
- 此次课程主要介绍其中四种储存模块，其他模块可查看文档学习。
- - 对话缓存储存 (ConversationBufferMemory）
- - 对话缓存窗口储存 (ConversationBufferWindowMemory）
- - 对话令牌缓存储存 (ConversationTokenBufferMemory）
- - 对话摘要缓存储存 (ConversationSummaryBufferMemory）
- 在 LangChain 中，储存指的是大语言模型（LLM）的短期记忆。
- 那是因为LLM训练好之后 (获得了一些长期记忆)，它的参数便不会因为用户的输入而发生改变。
- 当用户与训练好的LLM进行对话时，LLM 会暂时记住用户的输入和它已经生成的输出，以便预测之后的输出，而模型输出完毕后，它便会“遗忘”之前用户的输入和它的输出。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
