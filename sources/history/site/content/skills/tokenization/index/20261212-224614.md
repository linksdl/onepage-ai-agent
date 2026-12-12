+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "分词与词表"
skill_id = "tokenization"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "BPE/SentencePiece、token 成本、中文词表设计"
math = false
source = "sources/content/skills/tokenization.md"
+++

# 分词与词表

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`tokenization`

## 技能概述

BPE/SentencePiece、token 成本、中文词表设计

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf | PDF |
| Learning/LLMs | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf | PDF |
| LLMs/llm-cookbook | 2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md | MD |
| LLMs/llm-cookbook | 2.语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.ipynb | IPYNB |
| LLMs/LLMs | 57-LLMs Tokenizer 篇.pdf | PDF |
| Learning/LLMs | 2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md | MD |
| Learning/LLMs-Interview | 02-Tokenizer与Embedding.pdf | PDF |
| Learning/LLMs-Interview | 02-Tokenizer与Embedding.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 宁静致远 2023年09月29日 12:24
- 一、为什么需要 构建中文tokenization？
- 大语言模型 百家争鸣趋势，但是 从 根本来看，主要 以 基于llama家族的模型 和 基于glm家族的模型为主。
- 目前大多数 LLMs 还是以 基于llama家族的模型 为主，然而 原始基于llama家族的模型 主要训练语料为 英文语
- 料，中文语料占比较少，直接导致，基于llama家族的模型 对于 中文的支持不太友好。
- 那么有什么办法 能够 解决 基于llama家族的模型 对于 中文的支持不太友好 问题呢？
- 本文利用 《斗破苍穹》作为语料，介绍 从 扩充vocab里面的词以对中文进行token化。
- 上文摘取 部分 《斗破苍穹》 原始数据，从 数据中可以看出，数据中包含 大量换行 和 无效内容，所以需要对
- 《斗破苍穹》 原始数据 进行预处理，将每一行转化为一句或多句话，同时过滤掉 换行 和 无效内容。
- 又一次上架了，这次比上次还激动，甚至激动到了上传了章节却不知道发出来的地步。
- 尴尬，关于新书，上架前成绩好得有些出乎土豆的意料，对于这份厚硕的成绩，土豆心里
- 还真有几分惶恐与忐忑，虽说曾经有人说土豆是刷出来的数据，对于这些留言，我也并未太过
- 在意，别的我不知道，我唯一能知道的，就是人在做，天在看！
- 究竟刷没刷，自己心中有杆秤就能衡量，问心无愧，何惧留言？
- 呵呵，在这里很感谢赐予土豆这种厚硕成绩的诸位书友，真的，很感谢你们。
- if "===" in d or len(d) == 0 or d == "《斗破苍穹》来自:":

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
