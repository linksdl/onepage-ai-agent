+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "大模型评测"
skill_id = "llm-eval"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "评测集建设、自动化评测（LM Eval Harness/OpenCompass）、基准选择"
math = false
source = "sources/content/skills/llm-eval.md"
+++

# 大模型评测

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`llm-eval`

## 技能概述

评测集建设、自动化评测（LM Eval Harness/OpenCompass）、基准选择

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 6. 评估 Evaluation.md | MD |
| LLMs/llm-cookbook | 5. 检索 Retrieval.md | MD |
| LLMs/LLMs | 12-Harnessing the Power of LLMs in Practice A Survey on ChatGPT and Beyond.pdf | PDF |
| LLMs/LLMs | A Systematic Study and Comprehensive Evaluation of ChatGPT on  Benchmark Datasets.pdf | PDF |
| Learning/LLMs | 6. 评估 Evaluation.md | MD |
| Learning/LLMs | 5. 检索 Retrieval.md | MD |
| Learning/LLMs-Interview | 6. 评估 Evaluation.md | MD |
| Learning/LLMs-Interview | 5. 检索 Retrieval.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 评估是检验语言模型问答质量的关键环节。
- 评估可以检验语言模型在不同文档上的问答效果，找出其弱点。
- 还可以通过比较不同模型，选择最佳系统。
- 此外，定期评估也可以检查模型质量的衰减。
- - 检验LLM应用是否达到了验收标准
- - 分析改动对于LLM应用性能的影响
- 基本的思路就是利用语言模型本身和链本身，来辅助评估其他的语言模型、链和应用程序。
- 我们还是以上一章节的文档问答应用为例，在本章节中讨论如何在 LangChain 中处理和考虑评估的内容。
- 首先，按照 langchain 链的方式构建一个 LLM 的文档问答应用
- chains import RetrievalQA #检索QA链，在文档上进行检索
- document_loaders import CSVLoader #文档加载器，采用csv格式存储
- indexes import VectorstoreIndexCreator #导入向量存储索引创建器
- <td>规格:\n大型 - 尺寸：13.
- <td>规格:\n一般大小 - 高度：9.
- \n\n为什么我们热爱它:\n我们的.
- <td>橙味维生素C泡腾片</td>

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
