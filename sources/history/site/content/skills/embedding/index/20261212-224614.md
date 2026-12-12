+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Embedding"
skill_id = "embedding"
level = "进阶"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "句向量训练、对比目标、指令化 embedding"
math = false
source = "sources/content/skills/embedding.md"
+++

# Embedding

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`embedding`

## 技能概述

句向量训练、对比目标、指令化 embedding

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| LLMs/llm-cookbook | 3.嵌入 Embeddings.ipynb | IPYNB |
| AI Basics/动手学深度学习 | word-embedding-dataset.md | MD |
| AI Basics/动手学深度学习 | subword-embedding_origin.md | MD |
| Learning/LLMs | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| Learning/LLMs | 3.嵌入 Embeddings.ipynb | IPYNB |
| Learning/LLMs-Interview | 02-Tokenizer与Embedding.pdf | PDF |
| Learning/LLMs-Interview | 02-Tokenizer与Embedding.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 让我们一起回顾一下检索增强生成（RAG）的整体工作流程：
- 4 检索增强生成整体流程 </div>
- 前两节课我们讨论了 `Document Loading`（文档加载）和 `Splitting`（分割）。
- 下面我们将使用前两节课的知识对文档进行加载分割。
- html ，可在该网站上下载对应的教程。
- 注意，本章节需要安装第三方库`pypdf`、`chromadb`
- PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.
- 在文档加载后，我们可以使用`RecursiveCharacterTextSplitter`(递归字符文本拆分器)来创建块。
- chunk_size = 1500, # 每个文本块的大小。
- 这意味着每次切分文本时，会尽量使每个块包含 1500 个字符。
- chunk_overlap = 150 # 每个文本块之间的重叠部分。
- 在机器学习和自然语言处理（NLP）中，`Embeddings`（嵌入）是一种将类别数据，如单词、句子或者整个文档，转化为实数向量的技术。
- 这些实数向量可以被计算机更好地理解和处理。
- 嵌入背后的主要想法是，相似或相关的对象在嵌入空间中的距离应该很近。
- 举个例子，我们可以使用词嵌入（word embeddings）来表示文本数据。
- 在词嵌入中，每个单词被转换为一个向量，这个向量捕获了这个单词的语义信息。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
