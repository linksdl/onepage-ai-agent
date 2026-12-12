+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "情感分析"
skill_id = "sentiment"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "细粒度情感、方面级与立场检测"
math = false
source = "sources/content/skills/sentiment.md"
+++

# 情感分析

> **等级**：基础 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`sentiment`

## 技能概述

细粒度情感、方面级与立场检测

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | sentiment-analysis-rnn_origin.md | MD |
| AI Basics/动手学深度学习 | sentiment-analysis-cnn.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 目标检测高频知识点.md | MD |
| AI Basics/动手学计算机视觉 | 6-corner-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 5. edge-notebook.ipynb | IPYNB |
| AI Basics/DeepLearning-500-questions | 第八章_目标检测.md | MD |
| AI Basics/DeepLearning-500-questions | modify_log.txt | TXT |
| AutoDrive/02-传感器标定与融合 | 021.毫米波雷达视觉融合的2D检测任务PPT.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- The output shape is (no.
- The shape of `outputs` is (no.
- Let's construct a bidirectional RNN with two hidden layers to represent single text for sentiment analysis.
- Below we load the pretrained 100-dimensional (needs to be consistent with `embed_size`) GloVe embeddings for tokens in the vocabulary.
- TokenEmbedding('glove.
- Now we can train the bidirectional RNN for sentiment analysis.
- We define the following function to predict the sentiment of a text sequence using the trained model `net`.
- Finally, let's use the trained model to predict the sentiment for two simple sentences.
- This single text representation can be transformed into categories using a fully connected layer.
- Increase the number of epochs.
- Can you improve the training and testing accuracies?
- How about tuning other hyperparameters?
- Use larger pretrained word vectors, such as 300-dimensional GloVe embeddings.
- Does it improve classification accuracy?
- Can we improve the classification accuracy by using the spaCy tokenization?
- You need to install spaCy (`pip install spacy`) and install the English package (`python -m spacy download en`).

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter1/第一章 NLP基础概念.md`（sha `33b6ae1a2164`）· 1.2 NLP 发展历程

NLP 的发展历程是从早期的规则基础方法，到统计方法，再到现在的机器学习和深度学习方法的演变过程。每一次技术变革都极大地推动了 NLP 技术的发展，使其在机器翻译、情感分析、实体识别和文本摘要等任务上取得了显著成就。随着计算能力的不断增强和算法的不断优化，NLP的未来将更加光明，能够在更多领域发挥更加重要的作用。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter1/第一章 NLP基础概念.md`（sha `33b6ae1a2164`）· 1.3.4 文本分类

文本分类（Text Classification）是 NLP 领域的一项核心任务，涉及到将给定的文本自动分配到一个或多个预定义的类别中。这项技术广泛应用于各种场景，包括但不限于情感分析、垃圾邮件检测、新闻分类、主题识别等。文本分类的关键在于理解文本的含义和上下文，并基于此将文本映射到特定的类别。

假设有一个文本分类任务，目的是将新闻文章分类为“体育”、“政治”或“科技”三个类别之一。

```
文本：“NBA季后赛将于下周开始，湖人和勇士将在首轮对决。”
类别：“体育”

文本：“美国总统宣布将提高关税，引发国际贸易争端。”
类别：“政治”

文本：“苹果公司发布了新款 Macbook，配备了最新的m3芯片。”
类别：“科技”
```

文本分类任务的成功关键在于选择合适的特征表示和分类算法，以及拥有高质量的训练数据。随着深度学习技术的发展，使用神经网络进行文本分类已经成为一种趋势，它们能够捕捉到文本数据中的复杂模式和语义信息，从而在许多任务中取得了显著的性能提升。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第三章 指令数据进阶与增强/第3章：指令数据进阶与增强.pdf`（sha `40c50240d25a`）· 第3页

大模型基本概念和架构
p 大模型定义:
具有庞大规模和复杂结构的人工智能模型，它们具有超大量的参数和深层次的神经网络架构，能够处理复杂任务。
p 大模型特点：
规模巨大： 参数量大，模型复杂度高，也意味着计算昂贵、推理成本高。
学习能力强： 通过大量数据的训练，能够学习到丰富的语义和模式。
强大的泛化能力： 在未见过的数据上也能表现出色。
p 大模型的优势：
通用性强： 一个模型可以用于多种任务，如文本生成、文本分类、情感分析等。
效果好： 在各种NLP任务上的表现通常优于小模型。
深蓝学院

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第八章 课程总结/大模型微调+L8+v2.1.pdf`（sha `46ca0ed08403`）· 第6页

大模型基本概念
p 大模型定义
具有庞大规模和复杂结构的人工智能模型，它们具有超大量的参数和深层次的神经网络架构，能够处理复杂任务。
p 大模型特点
1. 规模巨大： 参数量大，模型复杂度高，也意味着计算昂贵、推理成本高。
多大才算大模型？ 没有固定标准，目前论文里是7B级别。一种新范式。
2. 学习能力强： 通过大量数据的训练，能够学习到丰富的语义和模式。
3. 强大的泛化能力： 在未见过的数据上也能表现出色。
p 大模型的优势
1. 通用性强： 一个模型可以用于多种任务，如文本生成、文本分类、情感分析等。
2. 效果好： 在各种NLP任务上的表现通常优于小模型。
p 大模型的劣势
1. 成本高
2. 有幻觉：采取RAG等手段可以减轻
3. 安全性隐患：能力太强，可犯大错

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/课件/大模型微调 L1 v2.1-1理论(1).pdf`（sha `01d2bf3d8fed`）· 第8页

大模型基本概念和架构
 大模型定义:
具有庞大规模和复杂结构的人工智能模型，它们具有超大量的参数和深层次的神经网络架构，能够处理复杂任务。
 大模型特点：
规模巨大： 参数量大，模型复杂度高，也意味着计算昂贵、推理成本高。
• 多大才算大模型：没有固定标准，目前论文里是7B级别。一种新范式。
学习能力强： 通过大量数据的训练，能够学习到丰富的语义和模式。
强大的泛化能力： 在未见过的数据上也能表现出色。
 大模型的优势：
通用性强： 一个模型可以用于多种任务，如文本生成、文本分类、情感分析等。
效果好： 在各种NLP任务上的表现通常优于小模型。

