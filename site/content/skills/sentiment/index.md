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
