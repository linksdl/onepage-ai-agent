+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "文本分类"
skill_id = "nlp-cls"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "预训练模型微调、多标签与层次分类"
math = false
source = "sources/content/skills/nlp-cls.md"
+++

# 文本分类

> **等级**：基础 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`nlp-cls`

## 技能概述

预训练模型微调、多标签与层次分类

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 88-文本分类常见面试篇.pdf | PDF |
| AI Basics/动手学自然语言处理 | 第4章-文本分类.ipynb | IPYNB |
| Learning/LLMs | 88-文本分类常见面试篇.pdf | PDF |
| LLMs/llm-cookbook | 3. 评估输入-分类 Classification.md | MD |
| LLMs/llm-cookbook | 3.评估输入-分类 Classification.ipynb | IPYNB |
| AI Basics/Interview-for-Algorithm-Engineer | 图像分类高频知识点.md | MD |
| AI Basics/动手学计算机视觉 | 10-classification.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 未命名-checkpoint.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 宁静致远 2024年01月12日 06:39
- 文本分类时机器学习汇总常见的监督学习任务质疑，常见的应用场景如情感分类、新闻分类、主题
- 分类、问答匹配、意图识别、推断等等。
- 分类任务根据具体的数据集的标签情况，还可以分为二分
- 文本分类的流程一般包括文本预处理、特征提取、文本表示、最后分类输出。
- 文本处理通常需要做分词及去除停用词等操作，常会使用一些分词工具，如hanlp、jieba、哈工大
- fastText首先把输入转化为词向量，取平均，再经过线性分类器得到类别。
- 先训练好的，也可以随机初始化，跟着分类任务一起训练。
- fastText是一个快速文本分类算法，与基于神经网络的分类算法相比有两大优点： 1、fastText在保
- 持高精度的情况下加快了训练速度和测试速度 2、fastText不需要预训练好的词向量，fastText会自
- 己训练词向量 3、fastText两个重要的优化：使用层级 Softmax提升效率、采用了char-level的n-
- 四、TextCNN进行文本分类的过程?
- • 一、文本分类任务有哪些应用场景？
- • 三、fastText的分类过程？
- • 四、TextCNN进行文本分类的过程?
- • 五、TextCNN可以调整哪些参数？

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
