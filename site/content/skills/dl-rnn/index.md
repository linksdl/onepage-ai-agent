+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "循环神经网络"
skill_id = "dl-rnn"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "RNN/LSTM/GRU、序列建模、梯度消失与截断 BPTT"
math = false
source = "sources/content/skills/dl-rnn.md"
+++

# 循环神经网络

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-rnn`

## 技能概述

RNN/LSTM/GRU、序列建模、梯度消失与截断 BPTT

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | 第六章_循环神经网络(RNN).md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |
| AI Basics/DeepLearning-500-questions | 第六章_循环神经网络(RNN).md | MD |
| AI Basics/DeepLearning-500-questions | modify_log.txt | TXT |
| AI Basics/动手学强化学习 | From Virtual Demonstration to Real-World using LSTM and MDN.pdf | PDF |
| AI Basics/动手学机器学习 | output_20_0.pdf | PDF |
| AI Basics/动手学机器学习 | 10 循环神经网络.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Improvise+a+Jazz+Solo+with+an+LSTM+Network+-+v1-finished.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- ​ 时间序列数据是指在不同时间点上收集到的数据，这类数据反映了某一事物、现象等随时间的变化状态或程度。
- 一般的神经网络，在训练数据足够、算法模型优越的情况下，给定特定的x，就能得到期望y。
- 其一般处理单个的输入，前一个输入和后一个输入完全无关，但实际应用中，某些任务需要能够更好的处理序列的信息，即前面的输入和后面的输入是有关系的。
- ​ 当我们在理解一句话意思时，孤立的理解这句话的每个词不足以理解整体意思，我们通常需要处理这些词连接起来的整个序列； 当我们处理视频的时候，我们也不能只单独的去分析每一帧，而要分析这些帧连接起来的整个序列。
- 为了解决一些这样类似的问题，能够更好的处理序列的信息，RNN就由此诞生了。
- ​ 在进一步了解RNN之前，先给出最基本的单层网络结构，输入是`$x$`，经过变换`Wx+b`和激活函数`f`得到输出`y`：
- ​ 在实际应用中，我们还会遇到很多序列形的数据，如：
- x1可以看做是第一个单词，x2可以看做是第二个单词，依次类推。
- 此时，x1、x2、x3……是每帧的声音信号。
- 前面介绍了诸如此类的序列数据用原始的神经网络难以建模，基于此，RNN引入了隐状态$h$（hidden state），$h​$可对序列数据提取特征，接着再转换为输出。
- 注：图中的圆圈表示向量，箭头表示对向量做变换。
- RNN中，每个步骤使用的参数`$U,W,b$`​相同，`$h_2$`的计算方式和`$h_1​$`类似，其计算结果如下：
- 计算$h_3$,$h_4​$也相似，可得：
- 接下来，计算RNN的输出$y_1$，采用$Softmax$作为激活函数，根据$y_n=f(Wx+b)$，得$y_1​$:
- 使用和$y_1​$相同的参数$V,c​$，得到$y_1,y_2,y_3,y_4​$的输出结构：
- 以上即为最经典的RNN结构，其输入为$x_1,x_2,x_3,x_4$，输出为$y_1,y_2,y_3,y_4$，当然实际中最大值为$y_n$，这里为了便于理解和展示，只计算4个输入和输出。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
