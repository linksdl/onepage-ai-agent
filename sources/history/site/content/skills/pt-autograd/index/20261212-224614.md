+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PyTorch autograd"
skill_id = "pt-autograd"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "计算图、反向传播机制、自定义梯度、no_grad 语义"
math = false
source = "sources/content/skills/pt-autograd.md"
+++

# PyTorch autograd

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`pt-autograd`

## 技能概述

计算图、反向传播机制、自定义梯度、no_grad 语义

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | autograd.md | MD |
| AI Basics/动手学深度学习 | autograd_origin.md | MD |
| LLMs/llm-cookbook | 8. 入门注意事项 Consideration on getting started now.md | MD |
| LLMs/llm-cookbook | 4. 图像生成应用程序 Image Generation APP.ipynb | IPYNB |
| LLMs/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| AI Basics/动手学计算机视觉 | 6-corner-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 8-stitch-notebook.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 正如 :numref:`sec_calculus`中所说，求导是几乎所有深度学习优化算法的关键步骤。
- 虽然求导的计算很简单，只需要一些基本的微积分。
- 但对于复杂的模型，手工进行更新是一件很痛苦的事情（而且经常容易出错）。
- 深度学习框架通过自动计算导数，即*自动微分*（automatic differentiation）来加快求导。
- 实际中，根据设计好的模型，系统会构建一个*计算图*（computational graph），
- 来跟踪计算是哪些数据通过哪些操作组合起来产生输出。
- 自动微分使系统能够随后反向传播梯度。
- 这里，*反向传播*（backpropagate）意味着跟踪整个计算图，填充关于每个参数的偏导数。
- 作为一个演示例子，(**假设我们想对函数$y=2\mathbf{x}^{\top}\mathbf{x}$关于列向量$\mathbf{x}$求导**)。
- 首先，我们创建变量`x`并为其分配一个初始值。
- [**在我们计算$y$关于$\mathbf{x}$的梯度之前，需要一个地方来存储梯度。
- 重要的是，我们不会在每次对一个参数求导时都分配新的内存。
- 因为我们经常会成千上万次地更新相同的参数，每次都分配新的内存可能很快就会将内存耗尽。
- 注意，一个标量函数关于向量$\mathbf{x}$的梯度是向量，并且与$\mathbf{x}$具有相同的形状。
- `x`是一个长度为4的向量，计算`x`和`x`的点积，得到了我们赋值给`y`的标量输出。
- 接下来，[**通过调用反向传播函数来自动计算`y`关于`x`每个分量的梯度**]，并打印这些梯度。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
