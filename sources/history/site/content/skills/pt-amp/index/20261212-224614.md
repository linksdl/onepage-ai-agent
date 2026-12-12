+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "混合精度训练"
skill_id = "pt-amp"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "FP16/BF16、GradScaler、loss scaling、FP8 训练（E4M3/E5M2、细粒度分块缩放、DeepSeek-V3）"
math = false
source = "sources/content/skills/pt-amp.md"
+++

# 混合精度训练

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`pt-amp`

## 技能概述

FP16/BF16、GradScaler、loss scaling、FP8 训练（E4M3/E5M2、细粒度分块缩放、DeepSeek-V3）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 49-图解分布式训练（五） —— AMP混合精度训练 详细解析.pdf | PDF |
| Learning/LLMs | 49-图解分布式训练（五） —— AMP混合精度训练 详细解析.pdf | PDF |
| LLMs/llm-cookbook | 6. 训练过程 Training process.ipynb | IPYNB |
| LLMs/llm-cookbook | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| LLMs/LLMs | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | AI视频训练与微调技术.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 训练数据集与性能评测.md | MD |
| AI Basics/动手学深度学习 | 第十二章_网络搭建及训练.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 图解分布式训练（五） —— AMP混合精度训练 详细解析
- 宁静致远 2023年09月29日 11:36
- 6版本今天发布了，带来的最大更新就是自动混合精度。
- Stable release of automatic mixed precision (AMP).
- 可见自动混合精度正是PyTorch 1.
- 一、什么是自动混合精度训练(AMP)
- 我们知道神经网络框架的计算核心是Tensor，也就是那个从scaler -> array -> matrix -> tensor 维度一路丰富过来
- 在PyTorch中，我们可以这样创建一个Tensor：
- 可以看到默认创建的tensor都是FloatTensor类型。
- 而在PyTorch中，一共有10种类型的tensor：
- 由此可见，默认的Tensor是32-bit floating point，这就是32位浮点型精度的Tensor。
- 自动混合精度的关键词有两个：自动、混合精度。
- 混合精度预示着有不止一种精度的Tensor，那在PyTorch的AMP模块里是几种呢？
- • 如何在PyTorch中使用自动混合精度？
- 自动预示着Tensor的dtype类型会自动变化，也就是框架按需自动调整tensor的dtype（其实不是完全自动，有些
- amp 的名字意味着这个功能只能在cuda上使用，事实上，这个功能正是NVIDIA的开发人员贡献到

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
