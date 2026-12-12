+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "实时感知规划流水线"
skill_id = "rt-pipeline"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "车端 pipeline 延迟预算、多任务调度"
math = false
source = "sources/content/skills/rt-pipeline.md"
+++

# 实时感知规划流水线

> **等级**：高阶 ｜ **子领域**：系统与工程 ｜ **技能 ID**：`rt-pipeline`

## 技能概述

车端 pipeline 延迟预算、多任务调度

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）.pdf | PDF |
| Learning/LLMs | 45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）.pdf | PDF |
| LLMs/llm-cookbook | 2.高级RAG管道 Advanced RAG Pipeline.ipynb | IPYNB |
| LLMs/LLMs | BERT Rediscovers the Classical NLP Pipeline.pdf | PDF |
| AI Basics/动手学强化学习 | 机器人流水线自动装卸平台虚拟实验设计与强化学习初探_陈荣川.caj | CAJ |
| Learning/LLMs | 2.高级RAG管道 Advanced RAG Pipeline.ipynb | IPYNB |
| Learning/LLMs-Interview | 2.高级RAG管道 Advanced RAG Pipeline.ipynb | IPYNB |
| Learning/LLMs-Interview | BERT Rediscovers the Classical NLP Pipeline.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）
- 宁静致远 2023年09月29日 11:02
- 为什么需要流水线并行（Pipeline Parallelism）？
- 回顾ChatGPT的发展历程，我们可以总结出大语言模型（LLM）取得惊艳效果的要点（重要性从高到低排序）：
- 在大模型训练这个系列里，我们将一起探索学习几种经典的分布式并行范式，包括流水线并行（Pipeline
- Parallelism），数据并行（Data Parallelism）和张量并行（Tensor Parallesim）。
- 微软开源的分布式训练框DeepSpeed，融合了这三种并行范式，开发出3D并行的框架，实现了千亿级别模型参
- 本篇文章将探索流水线并行，经典的流水线并行范式有Google推出的Gpipe，和微软推出的PipeDream。
- 推出时间都在2019年左右，大体设计框架一致。
- 主要差别为：在梯度更新上，Gpipe是同步的，PipeDream是异
- 异步方法更进一步降低了GPU的空转时间比。
- 虽然PipeDream设计更精妙些，但是Gpipe因为其“够用”和
- 浅显易懂，更受大众欢迎（torch的pp接口就基于Gpipe）。
- 因此本文以Gpipe作为流水线并行的范例进行介绍。
- 一、流水线并行（Pipeline Parallelism） 优化目标是什么？
- 当你从单卡穷人变成多卡富翁时，你做分布式训练的总体目标是什么呢？

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
