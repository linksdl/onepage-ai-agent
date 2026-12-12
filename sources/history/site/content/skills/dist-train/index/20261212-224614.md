+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "分布式训练"
skill_id = "dist-train"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "数据/模型/流水线并行（DDP/FSDP/DeepSpeed）、显存与通信优化"
math = false
source = "sources/content/skills/dist-train.md"
+++

# 分布式训练

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`dist-train`

## 技能概述

数据/模型/流水线并行（DDP/FSDP/DeepSpeed）、显存与通信优化

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| LLMs/LLMs | 45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）.pdf | PDF |
| Learning/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| Learning/LLMs | 45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）.pdf | PDF |
| LLMs/llm-cookbook | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| LLMs/llm-cookbook | 5. 数据处理 Data proparation.ipynb | IPYNB |
| AI Basics/Interview-for-Algorithm-Engineer | 数据处理知识点.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 3D数据的表示.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析
- 宁静致远 2023年12月24日 00:39
- • 图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析
- • 一、为什么需要 Deepspeed？
- • 二、DeepSpeed 基本概念 介绍一下？
- • 三、DeepSpeed 通信策略 介绍一下？
- ModuleNotFoundError: No module named 'torch.
- 为什么单卡的情况，也可以使用deepspeed？
- ZeRO-3 会比 ZeRO-2 慢很多 如何优化？
- 如何选择不同的Zero stage和offload
- DeepSpeed 遇到问题，如何 确定 调参步骤？
- 启动时，进程被杀死，并且没有打印出traceback
- 如何配置 配置deepspeed文件？
- 最常见的深度学习框架应该是TensorFlow、Pytorch、Keras，但是这些框架在面向大规模模型的时
- 比如Pytorch的分布式并行计算框架（Distributed Data Parallel，简称DDP），它也仅仅是能将数
- 据并行，放到各个GPU的模型上进行训练。

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
