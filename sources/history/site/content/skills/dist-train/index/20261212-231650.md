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

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter6/第六章 大模型训练流程实践.md`（sha `d5e406c3ba2c`）· 6.1.1 框架介绍

Transformers 是由 Hugging Face 开发的 NLP 框架，通过模块化设计实现了对 BERT、GPT、LLaMA、T5、ViT 等上百种主流模型架构的统一支持。通过使用 Transformers，开发者无需重复实现基础网络结构，通过 AutoModel 类即可一键加载任意预训练，图6.1 为 Hugging Face Transformers 课程首页：

<div align='center'>
    <p>图6.1 Hugging Face Transformers</p>
</div>

同时，框架内置的 Trainer 类封装了分布式训练的核心逻辑，支持 PyTorch 原生 DDP、DeepSpeed、Megatron-LM 等多种分布式训练策略。通过简单配置训练参数，即可实现数据并行、模型并行、流水线并行的混合并行训练，在 8 卡 A100 集群上可轻松支持百亿参数模型的高效训练。配合 SavingPolicy 和 LoggingCallback 等组件，实现了训练过程的自动化管理。其还支持与 Deepspeed、peft、wandb、Swanlab 等框架进行集成，直接通过参数设置即可无缝对接，从而快速、高效实现 LLM 训练。

对 LLM 时代的 NLP 研究者更为重要的是，HuggingFace 基于 Transformers 框架搭建了其庞大的 AI 社区，开放了数亿个预训练模型参数、25万+不同类型数据集，通过 Transformers、Dataset、Evaluate 等多个框架实现对预训练模型、数据集及评估函数的集成，从而帮助开发者可以便捷地使用任一预训练模型，在开源模型及数据集的基础上便捷地实现个人模型的开发与应用。

<div align='center'>
    <p>图6.2 Hugging Face Transformers 模型社区</p>
</div>

在 LLM 时代，模型结构的调整和重新预训练越来越少，开发者更多的业务应用在于使用预训练好的 LLM 进行 Post Train 和 SFT，来支持自己的下游业务应用。且由于预训练模型体量大，便捷集成 deepspeed 等分布式训练框架逐渐成为 LLM 时代 NLP 模型训练的必备技能。因此，Transformers 已逐步成为学界、业界 NLP 技术的主流框架，不管是企业业务开发还是科研研究，都逐渐首选 Transformers 进行模型实现。同时，新发布的开源 LLM 如 DeepSeek、Qwen 也都会第一时间在 Transformers 社区开放其预训练权重与模型调用 Demo。通过使用 Transformers 框架，可以高效、便捷地完成 LLM 训练及开发，实现工业级的产出交付。接下来，我们就会以 Transformers 框架为基础，介绍如何通过 Transformers 框架实现 LLM 的 Pretrain 及 SFT。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/20 3.2_Qwen2-VL.pdf`（sha `ec4eaae5d8e2`）· 第13页

 单卡计算图：
➢ 前向计算
➢ 反向计算
 分布式训练并行策略：
➢ 数据并行(Data Parallelism, DP)：切分数据
➢ 模型并行(Model Parallelism, MP)：切分模型
• 流水线并行(Pipeline Parallelism , PP )
• 张量并行(Tensor Parallelism , TP )
➢ 混合并行(Hybrid Parallelism , HP)
分布式训练基础回顾
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/20 3.2_Qwen2-VL.pdf`（sha `ec4eaae5d8e2`）· 第14页

 分布式训练并行策略：
➢ 数据并行(Data Parallelism, DP)：切分数据
• 与单卡训练相比的主要区别：反向计算中的梯度
需要在所有计算设备中进行同步，以保证每个计
算设备上得到的是所有进程上梯度的平均值
• pytorch：DistributedDataParallel
➢ 模型并行(Model Parallelism, MP)：切分模型
• 流水线并行(Pipeline Parallelism , PP )
• 张量并行(Tensor Parallelism , TP )
➢ 混合并行(Hybrid Parallelism , HP)
分布式训练基础回顾

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/20 3.2_Qwen2-VL.pdf`（sha `ec4eaae5d8e2`）· 第15页

 分布式训练并行策略：
➢ 模型并行(Model Parallelism, MP)：
• 流水线并行(Pipeline Parallelism , PP )：流水线气泡(Pipeline Bubble）->  GPipe
分布式训练基础回顾
自动驾驶之心

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter6/第六章 大模型训练流程实践.md`（sha `d5e406c3ba2c`）· 6.1 模型预训练

在上一章，我们逐步拆解了 LLM 的模型结构及训练过程，从零手写实现了 LLaMA 模型结构及 Pretrain、SFT 全流程，更深入地理解了 LLM 的模型原理及训练细节。但是，在实际应用中，手写实现的 LLM 训练存在以下问题：

- 手写实现 LLM 结构工作量大，难以实时跟进最新模型的结构创新；
- 从零实现的 LLM 训练无法较好地实现多卡分布式训练，训练效率较低；
- 和现有预训练 LLM 不兼容，无法使用预训练好的模型参数

因此，在本章中，我们将介绍目前 LLM 领域的主流训练框架 Transformers，并结合分布式框架 deepspeed、高效微调框架 peft 等主流框架，实践使用 transformers 进行模型 Pretrain、SFT 全流程，更好地对接业界的主流 LLM 技术方案。

