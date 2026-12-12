+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练框架"
skill_id = "train-framework"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Megatron-LM/DeepSpeed、ZeRO 与流水线并行"
math = false
source = "sources/content/skills/train-framework.md"
+++

# 训练框架

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`train-framework`

## 技能概述

Megatron-LM/DeepSpeed、ZeRO 与流水线并行

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| LLMs/LLMs | 52-图解分布式训练（八）—— ZeRO 学习.pdf | PDF |
| AI Basics/动手学强化学习 | AlphaZero原理与启示.pdf | PDF |
| AI Basics/动手学强化学习 | zero_shot_imitation.pdf | PDF |
| Learning/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| Learning/LLMs | 52-图解分布式训练（八）—— ZeRO 学习.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251130-面向量产的端到端实战小班课（视频+答疑）-OK/自动驾驶之心面向量产的端到端实战小班课/五、强化学习算法介绍.pdf`（sha `0abae50ada71`）· 第19页

RL算法框架详解
自动驾驶之心
www.zdjszx.com
 训练框架总结
• OpenRLHF：高性能、可扩展、工程级的 RLHF 训练框架，支持大规模语言模型（如 70B+ 参数）在分布式集群上进行 RLHF 训练
 训推分离，分布式可扩展：将 RLHF 中的训练计算与推理/rollout采样彻底解耦，用不同的 GPU/分片策略异步执行，
从而提高 GPU 利用率、降低显存占用并支持大模型训练
 高性能：得益于“分布式异步架构 + 高效 Rollout / 推理优化 + 大模型显存优化 + 多流梯度融合”，使得大模型 RLHF
训练在吞吐量、显存利用率和训练稳定性上都达到工业级水平
• 推理加速方法：vLLM 加速，支持 batch 生成、prefix caching、streaming，生成吞吐量提升 2–5 倍，显存消耗降低
• 显存消耗降低：
• DeepSpeed ZeRO系列：Optimizer state、梯度、参数分片
• FlashAttention：高效的注意力计算实现
• gradient checkpointing：不存储所有层的前向激活值，而是在反向传播时重新计算部分前向结果以节省显存
• offload：将部分数据（如参数、梯度、优化器状态）从 GPU 内存“卸载”到 CPU 内存或 NVMe 存储，只在需要
时加载到 GPU 进行计算

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter6/第六章 大模型训练流程实践.md`（sha `d5e406c3ba2c`）· 6.1 模型预训练

在上一章，我们逐步拆解了 LLM 的模型结构及训练过程，从零手写实现了 LLaMA 模型结构及 Pretrain、SFT 全流程，更深入地理解了 LLM 的模型原理及训练细节。但是，在实际应用中，手写实现的 LLM 训练存在以下问题：

- 手写实现 LLM 结构工作量大，难以实时跟进最新模型的结构创新；
- 从零实现的 LLM 训练无法较好地实现多卡分布式训练，训练效率较低；
- 和现有预训练 LLM 不兼容，无法使用预训练好的模型参数

因此，在本章中，我们将介绍目前 LLM 领域的主流训练框架 Transformers，并结合分布式框架 deepspeed、高效微调框架 peft 等主流框架，实践使用 transformers 进行模型 Pretrain、SFT 全流程，更好地对接业界的主流 LLM 技术方案。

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

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/26 3.5_Florence2代码实战.pdf`（sha `3f388e61d166`）· 第7页

自动驾驶之心
Florence2的算法Pipeline梳理
 模型目标：
➢ 实现通用表示学习，能够使用统一架
构与一组权重处理各类视觉任务：
• 通用的特征表示：
① Spatial Hierarchy
② Semantic Granularity
• 统一的训练框架：
标准语言建模+交叉熵损失

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程/自动驾驶VLA课程-Sec4_4_s4driver.pdf`（sha `cf7494a050d9`）· 第6页

背景
www.zdjszx.com
 局限
 研究目标
➢ 目标 1 (针对 Q1)： 设计一种高效的 3D 场景表示方法，在不破坏 MLLM 预训练知识的前
提下，赋予其 3D 时空推理能力 。
➢ 目标 2 (针对 Q2)： 提出 纯自监督 训练框架，利用海量无标签驾驶日志（Internal Logs）
进行大规模预训练，实现性能的线性扩展 。
➢ Q1（表示错位）： MLLM 预训练于 2D 图像，而驾驶是 3D 任务。现有方法缺乏有效的手
段将 2D 视觉特征转化为驾驶所需的 3D 空间表示 。
➢ Q2（数据瓶颈）： 现有高性能方法依赖人工标注，受限于数据规模（如 nuScenes 仅 1k
序列），导致大模型容易过拟合，无法发挥参数优势 。

