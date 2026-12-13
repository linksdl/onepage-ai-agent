+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "大模型系统架构"
skill_id = "llm-system"
level = "资深"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 2
description = "大模型系统架构：训练-推理-数据全链路的成本与可靠性设计，含推理引擎、KV Cache、批处理调度、推理加速与高可用，含对比表与面试追问链。"
math = false
+++

# 大模型系统架构

> **等级**：进阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`llm-system`

## 技能概述

大模型系统架构关心的是"怎么把模型**可靠、便宜、高并发**地跑起来"——不是模型算法本身，而是围绕它的工程系统：训练侧的分布式与数据管线，推理侧的引擎、显存与调度，以及服务侧的成本、可靠性、可观测。核心矛盾是**算力贵、显存紧、延迟与吞吐要兼顾**。

主线：**训练链路 → 推理链路（引擎/KV Cache/批处理）→ 推理加速 → 服务化与高可用 → 成本优化**。

```mermaid
flowchart TD
    A[训练链路] --> A1[数据管线<br/>清洗/切分/配比]
    A --> A2[分布式训练<br/>见 dist-train]
    A --> A3[检查点/断点续训]
    B[推理链路] --> B1[推理引擎<br/>vLLM/TGI/TensorRT-LLM]
    B1 --> B2[KV Cache 管理<br/>PagedAttention]
    B1 --> B3[连续批处理<br/>Continuous Batching]
    B --> C[加速<br/>量化/投机解码/蒸馏]
    B --> D[服务化<br/>负载均衡/限流/降级/缓存]
    D --> E[可观测<br/>见 observability]
    C --> F[成本与延迟优化]
```

## 推理引擎与 KV Cache

大模型推理是自回归逐 token 生成，慢且吃显存。专用推理引擎（**vLLM**、**TensorRT-LLM**、**TGI**、SGLang）通过两大核心技术提速：

- **KV Cache**：注意力每步要用到历史的 Key/Value，缓存下来避免重算，但随序列长度线性增长、吃显存。vLLM 的 **PagedAttention** 借鉴操作系统分页，把 KV Cache 分块按需分配，大幅减少碎片、提升并发。
- **连续批处理（Continuous Batching）**：请求随时加入/退出批次（不像静态批处理等最慢的那个），GPU 利用率远高于朴素批处理。

生成的两阶段：**Prefill**（并行处理整个 prompt，算力密集）与 **Decode**（逐 token，访存密集，受显存带宽限制）。两者特性不同，工程上可分离调度（PD 分离）。

## 推理加速

- **量化**：权重/激活降到 INT8/INT4（见 `quant`），省显存、提带宽，端侧与高并发必备；
- **投机解码（Speculative Decoding）**：小模型快速起草多个 token，大模型并行验证，接受则一次出多 token，无损加速；
- **知识蒸馏**（见 `distill`）、**KV Cache 量化/共享**（多头共享 MQA/GQA）；
- **算子融合**与高性能 kernel（FlashAttention，见 `tf-attention`）。

## 服务化与可靠性

生产服务要解决：
- **负载均衡 / 弹性扩缩容**：按 QPS 动态增减实例；
- **限流 / 排队 / 降级**：过载保护，防雪崩；
- **缓存**：相同 prompt 的前缀缓存（prefix caching）、结果缓存降成本；
- **高可用**：多副本、健康检查、故障转移、超时重试；
- **可观测**：span 级调用链、耗时归因（见 `observability`）、指标监控。

## 成本模型

成本 ≈ GPU 时长 × 卡数。优化手段：提高吞吐（连续批处理/量化/投机解码）、缩短输出（提示工程/早停）、缓存复用（前缀/结果缓存）、分时/错峰、按任务选合适尺寸模型（见 `slm`，够用即好）、区分在线（低延迟）与离线（低成本批处理）请求。训练侧成本靠分布式效率、混合精度、检查点续训控制。

| 维度 | 手段 | 收益 |
| --- | --- | --- |
| 显存 | 量化 / PagedAttention / GQA | 更大并发 |
| 延迟 | 投机解码 / 算子融合 / 小模型 | 首 token / 每 token 更快 |
| 吞吐 | 连续批处理 / 高并发调度 | 单位 GPU 服务更多请求 |
| 成本 | 缓存 / 模型分级 / 错峰 | 降低总 GPU 时长 |

## 面试追问链

- **Q：为什么大模型推理慢？** → 自回归逐 token、访存密集、KV Cache 吃显存；受显存带宽而非算力限制。
- **Q：KV Cache 的作用与代价？** → 缓存历史 K/V 避免重算；代价是随序列长度线性占显存，需分页管理。
- **Q：PagedAttention 借鉴了什么？** → OS 虚拟内存分页，把 KV Cache 分块按需分配，减少碎片、提升并发。
- **Q：连续批处理比静态批处理好在哪？** → 请求可动态进出批次，不用等最慢请求，GPU 利用率高。
- **Q：Prefill 和 Decode 区别？** → Prefill 并行处理 prompt（算力密集），Decode 逐 token（访存密集），可分离优化。
- **Q：投机解码为什么能无损加速？** → 小模型起草、大模型验证，接受则等价大模型输出、一次多 token。
- **Q：如何降低推理成本？** → 量化/批处理/缓存提吞吐，模型分级与错峰，缩短输出。
- **Q：服务过载怎么办？** → 限流、排队、降级、弹性扩容、返回兜底答案，避免雪崩。

## 推荐学习资源

- [vLLM 文档](https://docs.vllm.ai/)
- [TensorRT-LLM 文档](https://nvidia.github.io/TensorRT-LLM/)
- [LLM Inference 优化综述](https://arxiv.org/abs/2309.06180)

## 关联技能点

→ `dist-train`、`quant`、`observability`、`slm`、`tf-attention`、`mlops`

