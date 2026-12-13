+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "时延吞吐调优"
skill_id = "latency-tuning"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "时延吞吐调优：TTFT/TPOT 指标、批调度与并发调参、KV Cache 与显存权衡，含对比表与面试追问链。"
math = false
+++

# 时延吞吐调优

> **等级**：进阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`latency-tuning`

## 技能概述

大模型服务的性能调优要同时看**时延**（用户等多久）和**吞吐**（单位时间服务多少请求），二者常常冲突。核心指标 TTFT（首 token 延迟）和 TPOT（每 token 延迟）分别对应 prefill 和 decode 阶段。调优手段：批处理策略、并发控制、KV Cache 管理、引擎参数。它和成本治理（`cost-ctrl`）紧密相关。

主线：**指标定义 → 两阶段特性 → 批调度 → 并发与显存调参 → 实测方法**。

```mermaid
flowchart TD
    A[LLM 请求] --> B[Prefill 阶段<br/>处理prompt 算力密集]
    B --> C[TTFT 首token延迟]
    A --> D[Decode 阶段<br/>逐token 访存密集]
    D --> E[TPOT 每token延迟]
    B & D --> F[批处理]
    F --> F1[静态批]
    F --> F2[连续批处理]
    F --> G[并发/显存调参<br/>max_batch/kv cache]
    G --> H[时延-吞吐权衡]
```

## 核心指标

- **TTFT（Time To First Token）**：从发请求到第一个 token 返回，主要由 **prefill**（处理整个 prompt）决定，用户感知"响应快不快"；
- **TPOT（Time Per Output Token）**：后续每个 token 的平均间隔，由 **decode** 决定，感知"输出流畅不流畅"；
- **吞吐**：tokens/s（总）或 requests/s；
- **并发数**：同时服务的请求数。

端到端延迟 ≈ TTFT + TPOT × 输出 token 数。交互场景优先降 TTFT，长文本生成关注 TPOT 与总吞吐。

## 两阶段特性与优化

- **Prefill**：并行计算整个 prompt，算力密集，决定 TTFT。优化：更快的 GPU、张量并行、prompt 缓存（prefix caching，见 `cost-ctrl`）；
- **Decode**：逐 token、访存密集（反复读 KV Cache 与权重），决定 TPOT。优化：KV Cache 量化/分页（PagedAttention，见 `llm-system`）、投机解码、模型量化。

**PD 分离**（Prefill/Decode 分离部署在不同实例）让两阶段各自最优，近年 vLLM/SGLang/Llama.cpp 等支持。

## 批调度与并发调参

- **连续批处理（Continuous Batching）**：请求动态进出批次（见 `llm-system`），是提高吞吐的关键；
- **max_num_seqs / max_batch_size**：并发上限，越大吞吐越高但单请求延迟可能升、显存压力增大；
- **max_num_batched_tokens**：prefill 单批 token 上限，影响 TTFT 与显存；
- **KV Cache 显存**：并发数 × 序列长度 × 层数 × 头维度，是并发瓶颈，可用量化/共享（GQA）/卸载缓解；
- **调度策略**：优先级、超时、抢占（preemption）处理长请求。

| 旋钮 | 影响 |
| --- | --- |
| 连续批处理 | 吞吐↑ |
| max_num_seqs | 并发↑、显存↑ |
| KV 量化 | 显存↓、可并发↑ |
| 投机解码 | TPOT↓ |
| prefix cache | TTFT↓ |

## 实测方法

用固定输入/输出长度压测，画**时延-吞吐曲线**：逐步加并发，看 TTFT/TPOT/吞吐与 GPU 利用率变化，找拐点（吞吐还升但延迟开始劣化的点）作为服务配置。工具：vLLM benchmark、Locust、自定义脚本。监控 P50/P95/P99 延迟（不只看均值）。

## 面试追问链

- **Q：TTFT 和 TPOT 分别对应什么阶段？** → TTFT 对应 prefill（处理 prompt），TPOT 对应 decode（逐 token 生成）。
- **Q：prefill 和 decode 的计算特性？** → prefill 算力密集、可并行；decode 访存密集、逐 token。
- **Q：为什么连续批处理提高吞吐？** → 请求动态进出批次，不等最慢请求，GPU 利用率高。
- **Q：并发数是不是越大越好？** → 不是，过大会增加单请求延迟、显存溢出，需找延迟-吞吐拐点。
- **Q：KV Cache 为什么是并发瓶颈？** → 每个并发请求都占一份 KV 显存，序列越长占越多。
- **Q：投机解码降的是哪个指标？** → 降 TPOT（每 token 延迟），一次验证多个 token。
- **Q：PD 分离的好处？** → prefill/decode 特性不同，分离部署各自优化资源、互不干扰。
- **Q：压测看哪些指标？** → TTFT/TPOT/吞吐/并发/P95-P99 延迟/GPU 利用率，找最优配置。

## 推荐学习资源

- [vLLM 性能调优文档](https://docs.vllm.ai/en/latest/serving/optimization.html)
- [SGLang 文档](https://docs.sglang.ai/)
- [LLM 推理性能分析](https://arxiv.org/abs/2401.09670)

## 关联技能点

→ `llm-system`（推理系统）、`cost-ctrl`（成本治理）、`triton`（kernel 优化）、`quant`（量化）、`k8s`（部署伸缩）、`cuda`（GPU 优化）
