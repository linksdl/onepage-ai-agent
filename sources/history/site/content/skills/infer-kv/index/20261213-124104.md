+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "KV Cache 优化"
skill_id = "infer-kv"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "KV Cache 优化：显存与吞吐瓶颈、PagedAttention、KV 量化、前缀缓存、GQA/MQA、分块预填充与缓存感知路由。"
math = false
+++

# KV Cache 优化

> **等级**：高阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`infer-kv`

## 技能概述

Transformer 自回归解码时，每生成一个 token 都要关注此前所有 token。为避免重复计算历史 token 的 Key/Value，推理引擎会把它们缓存为 KV Cache。KV Cache 是大模型服务显存与吞吐的核心瓶颈：它随 batch、序列长度、层数和注意力头数线性增长，常常比模型权重更早吃满显存。优化目标是**少占显存、少拷贝、提高命中率、降低首 token 与 decode 延迟**。

主线是：**缓存大小估算 → 分页管理 → 量化/共享 → 前缀复用 → 调度与路由**。

```mermaid
flowchart TD
    R[请求] --> P[Prefill 计算 prompt KV]
    P --> S[KV Cache 存储]
    S --> D[Decode 每步读取 KV]
    S --> Q[量化/稀疏/压缩]
    S --> C[前缀缓存复用]
    S --> B[PagedAttention 分块分配]
    B --> SCH[调度器与缓存感知路由]
```

## 显存估算

KV Cache 大小可近似写成：

`bytes ≈ batch × seq_len × layers × 2 × kv_heads × head_dim × dtype_bytes`

其中 `2` 是 K 和 V 两份。比如 32 层、32 个 KV 头、head_dim 128、FP16、序列 4096、batch 16，会占用数 GB 级显存。优化方向都围绕这些因子：

- 减少 `kv_heads`：GQA/MQA；
- 降低 `dtype_bytes`：FP8/INT8/INT4 KV 量化；
- 减少有效 `seq_len`：滑窗、压缩、卸载；
- 提高 batch 利用率：分页管理、连续批处理；
- 复用相同前缀：前缀缓存。

## 关键技术

| 技术 | 核心思想 | 主要收益 | 注意点 |
| --- | --- | --- | --- |
| PagedAttention | 把 KV 按固定 block 分配，类似操作系统分页 | 减少碎片，提升 batch | 需块表与内核适配 |
| Continuous Batching | 请求生成完即释放槽位 | 提高 GPU 利用率 | 调度更复杂 |
| Prefix Caching | 复用相同 system prompt/文档前缀 | 降低 TTFT 与计算 | 需 hash 与一致性管理 |
| KV Quantization | 缓存用低精度存储 | 显存下降、带宽下降 | 精度损失需评测 |
| GQA/MQA | 多 query 头共享 K/V 头 | 显著减小 KV | 模型结构决定 |
| Chunked Prefill | 把长 prompt 分块预填充 | 降低首 token 峰值 | 调度与延迟权衡 |
| Sliding Window | 只保留最近窗口 | 控制长序列缓存 | 丢失远期信息 |
| Offloading | 把冷 KV 放 CPU/NVMe | 扩展容量 | 带宽与延迟代价 |

## PagedAttention 直觉

传统实现为每个请求预分配连续最大长度显存，短请求浪费、长请求不够，碎片严重。PagedAttention 把 KV Cache 切成固定大小 block：

- 请求生成多少 token 就分配多少 block；
- block 可非连续存储，通过 block table 寻址；
- 多个请求可共享相同前缀 block；
- 请求结束即回收 block。

这让显存使用接近实际需求，显著提高并发吞吐。核心工程点是 block 大小、块表维护、拷贝写时复制与 CUDA kernel 适配。

## 前缀缓存

相同 system prompt、工具说明、few-shot 示例或长文档会在多请求中重复出现。前缀缓存用 token 序列 hash 标识 KV block：

1. 请求到来时匹配公共前缀；
2. 命中则直接复用 KV block；
3. 未命中部分继续 prefill；
4. 对共享 block 使用引用计数或 copy-on-write。

适合客服、代码助手、RAG 固定说明等场景。挑战是缓存淘汰、租户隔离、内容变更导致失效，以及命中率监控。

## KV 量化

量化 KV 可把 FP16 降到 INT8/FP8/INT4，显存和带宽近似减半或更多。关键点：

- K/V 的分布和敏感程度不同，可分别量化；
- per-token/per-channel 缩放比全局缩放更稳；
- 长上下文、数学推理、代码任务对精度更敏感；
- 需通过任务评测而非只看 perplexity；
- 部分 kernel 需要 dequant 后计算，收益取决于带宽瓶颈是否明显。

## 首 token 与 decode 权衡

- **TTFT（首 token 时间）**主要受 prefill 计算量影响；
- **TPOT（每输出 token 时间）**主要受 KV 读取带宽和 batch 调度影响；
- 长 prompt 可缓存前缀降低 TTFT；
- 大 batch 提升吞吐但可能拉高单请求延迟；
- chunked prefill 能降低峰值延迟，但会与 decode 争抢资源；
- KV offloading 提升容量但可能拖慢 TPOT。

## 缓存感知路由

多副本推理服务中，请求调度到哪个 GPU 很重要：

- 同一会话或共享前缀路由到同一 worker 可提高缓存命中；
- 但过度亲和会造成负载不均；
- 路由器需结合 prefix hash、当前负载、显存余量和 SLA；
- 命中率和 P95 延迟需要同时监控；
- 多租户场景要防止跨租户前缀复用导致信息泄露。

## 工程要点

- 先算 KV 显存预算，再决定 max concurrency；
- 监控 GPU 显存、KV block 使用率、prefill/decode 时间、cache hit rate；
- 对长上下文请求设置超时和长度上限；
- 用真实流量分布压测，而不是只用单一长度；
- 区分“模型权重显存”和“KV 显存”，扩容策略不同；
- 与量化、GQA、压缩等技术联合评估，不要只看单指标。

## 面试追问链

1. **Q**：为什么 KV Cache 会成为瓶颈？
   **A**：自回归每步都要读取历史 K/V，缓存随 batch 和序列长度线性增长，占用显存和内存带宽。大模型服务中它常比权重更动态，也更容易导致 OOM。

2. **Q**：PagedAttention 解决了什么？
   **A**：它把 KV 按块分配，避免按最大长度预分配造成的碎片和浪费，让请求按需增长、结束即释放，并可共享相同前缀块，从而提升并发。

3. **Q**：前缀缓存什么时候收益最大？
   **A**：多个请求共享长 system prompt、工具说明、few-shot 示例或同一文档时。若前缀差异大或频繁变更，命中率低，收益有限且增加管理成本。

4. **Q**：KV 量化有什么风险？
   **A**：低精度可能导致长上下文、数值敏感任务或推理链质量下降。需要逐任务评测，并选择合适的缩放粒度与量化方案。

5. **Q**：为什么路由要考虑缓存亲和？
   **A**：相同前缀在同一 worker 上复用 KV 可以降低 TTFT 和计算量；但亲和过强会造成负载倾斜。调度需要在命中率、延迟和负载之间权衡。

## 推荐学习资源

- [vLLM 官方文档](https://docs.vllm.ai/)
- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [FlashAttention 论文](https://arxiv.org/abs/2205.14135)
- [TensorRT-LLM 文档](https://nvidia.github.io/TensorRT-LLM/)
- [Hugging Face Transformers KV Cache 说明](https://huggingface.co/docs/transformers/main/en/model_doc/llama)

## 关联技能点

`fast-token`（高效推理）、`long-ctx`（长上下文）、`latency-tuning`（延迟优化）、`dist-train`（分布式训练）、`triton`（GPU 内核）、`simd`（并行计算）、`llm-system`（大模型系统）。
