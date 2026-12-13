+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "vLLM 推理服务"
skill_id = "vllm"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "vLLM/SGLang 推理服务：PagedAttention、连续批处理、KV Cache 与吞吐调优。"
math = false
+++

# vLLM 推理服务

> **等级**：高阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`vllm`

## 技能概述

vLLM/SGLang 是高吞吐 LLM 服务框架，核心是 PagedAttention 与连续批处理：KV Cache 按块管理，减少显存碎片；请求生成完即可离开批次，新请求随时加入，提高 GPU 利用率。吞吐调优不只是调 batch size，还涉及显存预算、序列长度分布、量化、并行策略和多模态请求的处理。

主线：**请求调度 → KV Cache 分页 → 连续批处理 → 并行/量化 → 指标驱动调优**。

```mermaid
flowchart TD
    A[请求队列] --> B[调度器]
    B --> C[Continuous Batching]
    C --> D[PagedAttention KV Cache]
    D --> E[模型前向]
    E --> F[采样/解码]
    F --> G{完成?}
    G -->|否| C
    G -->|是| H[释放 KV Block]
    H --> B
    I[量化/TP/PP] --> E
```

## 核心机制

### 1. PagedAttention

KV Cache 被切成固定大小 block，类似操作系统分页：
- 不必按最大序列长度预留显存。
- 支持块共享，适合 parallel sampling/beam search。
- 减少外部碎片，提高可服务并发数。

### 2. Continuous Batching

传统 static batching 要等整批最慢请求完成；continuous batching 每步都可替换已结束请求，使 GPU 保持忙碌。关键指标：
- TTFT（首 token 延迟）。
- TPOT / ITL（每输出 token 延迟）。
- 总吞吐 tokens/s。
- GPU 显存利用率与 preempt 次数。

### 3. 并行与量化

- Tensor Parallel：切分权重矩阵到多 GPU。
- Pipeline Parallel：按层切分。
- Quantization：FP8/INT8/INT4 降低显存和带宽。
- KV Cache 量化：在长上下文服务中尤其有效。
- Expert Parallel：MoE 模型需要专门调度。

### 4. 多模态与 vLLM-Omni

多模态请求包含图像/音频 token，预处理和视觉编码器可能成为瓶颈。Omni 类服务统一文本、图像、音频生成时，还要管理不同输出流的解码策略和取消语义。

## 代码骨架

```python
from vllm import LLM, SamplingParams

llm = LLM(model=model_path, tensor_parallel_size=2,
          max_model_len=32768, gpu_memory_utilization=0.9)

outputs = llm.generate(
    prompts,
    SamplingParams(temperature=0.7, max_tokens=512),
)
```

工程要点：
- 先按真实 prompt/output 长度分布压测，不只用短 prompt。
- 监控 preempt、队列等待时间和 KV Cache 使用率。
- 长上下文请求会挤占并发，需限流或分池。
- 量化后必须跑质量回归，不能只看吞吐提升。

## 对比表

| 技术 | 主要收益 | 代价 |
|---|---|---|
| PagedAttention | 显存利用率 | 调度复杂 |
| Continuous Batching | 吞吐提升 | TTFT 波动 |
| Tensor Parallel | 单请求更快 | 通信开销 |
| FP8/INT8 | 显存与带宽下降 | 精度风险 |
| Speculative Decoding | 单请求延迟下降 | 草稿模型成本 |

## 面试追问链

- **Q：PagedAttention 解决什么问题？** → KV Cache 显存碎片和按最大长度预留造成的浪费。
- **Q：continuous batching 为什么提高吞吐？** → 不再等待整批最慢请求，完成请求可立即释放槽位。
- **Q：TTFT 和 TPOT 如何权衡？** → 调度偏向新请求可降低 TTFT，但可能增加正在生成请求的 TPOT。
- **Q：什么时候用 tensor parallel？** → 单卡放不下模型或单请求延迟过高时。
- **Q：KV Cache 量化有什么风险？** → 长上下文或数值敏感任务可能出现质量下降。
- **Q：多模态服务瓶颈在哪？** → 常在预处理、视觉编码器和不一致的输入长度，而不只在 LLM 主体。

## 推荐学习资源

- [vLLM 官方文档](https://docs.vllm.ai/)
- [vLLM 论文 (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180)
- [SGLang 文档](https://docs.sglang.ai/)
- [Orca: A Distributed Serving System](https://www.usenix.org/conference/osdi22/presentation/yu)

## 关联技能点

→ `llm-system`、`spec-decode`、`quant`、`onnx-trt`、`triton`、`edge-infer`

