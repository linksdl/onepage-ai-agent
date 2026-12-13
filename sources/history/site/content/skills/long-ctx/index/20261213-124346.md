+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "长上下文"
skill_id = "long-ctx"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "长上下文：RoPE 外推、位置插值与 NTK/YaRN、Ring Attention、LongLoRA、StreamingLLM 与上下文压缩。"
math = false
+++

# 长上下文

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`long-ctx`

## 技能概述

长上下文能力指模型能处理数万到百万 token 的输入，并在其中保持检索、理解和推理能力。难点不是“把序列拼进去”，而是三个约束同时存在：位置编码外推、注意力计算/显存成本、训练数据与评测覆盖。工程上通常组合 RoPE 外推、分布式注意力、长文本微调、流式记忆和上下文压缩。

主线是：**位置编码扩展 → 注意力并行 → 长文本微调 → 流式/压缩记忆 → 长程评测**。

```mermaid
flowchart TD
    A[短上下文模型] --> B[RoPE 外推/插值]
    A --> C[分布式注意力<br/>Ring/Ulysses]
    A --> D[LongLoRA 等微调]
    D --> E[长序列训练数据]
    B --> F[长上下文模型]
    C --> F
    F --> G[StreamingLLM/压缩]
    G --> H[检索与推理评测]
```

## 位置编码外推

RoPE 通过旋转编码相对位置，但训练长度之外的位置会出现分布外问题。常见扩展：

| 方法 | 思路 | 特点 |
| --- | --- | --- |
| PI（Position Interpolation） | 把长位置线性压缩到训练范围 | 简单，需少量微调 |
| NTK-aware | 调整 RoPE 基频 | 无需训练即可改善外推 |
| YaRN | NTK + 分频插值 + 温度校正 | 长上下文效果较强 |
| 基频缩放 | 调整 rope_theta | 实现简单，需评测 |
| ALiBi | 线性偏置替代显式位置 | 外推好但迁移成本 |

关键直觉：不仅要让模型“不报错”，还要保持局部分辨率与远距离区分能力。不同频率维度对插值敏感度不同，因此 YaRN/NTK 类方法会分频处理。

## 注意力并行与显存

长序列的注意力计算和 KV Cache 随长度增长：

- Ring Attention：序列分片到多卡，环形交换 K/V 块；
- Ulysses：按 head/sequence 重排通信；
- FlashAttention：IO 感知注意力，减少显存读写；
- 分布式 KV：张量并行/流水并行下拆分 KV 头；
- Chunked Prefill：把长 prompt 分块预填充，降低峰值显存（见 `infer-kv`）。

注意“能计算 128K”不等于“业务有效 128K”，还需评测长距离检索与推理。

## 长文本微调

- LongLoRA：用稀疏局部注意力训练，再保留全局能力；
- 长文档语料：书籍、代码库、长论文、对话历史；
- 训练目标：下一 token 预测、长距离检索任务、摘要问答；
- 数据混合：长文本与短文本混合，避免通用能力退化；
- 位置采样：随机窗口、课程学习逐步加长。

## 流式与压缩

| 方法 | 思路 | 适用 |
| --- | --- | --- |
| StreamingLLM | 保留 attention sink + 滑动窗口 | 超长流式对话 |
| Infini-Attention | 压缩长期记忆 | 持续交互 |
| 上下文压缩 | 摘要/抽取/向量化历史 | Agent 长任务 |
| 递归摘要 | 分层压缩历史 | 会话状态沉淀 |
| 检索增强 | 只取相关片段 | 知识密集任务 |

压缩会丢信息，必须设计“何时保留原文、何时只保留摘要、何时丢弃”的策略（见 `memory`、`lt-memory`）。

## 评测

- Needle-in-a-Haystack：不同位置插入事实并检索；
- 多跳问答：跨文档整合；
- 长摘要：覆盖首尾和中间信息；
- 长代码库理解与定位；
- Agent 长轨迹复盘；
- 有效上下文长度：性能开始显著下降的位置；
- 干扰信息鲁棒性。

不能只在开头/结尾放 needle，中间位置通常更难。

## 工程要点

- 长上下文与 RAG 互补：长窗口适合当前会话全文，RAG 适合海量知识；
- 上下文越长，提示注入面越大，需来源隔离（见 `injection-defense`）；
- 监控长请求的 TTFT、显存、cache hit rate 与截断率；
- 对超长输入先做结构化和去重，减少无效 token；
- 位置外推方法变更必须跑完整回归，尤其是短上下文任务。

## 面试追问链

1. **Q**：RoPE 外推为什么难？
   **A**：训练时只见过有限位置，长位置对应频率/相位分布外；简单拉长会导致注意力不稳定或局部分辨率下降。

2. **Q**：PI 和 NTK-aware 有什么区别？
   **A**：PI 把位置线性压缩到训练范围，需要微调恢复精度；NTK-aware 调整基频让不同频率维度更平滑外推，常可零训练改善。

3. **Q**：长上下文能替代 RAG 吗？
   **A**：不能。长窗口适合有限但完整的上下文，RAG 面向海量、动态、可过滤的知识。二者可组合，但成本与风险不同。

4. **Q**：StreamingLLM 为什么保留 attention sink？
   **A**：模型对最初少数 token 有强注意力模式，丢弃它们会导致分布突变。保留 sink 加滑窗可在流式长输入中维持稳定。

5. **Q**：如何评测长上下文是否真的有效？
   **A**：在多位置、多距离、多任务下测试，包含中间位置 needle、多跳问答、长摘要和干扰信息鲁棒性，并找有效长度拐点。

## 推荐学习资源

- [Longformer (arXiv:2004.05150)](https://arxiv.org/abs/2004.05150)
- [RoPE 外推 / Position Interpolation (arXiv:2306.15595)](https://arxiv.org/abs/2306.15595)
- [YaRN (arXiv:2309.00071)](https://arxiv.org/abs/2309.00071)
- [Ring Attention with Blockwise Transformers](https://arxiv.org/abs/2310.01889)
- [StreamingLLM (arXiv:2309.17453)](https://arxiv.org/abs/2309.17453)

## 关联技能点

`infer-kv`（KV 优化）、`llm`（大模型流程）、`memory`（记忆系统）、`lt-memory`（长期记忆）、`dist-train`（分布式训练）、`llm-eval`（评测）、`prompt-eng`（提示工程）。
