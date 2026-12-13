+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "投机解码"
skill_id = "spec-decode"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "投机解码：小模型草稿、大模型并行验证、接受概率与吞吐加速。"
math = true
+++

# 投机解码

> **等级**：高阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`spec-decode`

## 技能概述

投机解码用"小模型快速起草、大模型并行验证"来降低自回归生成的延迟。草稿模型连续生成 $\gamma$ 个 token，目标模型一次前向并行验证这些 token；被接受的 token 直接输出，第一个被拒绝的位置按修正分布重采样，并额外接受一个 bonus token。若草稿与目标分布接近，就能在不改变目标分布的前提下把每步输出多个 token。

主线：**草稿生成 → 并行验证 → 接受/拒绝 → 修正采样 → 吞吐统计**。

```mermaid
flowchart TD
    A[当前前缀] --> B[草稿模型生成 γ 个 token]
    B --> C[目标模型一次前向验证]
    C --> D{逐 token 接受?}
    D -->|接受| E[输出已接受 token]
    D -->|拒绝第 i 个| F[按修正分布重采样]
    F --> G[输出 bonus token]
    E --> A
    G --> A
```

## 核心机制

### 1. 接受概率

对草稿分布 $q$ 和目标分布 $p$，token $x$ 的接受概率：
$$
\alpha(x)=\min\left(1,\frac{p(x)}{q(x)}\right)
$$

若拒绝，使用修正分布：
$$
p'(x)=\frac{\max(0,p(x)-q(x))}{Z}
$$

该机制保证输出分布与目标模型一致，属于无损加速。

### 2. 加速 factors

每轮草稿 $\gamma$ 个 token，期望接受长度近似：
$$
\mathbb{E}[L]\approx \sum_{i=1}^{\gamma+1}\prod_{j=1}^{i-1}\alpha_j
$$

实际加速取决于：
- 草稿模型与目标模型的分布匹配度。
- 草稿模型本身延迟。
- 目标模型 batch 并行验证效率。
- 任务输出分布是否容易预测，如摘要比开放创意更易接受。

### 3. 草稿模型选择

- 同家族小模型：分布最接近，常用。
- 蒸馏草稿：专门对齐目标模型 logits。
- n-gram / 检索草稿：极快但适用面窄。
- 多草稿头：在目标模型内部加轻量预测头。

### 4. 工程权衡

- 草稿长度 $\gamma$ 越大潜在加速越高，但拒绝浪费也更大。
- 高温度增加分布差异，接受率下降。
- 大 batch 下目标模型已充分并行，投机收益可能变小。
- 验证阶段要同时返回所有位置的 logits。

## 代码骨架：接受判定

```python
def speculative_step(prefix, draft_model, target_model, gamma=5, rng=None):
    draft_tokens, draft_probs = draft_model.sample(prefix, gamma)
    target_probs = target_model.verify(prefix, draft_tokens)  # 一次前向

    accepted = []
    for x, q, p in zip(draft_tokens, draft_probs, target_probs):
        alpha = min(1.0, p[x] / max(q[x], 1e-12))
        if rng.random() < alpha:
            accepted.append(x)
        else:
            corrected = np.maximum(0.0, p - q)
            corrected /= corrected.sum()
            accepted.append(sample(corrected, rng))
            return accepted

    # 全部接受时，从目标分布再取一个 bonus token
    accepted.append(sample(target_probs[-1], rng))
    return accepted
```

工程要点：
- 数值上要处理 $q(x)=0$ 和分布归一化。
- 草稿与目标 tokenizer 必须一致。
- 记录接受率、每步输出长度和端到端 tokens/s。
- 对延迟敏感服务设置动态 $\gamma$，避免高负载下反噬。

## 对比表

| 方法 | 是否无损 | 加速来源 | 局限 |
|---|---|---|---|
| 投机解码 | 是 | 并行验证多 token | 草稿需匹配 |
| 量化 | 近似有损/可控 | 低精度计算 | 精度风险 |
| KV Cache | 无损 | 避免重复计算 | 显存占用 |
| Early Exit | 近似 | 提前输出 | 质量波动 |
| Continuous Batching | 无损 | 提高 GPU 利用 | 调度复杂 |

## 面试追问链

- **Q：投机解码为什么不改目标分布？** → 接受概率与拒绝后的修正采样共同保证边际分布等于目标模型。
- **Q：接受率低会怎样？** → 每轮只输出 1 个 token，还要额外跑草稿模型，速度可能比原来更慢。
- **Q：草稿模型怎么选？** → 同家族小模型、蒸馏模型或轻量预测头，核心是分布接近且延迟低。
- **Q：为什么拒绝后还要 bonus token？** → 目标模型已算出下一位置 logits，可再采样一个 token 提高每步产出。
- **Q：temperature 对接受率有什么影响？** → 温度越高分布越平，草稿与目标差异通常放大，接受率下降。
- **Q：大 batch 场景收益为什么变小？** → 目标模型本来就能高效并行利用 GPU，草稿开销占比更高。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：推理与部署（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 24「推理与部署」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`具身智能 Agent（五）：推理与部署`、`Part V. 推理与部署`、`42. Agent Inference Latency`、`Fast-RUA 的“Fast”来自哪里？`、`43. KV Cache 与 Speculative Decoding`、`为什么多轮 Agent 特别适合缓存？`、`KV Cache 与多轮上下文`、`Speculative Decoding`、`44. Local VLM Serving`、`真正部署的不是一个孤立模型文件`、`45. Real2Sim 与 Sim2Real`、`Zero-shot 真机部署不等于什么都不用做`、`46. 真机集成、安全验证与结课总结`、`回到课程最开始的四个问题`、`部署流程`、`一套系统，两种优化方向`、`具身系统：HexaShell`、`具身训练与部署：Fast-RUA`

完整推导、公式与案例见课程原文：[推理与部署 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192)
- [Speculative Sampling 解读](https://huggingface.co/blog/speculative-decoding)
- [vLLM 官方文档](https://docs.vllm.ai/)
- [TensorRT-LLM 文档](https://nvidia.github.io/TensorRT-LLM/)

## 关联技能点

→ `llm`、`vllm`、`quant`、`onnx-trt`、`triton`、`fast-token`
