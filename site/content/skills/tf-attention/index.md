+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Attention"
skill_id = "tf-attention"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "注意力机制：Query-Key-Value 框架、加性与缩放点积注意力、掩蔽 softmax、多头注意力、Bahdanau 注意力；并延伸到现代高效变体 MQA/GQA/FlashAttention/MLA、稀疏与线性注意力。以动手学深度学习注意力章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 注意力机制（Attention）

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`tf-attention`

## 技能概述

注意力机制的本质是**软寻址（soft addressing）**：给定一组记忆（Key-Value 对）和一个查询（Query），根据 Query 与各 Key 的匹配度，对 Value 做加权求和。它让模型能够"按需"从海量信息里挑出相关的部分，突破了 RNN 固定长度上下文瓶颈，是 Transformer 及一切大模型的核心。

一条主线：**注意力 = 用相似度分数对 Value 加权求和**。分数怎么算（加性/点积）→ 多组并行（多头）→ 如何算得快（FlashAttention 等）。

```mermaid
flowchart LR
    Q[Query 查询] --> SCORE[评分函数<br/>score Q,K]
    K[Key 键] --> SCORE
    SCORE --> SM[softmax<br/>归一化为权重]
    SM --> WSUM[加权求和]
    V[Value 值] --> WSUM
    WSUM --> OUT[注意力输出<br/>Attention Q,K,V]
    MASK[掩蔽 mask<br/>屏蔽未来/填充位] -.-> SM
```

## Query-Key-Value 框架

注意力有三个角色：**Query**（我要找什么）、**Key**（每条记忆的索引/标签）、**Value**（记忆的实际内容）。计算分三步：

1. 用评分函数算 Query 与每个 Key 的相关度 $e_i=\mathrm{score}(\mathbf{q},\mathbf{k}_i)$；
2. softmax 归一化为权重 $\alpha_i=\frac{e^{e_i}}{\sum_j e^{e_j}}$；
3. 对 Value 加权求和 $\mathbf{o}=\sum_i \alpha_i\mathbf{v}_i$。

加性注意力把 Query 和 Key 拼起来过一个小的 MLP；点积注意力直接用内积，更快。

## 缩放点积注意力（Scaled Dot-Product）

Transformer 用的是缩放点积注意力，矩阵形式一次算出所有位置：

$$\mathrm{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V})=\mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

除以 $\sqrt{d_k}$（$d_k$ 是 Key 维度）是关键：维度高时点积数值方差大，softmax 会进入饱和区、梯度极小，缩放让分数保持在合理范围。

**掩蔽 softmax（masked softmax）**：在解码器里要屏蔽"未来"位置（防止偷看答案），在批处理里要屏蔽 padding 位——做法是把这些位置的分数设成很大的负数（如 $-10^6$），softmax 后权重近似 0。

## 多头注意力（Multi-Head）

单头注意力只能用一种方式关联。多头注意力把 Q/K/V 投影到 $h$ 个子空间并行做注意力，再拼接投影：

$$\mathrm{MultiHead}(\mathbf{Q},\mathbf{K},\mathbf{V})=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\mathbf{W}^O,\quad \mathrm{head}_i=\mathrm{Attention}(\mathbf{Q}\mathbf{W}_i^Q,\mathbf{K}\mathbf{W}_i^K,\mathbf{V}\mathbf{W}_i^V)$$

每个头可关注不同关系（语法、指代、位置等），表达力更强，计算量因每头维度降到 $d/h$ 而与单头相当。

## Bahdanau 注意力（编码器-解码器）

在 seq2seq 中，解码器每一步动态地从编码器所有隐状态里加权取信息，用**加性注意力**打分——这是注意力首次用于机器翻译，解决了固定长度上下文向量无法记住长句的问题。自注意力（见 `tf-pos`）则让序列内部每个位置 attend 到所有位置，成为 Transformer 的基石。

## 现代高效变体（延伸）

标准注意力的 $O(n^2)$ 复杂度与 KV 缓存是大模型推理瓶颈，工程上有一系列优化：

| 变体 | 核心思想 | 收益 |
|---|---|---|
| **MQA** | 所有头共享同一组 K/V | 大幅减小 KV 缓存，推理加速 |
| **GQA** | 分组共享 K/V（MQA 与 MHA 折中） | 平衡质量与速度，LLaMA2/3 采用 |
| **FlashAttention** | 分块计算 + IO 感知，避免物化 $n\times n$ 矩阵到显存 | 精确注意力、显存 $O(n)$、速度快 |
| **MLA** | 低秩压缩 K/V（DeepSeek） | 极大压缩 KV 缓存 |
| **稀疏注意力** | 只算局部/关键位置（NSA/DSA/BigBird） | 长序列降到近线性 |
| **线性注意力** | 用核技巧改写 softmax，结合状态空间 | 线性复杂度，混合架构 |

## 代码

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)   # [B,H,N,N]
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e6)
    weights = F.softmax(scores, dim=-1)
    return weights @ V

# PyTorch 内置（自动选 FlashAttention 等最优实现）
out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

# 多头投影
import torch.nn as nn
q_proj = nn.Linear(512, 512)   # 再 reshape 成 [B, H, N, d_k]
```

## 面试追问链

- **Q：注意力的本质是什么？** → 用 Query 与 Key 的相似度对 Value 加权求和，即软寻址。
- **Q：为什么要除以 $\sqrt{d_k}$？** → 防止高维点积数值过大导致 softmax 饱和、梯度消失。
- **Q：为什么要多头？** → 让模型在不同子空间/表示上并行关注不同关系，表达力更强。
- **Q：为什么要 mask？** → 解码器防止看到未来 token（因果关系），批处理屏蔽 padding。
- **Q：自注意力和交叉注意力区别？** → 自注意力 Q/K/V 来自同一序列；交叉注意力 Q 来自一个序列、K/V 来自另一个（如编码器-解码器）。
- **Q：注意力复杂度？** → 标准 $O(n^2 d)$；FlashAttention 优化 IO、稀疏/线性注意力降低长序列复杂度。
- **Q：MQA/GQA 解决什么？** → 减少 KV 头数从而大幅压缩 KV 缓存，加速大模型自回归推理。

## 推荐学习资源

- [动手学深度学习：注意力机制章节（在线版）](https://zh.d2l.ai/chapter_attention-mechanisms/)
- [Attention Is All You Need (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762)
- [FlashAttention 论文 (arXiv:2205.14135)](https://arxiv.org/abs/2205.14135)
- [GQA 论文 (arXiv:2305.13245)](https://arxiv.org/abs/2305.13245)

## 关联技能点

→ `tf-pos`、`dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
