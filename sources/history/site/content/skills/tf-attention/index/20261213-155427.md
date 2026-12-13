+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Attention"
skill_id = "tf-attention"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 14:05"
version = 2
description = "注意力机制：自主/非自主提示、Query-Key-Value 统一汇聚框架、评分函数家族（加性注意力 vs 缩放点积注意力）及其选择法则、掩蔽 softmax 与有效长度、多头注意力、Bahdanau 注意力；并延伸到现代高效变体 MQA/GQA/FlashAttention/MLA、稀疏与线性注意力。以动手学深度学习注意力章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 注意力机制（Attention）

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`tf-attention`

## 技能概述

注意力机制的本质是**软寻址（soft addressing）**：给定一组记忆（Key-Value 对）和一个查询（Query），根据 Query 与各 Key 的匹配度，对 Value 做加权求和。它让模型能够"按需"从海量信息里挑出相关的部分，突破了 RNN 固定长度上下文瓶颈，是 Transformer 及一切大模型的核心。

这个框架来自人类的**双组件注意力**直觉：注意力有两类提示——**非自主性提示**（由环境的突出性自动触发，如一堆黑白物品里的红杯子）和**自主性提示**（由主观意愿主动引导，如决定去读书）。落到神经网络里：

- **Query（查询）= 自主性提示**："我现在要找什么"；
- **Key（键）= 非自主性提示**：每条记忆的索引/标签，用来和 Query 匹配；
- **Value（值）= 感官输入**：记忆的实际内容，Key 与 Value 成对。

**正是"自主性提示（Query）"的存在，把注意力机制与全连接层、汇聚层区分开**——后者的选择是固定的（只是对输入做加权），注意力的选择由查询动态决定。

一条主线：**注意力 = 用评分函数算相似度 → softmax 归一化 → 对 Value 加权求和**。评分函数怎么选（加性/点积）→ 多组并行（多头）→ 如何算得快（FlashAttention 等）。

```mermaid
flowchart LR
    Q[Query 查询<br/>自主性提示] --> SCORE[评分函数 a q,k]
    K[Key 键<br/>非自主性提示] --> SCORE
    SCORE --> SM[softmax<br/>归一化为权重]
    SM --> WSUM[加权求和<br/>注意力汇聚]
    V[Value 值<br/>感官输入] -.配对.-> K
    V --> WSUM
    WSUM --> OUT[注意力输出 f q,K,V]
    MASK[掩蔽 mask<br/>padding / 未来位] -.-> SM
```

## 统一汇聚框架（Query-Key-Value）

注意力汇聚函数 $f$ 把查询 $\mathbf q$ 和 $m$ 个键值对 $(\mathbf k_1,\mathbf v_1),\ldots,(\mathbf k_m,\mathbf v_m)$ 映射为值的加权和：

$$f\!\left(\mathbf q,(\mathbf k_1,\mathbf v_1),\ldots,(\mathbf k_m,\mathbf v_m)\right)=\sum_{i=1}^{m}\alpha(\mathbf q,\mathbf k_i)\,\mathbf v_i \in \mathbb{R}^v,$$

其中注意力权重（标量）由**评分函数** $a$ 把 Query 和 Key 映射成标量后，再经 softmax 得到：

$$\alpha(\mathbf q,\mathbf k_i)=\mathrm{softmax}\big(a(\mathbf q,\mathbf k_i)\big)=\frac{\exp\big(a(\mathbf q,\mathbf k_i)\big)}{\sum_{j=1}^{m}\exp\big(a(\mathbf q,\mathbf k_j)\big)}\in\mathbb{R}.$$

因为权重是概率分布（和为 1），加权和的**本质是加权平均**。关键结论：**选择不同的评分函数 $a$，就得到不同的注意力汇聚操作**——理解这一点，就理解了后面所有变体（加性、点积、多头、Flash）的共同骨架。

### 具体起点：Nadaraya-Watson 核回归（1964）

注意力汇聚不是凭空来的，它的一个完整雏形是 1964 年的 Nadaraya-Watson 核回归。给定数据 $\{(x_i,y_i)\}$，预测新输入 $x$：

$$f(x)=\sum_{i=1}^{n}\frac{K(x-x_i)}{\sum_{j=1}^{n}K(x-x_j)}\,y_i.$$

取高斯核 $K(u)=\tfrac{1}{\sqrt{2\pi}}e^{-u^2/2}$ 代入，就得到注意力汇聚的形式：

$$f(x)=\sum_{i=1}^n \mathrm{softmax}\!\left(-\tfrac12(x-x_i)^2\right)y_i=\sum_i \alpha(x,x_i)\,y_i.$$

这里 $x$ 是 Query、$(x_i,y_i)$ 是键值对，**权重就是"键离查询越近、分到的注意力越大"**。这是一个**非参数**模型（无学习参数，靠核函数距离打分）；把评分函数 $-\tfrac12(x-x_i)^2$ 换成可学习的加性/点积函数，就得到现代注意力——这条"非参数核回归 → 可学习注意力"的脉络是理解注意力本质的直观锚点。

## 评分函数家族：加性 vs 缩放点积

| 评分函数 | 公式 | 适用条件 | 特点 |
|---|---|---|---|
| **加性注意力**（Bahdanau） | $a(\mathbf q,\mathbf k)=\mathbf w_v^\top\tanh(\mathbf W_q\mathbf q+\mathbf W_k\mathbf k)$ | Query 与 Key **长度不同**时 | 把 q、k 分别投影到隐维 $h$ 后相加、过 $\tanh$，再用 $\mathbf w_v$ 打分；含可学习参数，表达力更强但慢 |
| **缩放点积注意力** | $a(\mathbf q,\mathbf k)=\mathbf q^\top\mathbf k/\sqrt{d}$ | Query 与 Key **长度相同** $d$ 时 | 只需矩阵乘法，计算效率更高；Transformer 采用 |

**选择法则**：q、k 是不同长度的矢量 → 用加性注意力；长度相同 → 用缩放点积注意力，效率更高。

### 加性注意力（Additive Attention）

当 Query（维度 $q$）和 Key（维度 $k$）长度不同，无法直接做内积，用带参数的加性注意力：

$$a(\mathbf q,\mathbf k)=\mathbf w_v^\top\tanh(\mathbf W_q\mathbf q+\mathbf W_k\mathbf k)\in\mathbb{R},$$

其中 $\mathbf W_q\in\mathbb{R}^{h\times q}$、$\mathbf W_k\in\mathbb{R}^{h\times k}$、$\mathbf w_v\in\mathbb{R}^{h}$ 均为可学习参数，$h$ 是隐藏单元数（超参）。用 $\tanh$ 激活、禁用偏置。注意它和 Bahdanau 注意力是同一个东西——在 seq2seq 里用它对编码器隐状态打分，解决了固定长度上下文向量记不住长句的问题。

### 缩放点积注意力（Scaled Dot-Product）

点积注意力更快，但要求 q、k 等长（维度 $d$）。**为什么除以 $\sqrt d$（统计推导）**：若 q、k 的各元素独立、零均值、单位方差，则点积 $\mathbf q^\top\mathbf k=\sum_{i=1}^{d}q_i k_i$ 的均值为 0、**方差为 $d$**；维度越高方差越大，softmax 会进入饱和区、梯度极小。除以 $\sqrt d$ 使方差回到 1，把分数保持在合理范围。

矩阵形式一次算出所有位置（$\mathbf Q\in\mathbb{R}^{n\times d},\mathbf K\in\mathbb{R}^{m\times d},\mathbf V\in\mathbb{R}^{m\times v}$）：

$$\mathrm{Attention}(\mathbf Q,\mathbf K,\mathbf V)=\mathrm{softmax}\!\left(\frac{\mathbf Q\mathbf K^\top}{\sqrt{d}}\right)\mathbf V\in\mathbb{R}^{n\times v}.$$

## 掩蔽 softmax（Masked Softmax）

softmax 输出概率分布，但并非所有 Value 都该参与汇聚。做法统一：**把要屏蔽位置的分数设为很大的负数（如 $-10^6$），softmax 后权重近似 0**。两类用途要分清：

- **padding mask（有效长度 valid_lens）**：批处理里短序列被填充了无意义词元，指定有效序列长度（1D 按样本、2D 按每行），只让有意义的词元参与汇聚；
- **causal mask（未来位）**：解码器里屏蔽"未来"位置，防止偷看答案，保证自回归因果性。

## 多头注意力（Multi-Head）

单头注意力只能用一种方式关联。多头注意力把 Q/K/V 投影到 $h$ 个子空间并行做注意力，再拼接投影：

$$\mathrm{MultiHead}(\mathbf Q,\mathbf K,\mathbf V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\mathbf W^O,\quad \mathrm{head}_i=\mathrm{Attention}(\mathbf Q\mathbf W_i^Q,\mathbf K\mathbf W_i^K,\mathbf V\mathbf W_i^V)$$

每个头可关注不同关系（语法、指代、位置等），表达力更强，计算量因每头维度降到 $d/h$ 而与单头相当。自注意力（见 `tf-pos`）让序列内部每个位置 attend 到所有位置，是 Transformer 的基石。

## 注意力的可视化

注意力权重可以用热力图（heatmap）观察：行是 Query、列是 Key，格子颜色深浅表示权重大小。d2l 的 `show_heatmaps` 输入形状为（行数、列数、查询数、键数）。一个极端例子：权重矩阵取单位阵时，仅当 Query 与 Key 相同权重为 1——即精确"寻址"。这是分析模型关注什么、排查注意力坍缩的常用手段。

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
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def masked_softmax(X, valid_lens=None):
    """掩蔽 softmax：超出有效长度的位置置 -1e6，softmax 后权重近似 0"""
    if valid_lens is None:
        return F.softmax(X, dim=-1)
    shape = X.shape
    if valid_lens.dim() == 1:
        valid_lens = torch.repeat_interleave(valid_lens, shape[1])
    else:
        valid_lens = valid_lens.reshape(-1)
    X = X.reshape(-1, shape[-1])
    mask = torch.arange(shape[-1])[None, :] < valid_lens[:, None]
    X = X.masked_fill(~mask, -1e6)
    return F.softmax(X, dim=-1).reshape(shape)

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)   # [B,H,N,N]
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e6)
    weights = F.softmax(scores, dim=-1)
    return weights @ V

class AdditiveAttention(nn.Module):
    """加性注意力：q、k 长度可不同"""
    def __init__(self, key_size, query_size, num_hiddens, dropout):
        super().__init__()
        self.W_k = nn.Linear(key_size, num_hiddens, bias=False)
        self.W_q = nn.Linear(query_size, num_hiddens, bias=False)
        self.w_v = nn.Linear(num_hiddens, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, valid_lens=None):
        # queries:(B, n_q, q)  keys:(B, m, k)  values:(B, m, v)
        features = torch.tanh(self.W_q(queries).unsqueeze(2)
                              + self.W_k(keys).unsqueeze(1))     # 广播相加
        scores = self.w_v(features).squeeze(-1)                    # (B, n_q, m)
        self.attention_weights = masked_softmax(scores, valid_lens)
        return torch.bmm(self.dropout(self.attention_weights), values)

# PyTorch 内置（自动选 FlashAttention 等最优实现）
out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

# 多头投影
q_proj = nn.Linear(512, 512)   # 再 reshape 成 [B, H, N, d_k]
```

## 面试追问链

- **Q：注意力的本质是什么？** → 软寻址：用 Query 与 Key 的相似度对 Value 加权（平均）求和；Query 即自主性提示，是它把注意力与全连接/汇聚层区分开。
- **Q：统一汇聚框架怎么写？** → $f=\sum_i \mathrm{softmax}(a(q,k_i))\,v_i$；不同评分函数 $a$ 产生不同注意力。
- **Q：注意力的核回归起源？** → Nadaraya-Watson 核回归 $f(x)=\sum_i \mathrm{softmax}(-\tfrac12(x-x_i)^2)y_i$ 就是"键离查询越近、权重越大"的加权平均，是非参数注意力；把评分函数换成可学习版本即现代注意力。
- **Q：加性注意力和点积注意力分别什么时候用？** → q、k 长度不同用加性（带参数、可对齐维度）；长度相同用缩放点积（纯矩阵乘、更快）。
- **Q：为什么要除以 $\sqrt{d_k}$？** → q、k 元素零均值单位方差时点积方差为 $d$，除以 $\sqrt d$ 把方差拉回 1，防止 softmax 饱和、梯度消失。
- **Q：为什么要多头？** → 让模型在不同子空间/表示上并行关注不同关系，表达力更强，单头维度降到 $d/h$ 使总计算量相当。
- **Q：为什么要 mask？两种 mask 区别？** → 都把屏蔽位分数设为大负数；padding mask 屏蔽填充词元（按有效长度），causal mask 屏蔽未来 token 保证因果。
- **Q：自注意力和交叉注意力区别？** → 自注意力 Q/K/V 来自同一序列；交叉注意力 Q 来自一个序列、K/V 来自另一个（如编码器-解码器）。
- **Q：注意力复杂度？** → 标准 $O(n^2 d)$；FlashAttention 优化 IO、稀疏/线性注意力降低长序列复杂度。
- **Q：MQA/GQA 解决什么？** → 减少 KV 头数从而大幅压缩 KV 缓存，加速大模型自回归推理。
- **Q（练习）：只改键的值，加性与点积注意力权重还一样吗？** → 键相同则 Query 无法区分，两者都得到均匀权重（由有效长度决定）；键不同则不再相同。
- **Q（练习）：q、k 长度不同时，能否只用矩阵乘法设计评分函数？** → 先把 q、k 投影到同一维度再做内积即可（本质就是加性注意力的投影思路）。

## 推荐学习资源

- [动手学深度学习：注意力机制章节（在线版）](https://zh.d2l.ai/chapter_attention-mechanisms/)
- [动手学深度学习：Nadaraya-Watson 核回归（在线版）](https://zh.d2l.ai/chapter_attention-mechanisms/nadaraya-waston.html)
- [Attention Is All You Need (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762)
- [FlashAttention 论文 (arXiv:2205.14135)](https://arxiv.org/abs/2205.14135)
- [GQA 论文 (arXiv:2305.13245)](https://arxiv.org/abs/2305.13245)

## 关联技能点

→ `tf-pos`、`dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
