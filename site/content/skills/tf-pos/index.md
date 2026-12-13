+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "位置编码"
skill_id = "tf-pos"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "位置编码：为什么自注意力需要位置信息、绝对位置编码（正弦/可学习）、相对位置编码、RoPE 旋转位置编码、ALiBi。以动手学深度学习「自注意力和位置编码」一节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 位置编码

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`tf-pos`

## 技能概述

自注意力本身是**置换不变**的——把输入序列打乱，输出只是跟着重排，模型根本不知道 token 的先后顺序。但语言、语音都有严格顺序，所以必须显式注入位置信息：**位置编码（Positional Encoding, PE）**。动手学深度学习的自注意力一节对比了 CNN/RNN/自注意力，并给出正弦位置编码；现代大模型则多用 RoPE/ALiBi。

```mermaid
flowchart TD
    A[token 嵌入 X] --> B[+ 位置编码 PE]
    B --> C[自带位置信息的表示]
    C --> D[自注意力]
    D --> E[输出]
    F[绝对位置编码<br/>正弦 / 可学习表] -.-> B
    G[相对位置编码<br/>注意力里注入相对距离] -.-> D
    H[RoPE<br/>按位置旋转Q/K] -.-> D
    I[ALiBi<br/>注意力分数加线性偏置] -.-> D
```

## 为什么需要位置编码

- **CNN**：靠局部窗口隐含位置，但需堆叠才扩大感受野。
- **RNN**：顺序处理，天然带位置（隐状态按时序传递）。
- **自注意力**：并行处理所有 token，无顺序概念——必须外加位置编码。

把位置编码加到 token 嵌入上（$\mathbf{X}+\mathbf{P}$），让注意力能利用顺序信息。

## 绝对位置编码

**正弦/余弦编码**（Transformer 原论文）：对位置 $pos$ 和维度 $i$，

$$PE_{(pos,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),\qquad PE_{(pos,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

不同频率对应不同"波长"，让模型学到相对位置关系（$PE_{pos+k}$ 可表示为 $PE_{pos}$ 的线性组合），且能外推到训练未见的长度。

**可学习位置编码**：直接用一张可训练的 $(max\_len, d)$ 表，简单、常表现更好，但无法外推超过预设长度。

## 相对位置编码

不编码绝对位置，而是在计算注意力时注入 Query 与 Key 的**相对距离**。代表有 Transformer-XL、T5 的相对位置偏置——泛化到长序列更自然。

## RoPE（旋转位置编码）

RoPE（Rotary Position Embedding）不把位置"加到"向量上，而是**按位置旋转 Query 和 Key**：在每对维度 $(2i,2i+1)$ 上做二维旋转

$$\begin{pmatrix}q'_{2i}\\q'_{2i+1}\end{pmatrix}=\begin{pmatrix}\cos m\theta_i&-\sin m\theta_i\\ \sin m\theta_i&\cos m\theta_i\end{pmatrix}\begin{pmatrix}q_{2i}\\q_{2i+1}\end{pmatrix},\quad \theta_i=10000^{-2i/d}$$

$m$ 是位置。绝妙之处：旋转后两个 token 的内积 $\mathbf{q}'_m{}^\top\mathbf{k}'_n$ **只依赖相对位置 $m-n$**，既保留绝对编码的形式又获得相对位置表达能力，且长度外推友好。LLaMA、Qwen、Mistral 等主流 LLM 都用 RoPE。

## ALiBi

ALiBi（Attention with Linear Biases）不加位置向量，而是直接在注意力分数上加一个与距离成正比的**线性惩罚偏置**：$\mathrm{score}_{ij}=\mathbf{q}_i\mathbf{k}_j/\sqrt d - \lambda|i-j|$（每个头不同斜率 $\lambda$）。距离越远分数越低，天然鼓励局部性，外推长序列表现好，实现极简。

## 代码

```python
import torch

def sinusoidal_pe(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2) * (-(torch.log(torch.tensor(10000.0))) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe                              # [max_len, d_model]

# RoPE：对 q/k 的每对维度做旋转
def rotate_half(x):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)

def apply_rope(q, k, cos, sin):
    return q*cos + rotate_half(q)*sin, k*cos + rotate_half(k)*sin
```

## 面试追问链

- **Q：为什么自注意力需要位置编码？** → 自注意力并行处理、置换不变，不含顺序信息。
- **Q：正弦编码为什么能表达相对位置？** → $PE_{pos+k}$ 是 $PE_{pos}$ 的线性组合，不同频率编码不同尺度距离。
- **Q：可学习 vs 正弦位置编码？** → 可学习更灵活但无法外推超长；正弦可外推但表达固定。
- **Q：RoPE 好在哪？** → 旋转 Q/K 后内积只依赖相对距离，兼具绝对形式与相对表达，长度外推好，成 LLM 主流。
- **Q：RoPE 为什么能外推？** → 基于三角函数的连续旋转，对未见位置也能计算，配合 NTK/缩放等技巧可扩展上下文。
- **Q：ALiBi 思路？** → 注意力分数直接减距离线性偏置，无需位置向量，简单且长序列外推好。
- **Q：绝对 vs 相对位置编码？** → 绝对给每个位置一个编码；相对编码 token 间距离，泛化长序列更自然。

## 推荐学习资源

- [动手学深度学习：自注意力和位置编码（在线版）](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html)
- [RoPE 论文 (arXiv:2104.09864)](https://arxiv.org/abs/2104.09864)
- [ALiBi 论文 (arXiv:2108.12409)](https://arxiv.org/abs/2108.12409)
- [Transformer 原论文 (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762)

## 关联技能点

→ `dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
