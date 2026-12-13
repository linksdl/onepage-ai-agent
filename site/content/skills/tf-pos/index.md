+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "位置编码"
skill_id = "tf-pos"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:50"
version = 4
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

## 自注意力：Q = K = V = X

自注意力就是让同一组词元**同时充当查询、键和值**：每个 Query 都 attend 到所有键值对。给定输入序列 $\mathbf{x}_1,\ldots,\mathbf{x}_n$（$\mathbf{x}_i\in\mathbb{R}^d$），输出等长序列：

$$\mathbf{y}_i=f\big(\mathbf{x}_i,(\mathbf{x}_1,\mathbf{x}_1),\ldots,(\mathbf{x}_n,\mathbf{x}_n)\big)\in\mathbb{R}^d.$$

因为 Q、K、V 来自同一组输入，叫**自注意力**（self-attention，又称内部注意力）；若 Q 来自一处、K/V 来自另一处（如编码器-解码器），则是**交叉注意力**。

## CNN / RNN / 自注意力对比

三者都把 $n$ 个 $d$ 维词元映射为等长序列。关键差异在**计算复杂度、顺序操作、最大路径长度**（路径越短越易学远距离依赖）：

| 架构 | 计算复杂度 | 顺序操作 | 最大路径长度 |
|---|---|---|---|
| **CNN**（核宽 $k$） | $\mathcal{O}(knd^2)$ | $\mathcal{O}(1)$ | $\mathcal{O}(n/k)$ |
| **RNN** | $\mathcal{O}(nd^2)$ | $\mathcal{O}(n)$（无法并行） | $\mathcal{O}(n)$ |
| **自注意力** | $\mathcal{O}(n^2d)$ | $\mathcal{O}(1)$（可并行） | $\mathcal{O}(1)$ |

CNN 和自注意力都能并行，且自注意力最大路径长度最短（任意两位置直接相连）；但它的复杂度对序列长度是**二次**的，长序列会非常慢——这正是 FlashAttention、稀疏/线性注意力的动机（见 `tf-attention`）。

## 为什么需要位置编码

- **CNN**：靠局部窗口隐含位置，但需堆叠才扩大感受野。
- **RNN**：顺序处理，天然带位置（隐状态按时序传递）。
- **自注意力**：并行处理所有 token、置换不变，无顺序概念——必须外加位置编码。

把位置编码加到 token 嵌入上（$\mathbf{X}+\mathbf{P}$），让注意力能利用顺序信息。编码矩阵里**行是位置、列是维度**，低序号列频率高、高序号列频率低。

## 绝对位置编码

**正弦/余弦编码**（Transformer 原论文）：对位置 $pos$ 和维度 $i$，

$$PE_{(pos,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),\qquad PE_{(pos,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

不同频率对应不同"波长"，让模型学到相对位置关系，且能外推到训练未见的长度。为什么能表达**相对位置**：令 $\omega_j=1/10000^{2j/d}$，对任意偏移 $\delta$，位置 $i+\delta$ 的编码可由位置 $i$ 的编码经一个二维旋转线性投影得到——

$$\begin{pmatrix}p_{i+\delta,2j}\\ p_{i+\delta,2j+1}\end{pmatrix}=\begin{pmatrix}\cos\delta\omega_j&\sin\delta\omega_j\\ -\sin\delta\omega_j&\cos\delta\omega_j\end{pmatrix}\begin{pmatrix}p_{i,2j}\\ p_{i,2j+1}\end{pmatrix}$$

这个 $2\times2$ 旋转矩阵**与位置 $i$ 无关**（只依赖偏移 $\delta$），所以线性层能学到相对位置关系。这也解释了为什么用连续三角函数而非二进制：更省空间、可微分、可外推。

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

- **Q：什么是自注意力？和交叉注意力区别？** → Q=K=V 来自同一序列即自注意力；Q 来自一处、K/V 来自另一处是交叉注意力。
- **Q：CNN / RNN / 自注意力对比？** → 复杂度 $\mathcal{O}(knd^2)/\mathcal{O}(nd^2)/\mathcal{O}(n^2d)$；顺序操作 $\mathcal{O}(1)/\mathcal{O}(n)/\mathcal{O}(1)$；最大路径 $\mathcal{O}(n/k)/\mathcal{O}(n)/\mathcal{O}(1)$。自注意力最并行、路径最短，但长序列二次复杂度最慢。
- **Q：为什么自注意力需要位置编码？** → 自注意力并行处理、置换不变，不含顺序信息。
- **Q：正弦编码为什么能表达相对位置？** → $PE_{i+\delta}$ 可由 $PE_i$ 经一个只依赖 $\delta$、与 $i$ 无关的 $2\times2$ 旋转线性投影得到，不同频率编码不同尺度距离。
- **Q（练习）：堆叠纯自注意力层表示序列有什么问题？** → 没有位置信息时序列顺序无法区分；且无递归/卷积的归纳偏置，需要大量数据，二次复杂度也难堆叠很深的长序列。
- **Q：可学习 vs 正弦位置编码？** → 可学习更灵活但无法外推超长；正弦可外推但表达固定。
- **Q：RoPE 好在哪？** → 旋转 Q/K 后内积只依赖相对距离，兼具绝对形式与相对表达，长度外推好，成 LLM 主流。
- **Q：RoPE 为什么能外推？** → 基于三角函数的连续旋转，对未见位置也能计算，配合 NTK/缩放等技巧可扩展上下文。
- **Q：ALiBi 思路？** → 注意力分数直接减距离线性偏置，无需位置向量，简单且长序列外推好。
- **Q：绝对 vs 相对位置编码？** → 绝对给每个位置一个编码；相对编码 token 间距离，泛化长序列更自然。

<!-- course-full-migration:d2l:self-attention-and-positional-encoding -->
## 自注意力和位置编码

在深度学习中，经常使用卷积神经网络（CNN）或循环神经网络（RNN）对序列进行编码。
想象一下，有了注意力机制之后，我们将词元序列输入注意力池化中，
以便同一组词元同时充当查询、键和值。
具体来说，每个查询都会关注所有的键－值对并生成一个注意力输出。
由于查询、键和值来自同一组输入，因此被称为
*自注意力*（self-attention）
 Lin 等（2017）、Vaswani 等（2017），
也被称为*内部注意力*（intra-attention） Cheng 等（2016）、Parikh 等（2016）、Paulus 等（2017）。
本节将使用自注意力进行序列编码，以及如何使用序列的顺序作为补充信息。

```python
from d2l import mxnet as d2l
import math
from mxnet import autograd, np, npx
from mxnet.gluon import nn
npx.set_np()
```

```python
#@tab pytorch
from d2l import torch as d2l
import math
import torch
from torch import nn
```

```python
#@tab tensorflow
from d2l import tensorflow as d2l
import numpy as np
import tensorflow as tf
```

```python
#@tab paddle
from d2l import paddle as d2l
import math
import warnings
warnings.filterwarnings("ignore")
import paddle
from paddle import nn
```

### [**自注意力**]

给定一个由词元组成的输入序列$\mathbf{x}_1, \ldots, \mathbf{x}_n$，
其中任意$\mathbf{x}_i \in \mathbb{R}^d$（$1 \leq i \leq n$）。
该序列的自注意力输出为一个长度相同的序列
$\mathbf{y}_1, \ldots, \mathbf{y}_n$，其中：

$$\mathbf{y}_i = f(\mathbf{x}_i, (\mathbf{x}_1, \mathbf{x}_1), \ldots, (\mathbf{x}_n, \mathbf{x}_n)) \in \mathbb{R}^d$$

根据 上式中定义的注意力汇聚函数$f$。
下面的代码片段是基于多头注意力对一个张量完成自注意力的计算，
张量的形状为（批量大小，时间步的数目或词元序列的长度，$d$）。
输出与输入的张量形状相同。

```python
num_hiddens, num_heads = 100, 5
attention = d2l.MultiHeadAttention(num_hiddens, num_heads, 0.5)
attention.initialize()
```

```python
#@tab pytorch
num_hiddens, num_heads = 100, 5
attention = d2l.MultiHeadAttention(num_hiddens, num_hiddens, num_hiddens,
                                   num_hiddens, num_heads, 0.5)
attention.eval()
```

```python
#@tab tensorflow
num_hiddens, num_heads = 100, 5
attention = d2l.MultiHeadAttention(num_hiddens, num_hiddens, num_hiddens,
                                   num_hiddens, num_heads, 0.5)
```

```python
#@tab paddle
num_hiddens, num_heads = 100, 5
attention = d2l.MultiHeadAttention(num_hiddens, num_hiddens, num_hiddens,
                                   num_hiddens, num_heads, 0.5)
attention.eval()
```

```python
#@tab mxnet, pytorch, paddle
batch_size, num_queries, valid_lens = 2, 4, d2l.tensor([3, 2])
X = d2l.ones((batch_size, num_queries, num_hiddens))
attention(X, X, X, valid_lens).shape
```

```python
#@tab tensorflow
batch_size, num_queries, valid_lens = 2, 4, tf.constant([3, 2])
X = tf.ones((batch_size, num_queries, num_hiddens))
attention(X, X, X, valid_lens, training=False).shape
```

### 比较卷积神经网络、循环神经网络和自注意力

接下来比较下面几个架构，目标都是将由$n$个词元组成的序列映射到另一个长度相等的序列，其中的每个输入词元或输出词元都由$d$维向量表示。具体来说，将比较的是卷积神经网络、循环神经网络和自注意力这几个架构的计算复杂性、顺序操作和最大路径长度。请注意，顺序操作会妨碍并行计算，而任意的序列位置组合之间的路径越短，则能更轻松地学习序列中的远距离依赖关系 Hochreiter 等（2001）。

![比较卷积神经网络（填充词元被忽略）、循环神经网络和自注意力三种架构](/img/d2l/cnn-rnn-self-attention.svg)

考虑一个卷积核大小为$k$的卷积层。
在后面的章节将提供关于使用卷积神经网络处理序列的更多详细信息。
目前只需要知道的是，由于序列长度是$n$，输入和输出的通道数量都是$d$，
所以卷积层的计算复杂度为$\mathcal{O}(knd^2)$。
如 下图所示，
卷积神经网络是分层的，因此为有$\mathcal{O}(1)$个顺序操作，
最大路径长度为$\mathcal{O}(n/k)$。
例如，$\mathbf{x}_1$和$\mathbf{x}_5$处于
 下图中卷积核大小为3的双层卷积神经网络的感受野内。

当更新循环神经网络的隐状态时，
$d \times d$权重矩阵和$d$维隐状态的乘法计算复杂度为$\mathcal{O}(d^2)$。
由于序列长度为$n$，因此循环神经网络层的计算复杂度为$\mathcal{O}(nd^2)$。
根据 下图，
有$\mathcal{O}(n)$个顺序操作无法并行化，最大路径长度也是$\mathcal{O}(n)$。

在自注意力中，查询、键和值都是$n \times d$矩阵。
考虑 上式中缩放的”点－积“注意力，
其中$n \times d$矩阵乘以$d \times n$矩阵。
之后输出的$n \times n$矩阵乘以$n \times d$矩阵。
因此，自注意力具有$\mathcal{O}(n^2d)$计算复杂性。
正如在 下图中所讲，
每个词元都通过自注意力直接连接到任何其他词元。
因此，有$\mathcal{O}(1)$个顺序操作可以并行计算，
最大路径长度也是$\mathcal{O}(1)$。

总而言之，卷积神经网络和自注意力都拥有并行计算的优势，
而且自注意力的最大路径长度最短。
但是因为其计算复杂度是关于序列长度的二次方，所以在很长的序列中计算会非常慢。

### [**位置编码**]

在处理词元序列时，循环神经网络是逐个的重复地处理词元的，
而自注意力则因为并行计算而放弃了顺序操作。
为了使用序列的顺序信息，通过在输入表示中添加
*位置编码*（positional encoding）来注入绝对的或相对的位置信息。
位置编码可以通过学习得到也可以直接固定得到。
接下来描述的是基于正弦函数和余弦函数的固定位置编码
 Vaswani 等（2017）。

假设输入表示$\mathbf{X} \in \mathbb{R}^{n \times d}$
包含一个序列中$n$个词元的$d$维嵌入表示。
位置编码使用相同形状的位置嵌入矩阵
$\mathbf{P} \in \mathbb{R}^{n \times d}$输出$\mathbf{X} + \mathbf{P}$，
矩阵第$i$行、第$2j$列和$2j+1$列上的元素为：

$$\begin{aligned} p_{i, 2j} &= \sin\left(\frac{i}{10000^{2j/d}}\right),\\p_{i, 2j+1} &= \cos\left(\frac{i}{10000^{2j/d}}\right).\end{aligned}$$

乍一看，这种基于三角函数的设计看起来很奇怪。
在解释这个设计之前，让我们先在下面的`PositionalEncoding`类中实现它。

```python
#@save
class PositionalEncoding(nn.Block):
    """位置编码"""
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        # 创建一个足够长的P
        self.P = d2l.zeros((1, max_len, num_hiddens))
        X = d2l.arange(max_len).reshape(-1, 1) / np.power(
            10000, np.arange(0, num_hiddens, 2) / num_hiddens)
        self.P[:, :, 0::2] = np.sin(X)
        self.P[:, :, 1::2] = np.cos(X)

    def forward(self, X):
        X = X + self.P[:, :X.shape[1], :].as_in_ctx(X.ctx)
        return self.dropout(X)
```

```python
#@tab pytorch
#@save
class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        # 创建一个足够长的P
        self.P = d2l.zeros((1, max_len, num_hiddens))
        X = d2l.arange(max_len, dtype=torch.float32).reshape(
            -1, 1) / torch.pow(10000, torch.arange(
            0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)
        self.P[:, :, 0::2] = torch.sin(X)
        self.P[:, :, 1::2] = torch.cos(X)

    def forward(self, X):
        X = X + self.P[:, :X.shape[1], :].to(X.device)
        return self.dropout(X)
```

```python
#@tab tensorflow
#@save
class PositionalEncoding(tf.keras.layers.Layer):
    """位置编码"""
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super().__init__()
        self.dropout = tf.keras.layers.Dropout(dropout)
        # 创建一个足够长的P
        self.P = np.zeros((1, max_len, num_hiddens))
        X = np.arange(max_len, dtype=np.float32).reshape(
            -1,1)/np.power(10000, np.arange(
            0, num_hiddens, 2, dtype=np.float32) / num_hiddens)
        self.P[:, :, 0::2] = np.sin(X)
        self.P[:, :, 1::2] = np.cos(X)
        
    def call(self, X, **kwargs):
        X = X + self.P[:, :X.shape[1], :]
        return self.dropout(X, **kwargs)
```

```python
#@tab paddle
#@save
class PositionalEncoding(nn.Layer):
    """位置编码"""
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        # 创建一个足够长的P
        self.P = paddle.zeros((1, max_len, num_hiddens))
        X = paddle.arange(max_len, dtype=paddle.float32).reshape(
            (-1, 1)) / paddle.pow(paddle.to_tensor([10000.0]), paddle.arange(
            0, num_hiddens, 2, dtype=paddle.float32) / num_hiddens)
        self.P[:, :, 0::2] = paddle.sin(X)
        self.P[:, :, 1::2] = paddle.cos(X)

    def forward(self, X):
        X = X + self.P[:, :X.shape[1], :]
        return self.dropout(X)
```

在位置嵌入矩阵$\mathbf{P}$中，
[**行代表词元在序列中的位置，列代表位置编码的不同维度**]。
从下面的例子中可以看到位置嵌入矩阵的第$6$列和第$7$列的频率高于第$8$列和第$9$列。
第$6$列和第$7$列之间的偏移量（第$8$列和第$9$列相同）是由于正弦函数和余弦函数的交替。

```python
encoding_dim, num_steps = 32, 60
pos_encoding = PositionalEncoding(encoding_dim, 0)
pos_encoding.initialize()
X = pos_encoding(np.zeros((1, num_steps, encoding_dim)))
P = pos_encoding.P[:, :X.shape[1], :]
d2l.plot(d2l.arange(num_steps), P[0, :, 6:10].T, xlabel='Row (position)',
         figsize=(6, 2.5), legend=["Col %d" % d for d in d2l.arange(6, 10)])
```

```python
#@tab pytorch
encoding_dim, num_steps = 32, 60
pos_encoding = PositionalEncoding(encoding_dim, 0)
pos_encoding.eval()
X = pos_encoding(d2l.zeros((1, num_steps, encoding_dim)))
P = pos_encoding.P[:, :X.shape[1], :]
d2l.plot(d2l.arange(num_steps), P[0, :, 6:10].T, xlabel='Row (position)',
         figsize=(6, 2.5), legend=["Col %d" % d for d in d2l.arange(6, 10)])
```

```python
#@tab tensorflow
encoding_dim, num_steps = 32, 60
pos_encoding = PositionalEncoding(encoding_dim, 0)
X = pos_encoding(tf.zeros((1, num_steps, encoding_dim)), training=False)
P = pos_encoding.P[:, :X.shape[1], :]
d2l.plot(np.arange(num_steps), P[0, :, 6:10].T, xlabel='Row (position)',
         figsize=(6, 2.5), legend=["Col %d" % d for d in np.arange(6, 10)])
```

```python
#@tab paddle
encoding_dim, num_steps = 32, 60
pos_encoding = PositionalEncoding(encoding_dim, 0)
pos_encoding.eval()
X = pos_encoding(paddle.zeros((1, num_steps, encoding_dim)))
P = pos_encoding.P[:, :X.shape[1], :]
d2l.plot(paddle.arange(num_steps), P[0, :, 6:10].T, xlabel='Row (position)',
         figsize=(6, 2.5), legend=["Col %d" % d for d in paddle.arange(6, 10)])
```

#### 绝对位置信息

为了明白沿着编码维度单调降低的频率与绝对位置信息的关系，
让我们打印出$0, 1, \ldots, 7$的[**二进制表示**]形式。
正如所看到的，每个数字、每两个数字和每四个数字上的比特值
在第一个最低位、第二个最低位和第三个最低位上分别交替。

```python
#@tab all
for i in range(8):
    print(f'{i}的二进制是：{i:>03b}')
```

在二进制表示中，较高比特位的交替频率低于较低比特位，
与下面的热图所示相似，只是位置编码通过使用三角函数[**在编码维度上降低频率**]。
由于输出是浮点数，因此此类连续表示比二进制表示法更节省空间。

```python
P = np.expand_dims(np.expand_dims(P[0, :, :], 0), 0)
d2l.show_heatmaps(P, xlabel='Column (encoding dimension)',
                  ylabel='Row (position)', figsize=(3.5, 4), cmap='Blues')
```

```python
#@tab pytorch
P = P[0, :, :].unsqueeze(0).unsqueeze(0)
d2l.show_heatmaps(P, xlabel='Column (encoding dimension)',
                  ylabel='Row (position)', figsize=(3.5, 4), cmap='Blues')
```

```python
#@tab tensorflow
P = tf.expand_dims(tf.expand_dims(P[0, :, :], axis=0), axis=0)
d2l.show_heatmaps(P, xlabel='Column (encoding dimension)',
                  ylabel='Row (position)', figsize=(3.5, 4), cmap='Blues')
```

```python
#@tab paddle
P = P[0, :, :].unsqueeze(0).unsqueeze(0)
d2l.show_heatmaps(P, xlabel='Column (encoding dimension)',
                  ylabel='Row (position)', figsize=(3.5, 4), cmap='Blues')
```

#### 相对位置信息

除了捕获绝对位置信息之外，上述的位置编码还允许模型学习得到输入序列中相对位置信息。
这是因为对于任何确定的位置偏移$\delta$，位置$i + \delta$处
的位置编码可以线性投影位置$i$处的位置编码来表示。

这种投影的数学解释是，令$\omega_j = 1/10000^{2j/d}$，
对于任何确定的位置偏移$\delta$，
 上式中的任何一对
$(p_{i, 2j}, p_{i, 2j+1})$都可以线性投影到
$(p_{i+\delta, 2j}, p_{i+\delta, 2j+1})$：

$$\begin{aligned}
&\begin{bmatrix} \cos(\delta \omega_j) & \sin(\delta \omega_j) \\  -\sin(\delta \omega_j) & \cos(\delta \omega_j) \\ \end{bmatrix}
\begin{bmatrix} p_{i, 2j} \\  p_{i, 2j+1} \\ \end{bmatrix}\\
=&\begin{bmatrix} \cos(\delta \omega_j) \sin(i \omega_j) + \sin(\delta \omega_j) \cos(i \omega_j) \\  -\sin(\delta \omega_j) \sin(i \omega_j) + \cos(\delta \omega_j) \cos(i \omega_j) \\ \end{bmatrix}\\
=&\begin{bmatrix} \sin\left((i+\delta) \omega_j\right) \\  \cos\left((i+\delta) \omega_j\right) \\ \end{bmatrix}\\
=& 
\begin{bmatrix} p_{i+\delta, 2j} \\  p_{i+\delta, 2j+1} \\ \end{bmatrix},
\end{aligned}$$

$2\times 2$投影矩阵不依赖于任何位置的索引$i$。

### 小结

* 在自注意力中，查询、键和值都来自同一组输入。
* 卷积神经网络和自注意力都拥有并行计算的优势，而且自注意力的最大路径长度最短。但是因为其计算复杂度是关于序列长度的二次方，所以在很长的序列中计算会非常慢。
* 为了使用序列的顺序信息，可以通过在输入表示中添加位置编码，来注入绝对的或相对的位置信息。

### 练习

1. 假设设计一个深度架构，通过堆叠基于位置编码的自注意力层来表示序列。可能会存在什么问题？
1. 请设计一种可学习的位置编码方法。

**〔mxnet〕**
[Discussions](https://discuss.d2l.ai/t/5761)

**〔pytorch〕**
[Discussions](https://discuss.d2l.ai/t/5762)

**〔paddle〕**
[Discussions](https://discuss.d2l.ai/t/11844)

## 推荐学习资源

- [动手学深度学习：自注意力和位置编码（在线版）](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html)
- [RoPE 论文 (arXiv:2104.09864)](https://arxiv.org/abs/2104.09864)
- [ALiBi 论文 (arXiv:2108.12409)](https://arxiv.org/abs/2108.12409)
- [Transformer 原论文 (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762)

## 关联技能点

→ `tf-attention`、`dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
