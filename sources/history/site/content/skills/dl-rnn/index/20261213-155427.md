+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "循环神经网络"
skill_id = "dl-rnn"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 15:48"
version = 2
description = "循环神经网络：序列建模与隐状态、RNN cell 公式、BPTT 与梯度消失/爆炸、LSTM 三门与记忆元、GRU 重置/更新门、双向与深层 RNN、困惑度。以动手学深度学习循环网络章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 循环神经网络（RNN）

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-rnn`

## 技能概述

循环神经网络（RNN）为**序列数据**设计：它引入"隐状态"保存历史信息，让模型输出依赖此前见过的所有输入——这与 CNN/MLP 假设样本相互独立截然不同。但朴素 RNN 的长程依赖被梯度消失摧毁，LSTM/GRU 用门控机制解决了这一问题。动手学深度学习从隐状态讲到困惑度，再到 LSTM/GRU/seq2seq。

```mermaid
flowchart TD
    A[输入序列 x1..xT] --> B[RNN 单元<br/>h_t = f Wxh·x_t + Whh·h_{t-1}]
    B --> C[隐状态 h_t<br/>携带历史]
    C -->|下一步| B
    C --> D[输出 o_t]
    B --> E{长序列?}
    E -->|梯度消失| F[LSTM<br/>三门+记忆元 c_t]
    E -->|梯度消失| G[GRU<br/>重置门+更新门]
    F --> H[双向/深层RNN]
    G --> H
    H --> I[seq2seq 编码器-解码器]
```

## 隐状态与 RNN 公式

普通 MLP 对输入 $x_t$ 的输出只依赖当前输入。RNN 增加一个**隐状态** $\mathbf{h}_t$，它是"对迄今为止所见序列的摘要"：

$$\mathbf{h}_t=\phi(\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{W}_{xh}\mathbf{x}_t+\mathbf{b}_h),\qquad \mathbf{o}_t=\mathbf{W}_{ho}\mathbf{h}_t+\mathbf{b}_o$$

**权重共享**是 RNN 的核心：$\mathbf{W}_{hh},\mathbf{W}_{xh}$ 在所有时间步复用，使参数量与序列长度无关，并能泛化到不同长度的序列。隐状态递归地把历史压缩进固定大小的向量。

**语言模型**用 RNN 预测下一个 token：给定 $x_t$ 预测 $x_{t+1}$，用交叉熵损失。衡量语言模型好坏用**困惑度（perplexity）** $=e^{\text{交叉熵}}$，越低越好——直觉上是"预测下一个词时的平均分支数"。

## BPTT 与梯度消失

RNN 用**随时间反向传播（BPTT）**训练：把网络沿时间展开成一个深网络，从损失反向穿过各时间步。隐状态对过去输入的依赖是反复乘 $\mathbf{W}_{hh}$：

$$\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_1}\approx\prod_{t=2}^{T}\mathbf{W}_{hh}\,\mathrm{diag}(\phi')$$

这个连乘若谱半径 $<1$ 就指数衰减（**梯度消失**），$>1$ 就爆炸。所以朴素 RNN 记不住长距离依赖。**截断 BPTT**（只反传固定步数）是工程折中，控制计算与范围；训练 RNN 通常用**梯度裁剪**防爆炸——先算梯度全局范数 $\|g\|$，若超过阈值 $\theta$ 就把梯度按 $\theta/\|g\|$ 等比缩放（$g\leftarrow \frac{\theta}{\|g\|}g$），保证参数不会一步跳飞。梯度消失则需要 LSTM/GRU 的结构性改造。

## LSTM：三门 + 记忆元

LSTM（Hochreiter & Schmidhuber）引入独立的**记忆元** $\mathbf{c}_t$ 和三个门：

$$
\begin{aligned}
\mathbf{i}_t&=\sigma(\mathbf{W}_{xi}\mathbf{x}_t+\mathbf{W}_{hi}\mathbf{h}_{t-1}+\mathbf{b}_i) &&\text{输入门}\\
\mathbf{f}_t&=\sigma(\cdots) &&\text{忘记门}\\
\mathbf{o}_t&=\sigma(\cdots) &&\text{输出门}\\
\tilde{\mathbf{c}}_t&=\tanh(\mathbf{W}_{xc}\mathbf{x}_t+\mathbf{W}_{hc}\mathbf{h}_{t-1}+\mathbf{b}_c) &&\text{候选记忆}\\
\mathbf{c}_t&=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t &&\text{记忆更新}\\
\mathbf{h}_t&=\mathbf{o}_t\odot\tanh(\mathbf{c}_t) &&\text{隐状态}
\end{aligned}
$$

关键设计：记忆元用**加法**更新（$\mathbf{f}_t\odot\mathbf{c}_{t-1}+\dots$）而非 RNN 的反复相乘，forget 门接近 1 时可让旧记忆几乎无损穿过——梯度能沿"恒定误差传送带"长距离流动，根治梯度消失。

## GRU：更轻的门控

GRU（Cho et al.）把 LSTM 的三门简化为**重置门** $\mathbf{r}_t$ 和**更新门** $\mathbf{z}_t$，不维护单独的记忆元：

$$\tilde{\mathbf{h}}_t=\tanh(\mathbf{W}_{xh}\mathbf{x}_t+\mathbf{W}_{hh}(\mathbf{r}_t\odot\mathbf{h}_{t-1})+\mathbf{b}),\qquad \mathbf{h}_t=\mathbf{z}_t\odot\mathbf{h}_{t-1}+(1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$$

更新门控制"保留多少旧状态 vs 用新状态替换"，重置门控制"计算候选时忽略多少过去"。GRU 参数更少、训练更快，效果常与 LSTM 相当。

## 双向 / 深层 / seq2seq

- **双向 RNN**：正向和反向各跑一条 RNN，隐状态拼接，让每个位置同时看到过去和未来（适合非因果任务，如词性标注）。
- **深层 RNN**：堆叠多层，底层学低级特征、高层学抽象，能力更强但更难训。
- **编码器-解码器（seq2seq）**：编码器把输入序列压成**上下文向量** $c$（常用最后一步隐状态），解码器以 $\langle$sos$\rangle$ 为首个输入、以 $c$ 为初始隐状态，逐步生成输出序列——机器翻译、摘要的经典框架。训练时用 **teacher forcing**（每步喂真实目标词而非上一步预测），稳定但存在"暴露偏差"（推理时看不到真实前文）；推理时用贪心搜索或束搜索（见 `decode-strategy`）。

**带注意力的 seq2seq**：固定长度的上下文向量记不住长句。Bahdanau 注意力让解码器每一步都**重新从编码器所有时刻的隐状态里按相关性加权取信息**——用对齐模型（一个前馈网络，带非线性）算解码器隐状态与编码器各步隐状态的分数，softmax 成权重，加权得到该步上下文向量。相比点积注意力，Bahdanau 借助非线性对齐模型；它是把注意力引入 NMT 的开创工作（详见 `tf-attention`）。

## 代码

```python
import torch, torch.nn as nn

lstm = nn.LSTM(input_size=100, hidden_size=128, num_layers=2, batch_first=True)
x = torch.randn(32, 20, 100)            # batch, seq_len, input
out, (h_n, c_n) = lstm(x)               # out: (32,20,128)

gru = nn.GRU(100, 128, batch_first=True)
birnn = nn.GRU(100, 128, bidirectional=True, batch_first=True)
```

## 面试追问链

- **Q：RNN 为什么能处理变长序列？** → 权重跨时间共享，同一套参数作用任意长度。
- **Q：RNN 为什么记不住长距离依赖？** → BPTT 中隐状态反复乘 $\mathbf{W}_{hh}$，连乘导致梯度消失/爆炸。
- **Q：LSTM 怎么解决？** → 记忆元 $c_t$ 的加法更新（forget gate 控制保留），梯度可沿"恒定误差传送带"长距离流动。
- **Q：LSTM 三个门？** → 输入门（写入多少新信息）、忘记门（保留多少旧记忆）、输出门（暴露多少记忆到隐状态）。
- **Q：GRU 和 LSTM 区别？** → GRU 两门（重置/更新）、无独立记忆元，参数更少、训练更快，效果常相当。
- **Q：困惑度是什么？** → $e^{\text{交叉熵}}$，语言模型"预测下一个词时的有效分支数"，越低越好。
- **Q：双向 RNN 能用在哪、不能用在哪？** → 可用于编码（看全文），不能用于语言模型/自回归生成（预测第 t 词时不能看到右侧未来），且变长序列双向 padding 更难对齐。
- **Q：梯度裁剪怎么做、防什么？** → 算梯度全局范数，超阈值就按 θ/‖g‖ 等比缩放，防梯度爆炸导致参数一步跳飞。
- **Q：seq2seq 的 teacher forcing 与暴露偏差？** → 训练喂真实目标词更稳定，但推理时无真实前文，分布不一致即暴露偏差；可用 scheduled sampling 缓解。
- **Q：注意力为什么能改善 seq2seq？** → 固定上下文向量有长句瓶颈；Bahdanau 注意力让解码每步从编码器全部隐状态动态加权取信息，用非线性对齐模型打分。

## 推荐学习资源

- [动手学深度学习：循环神经网络章节（在线版）](https://zh.d2l.ai/chapter_recurrent-neural-networks/)
- [《Deep Learning》第10章 序列建模](https://www.deeplearningbook.org/contents/rnn.html)
- [LSTM 论文 (arXiv:1303.4503)](https://arxiv.org/abs/1303.4503)
- [GRU 论文 (arXiv:1409.1259)](https://arxiv.org/abs/1409.1259)

## 关联技能点

→ `dl-cnn`、`transformer`、`pt-autograd`、`norm`
