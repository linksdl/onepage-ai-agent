+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Attention"
skill_id = "tf-attention"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "注意力公式推导、多头注意力、变体（MQA/GQA/FlashAttention/MLA、稀疏 NSA/DSA、混合线性注意力）"
math = false
source = "sources/content/skills/tf-attention.md"
+++

# Attention

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`tf-attention`

## 技能概述

注意力公式推导、多头注意力、变体（MQA/GQA/FlashAttention/MLA、稀疏 NSA/DSA、混合线性注意力）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/LLMs-Interview | 10-FlashAttention Fast and Memory-Efficient Exact Attention with IO-Awareness.pdf | PDF |
| LLMs/LLMs | 10-Fast and Memory-Efficient Exact Attention.pdf | PDF |
| LLMs/LLMs | 04-Attention Is All You Need.pdf | PDF |
| AI Basics/动手学强化学习 | 深度强化学习中稀疏奖励问题研究综述_杨惟轶.caj | CAJ |
| AI Basics/动手学深度学习 | transformer.md | MD |
| AI Basics/动手学深度学习 | index_origin.md | MD |
| AutoDrive/08-3D场景重建 | 3_3 稀疏视角渲染-PixelSplat.pdf | PDF |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 2D图像分割.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Tri Dao†, Daniel Y.
- Right: Speedup over the PyTorch implementation of attention on GPT-2.
- FlashAttention does not read and write the large 𝑁×𝑁 attention matrix to HBM, resulting in an 7.
- Our main goal is to avoid reading and writing the attention matrix to and from HBM.
- We open-source FlashAttention to make it easier to build on this primitive.
- FlashAttention trains Transformer models faster in wall-clock time.
- We also describe the standard implementation of attention.
- We focus here on GPUs.
- Performance on other hardware accelerators are similar [46, 48].
- The GPU memory hierarchy (Fig.
- Thus exploiting fast SRAM becomes more important.
- Each kernel loads inputs from HBM to registers and SRAM, computes, then writes outputs to HBM.
- Performance characteristics.
- Examples include most other operations: elementwise (e.
- Compilers can automatically fuse many elementwise operations [53, 65, 75].
- Standard attention implementations materialize the matrices S and P to HBM, which takes 𝑂(𝑁 2) memory.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter2/第二章 Transformer架构.md`（sha `cca5dbbae859`）· 2.2.6 Decoder

类似的，我们也可以先搭建 Decoder Layer，再将 N 个 Decoder Layer 组装为 Decoder。但是和 Encoder 不同的是，Decoder 由两个注意力层和一个前馈神经网络组成。第一个注意力层是一个掩码自注意力层，即使用 Mask 的注意力计算，保证每一个 token 只能使用该 token 之前的注意力分数；第二个注意力层是一个多头注意力层，该层将使用第一个注意力层的输出作为 query，使用 Encoder 的输出作为 key 和 value，来计算注意力分数。最后，再经过前馈神经网络：

```python
class DecoderLayer(nn.Module):
  '''解码层'''
    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有三个 LayerNorm，分别在 Mask Attention 之前、Self Attention 之前和 MLP 之前
        self.attention_norm_1 = LayerNorm(args.n_embd)
        # Decoder 的第一个部分是 Mask Attention，传入 is_causal=True
        self.mask_attention = MultiHeadAttention(args, is_causal=True)
        self.attention_norm_2 = LayerNorm(args.n_embd)
        # Decoder 的第二个部分是 类似于 Encoder 的 Attention，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.ffn_norm = LayerNorm(args.n_embd)
        # 第三个部分是 MLP
        self.feed_forward = MLP(args.dim, args.dim, args.dropout)

    def forward(self, x, enc_out):
        # Layer Norm
        norm_x = self.attention_norm_1(x)
        # 掩码自注意力
        x = x + self.mask_attention.forward(norm_x, norm_x, norm_x)
        # 多头注意力
        norm_x = self.attention_norm_2(x)
        h = x + self.attention.forward(norm_x, enc_out, enc_out)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out
```

然后同样的，我们搭建一个 Decoder 块：

```python
class Decoder(nn.Module):
    '''解码器'''
    def __init__(self, args):
        super(De

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter5/第五章 动手搭建大模型.md`（sha `bf72347f83ce`）· 5.1.5 LLaMA2 Decoder Layer

到这里，我们已经实现了`LLaMA2`模型的`Attention`模块和`MLP`模块，接下来我们就可以构建`LLaMA2`的`Decoder Layer`了。

```python
class DecoderLayer(nn.Module):
    def __init__(self, layer_id: int, args: ModelConfig):
        super().__init__()
        # 定义多头注意力的头数
        self.n_heads = args.n_heads
        # 定义输入维度
        self.dim = args.dim
        # 定义每个头的维度，等于输入维度除以头数
        self.head_dim = args.dim // args.n_heads
        # 定义LLaMA2Attention对象，用于进行多头注意力计算
        self.attention = Attention(args)
        # 定义LLaMAMLP对象，用于进行前馈神经网络计算
        self.feed_forward = MLP(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            multiple_of=args.multiple_of,
            dropout=args.dropout,
        )
        # 定义层的ID
        self.layer_id = layer_id
        # 定义注意力计算的归一化层
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        # 定义前馈神经网络计算的归一化层
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, freqs_cos, freqs_sin):
        # 前向传播函数
        # 首先，输入x经过注意力归一化层，然后进行注意力计算，结果与输入x相加得到h
        # 然后，h经过前馈神经网络归一化层，然后进行前馈神经网络计算，结果与h相加得到输出
        h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out
```

`DecoderLayer`就是把我们上面完成的`Attention`模块和`MLP`模块组合在一起，实现了一个完整的`Transformer`模块。

同样大家可以使用下面的代码来对`DecoderLayer`模块进行测试，可以看到代码最终输出的形状为`torch.Size([1, 50, 768])`，与我们输入的形状一致，说明模块的实现是正确的。

```python
# 创建LLaMADecoderLayer实例
decoderlayer = DecoderLayer(0, 

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Imitation Learning/One-shot imitation learning.pdf`（sha `2096fc214d67`）· 第17页

Module 2 Context Network
Input: Demonstration embedding hin 2R ˜T ⇥B⇥D , current state s 2R3B+2
Hyperparameters: D = 64,tlstm =4,H =2
Output: Context embedding 2R2+6H
// Split the current state into block state 2RB⇥3 and robot state broadcasted to all blocks 2RB⇥2
block state, robot state  SplitSingle(s)
// Initialize LSTM output 2RB⇥D and state (including hidden and cell state) 2RB⇥2D
output, state  InitLSTMState(size=B, hidden dim=D)
for t =1to tlstm do
// Temporal attention: every block attend to the same time step
x  output
if t > 1 then
x  ReLU(x)
end if
// Computing query for attention over demonstration 2RB⇥D
q  Dense(x, output dim=D)
// Compute result from attention 2RH⇥B⇥D
temp  SoftAttention(query=q, context=h in, memory=h in, num heads=H)
// Reorganize result into shape B ⇥(HD)
temp  Reshape(Transpose(temp, (1, 0, 2)), (B, H*D))
// Spatial attention: each block attend to a different block separately
x  output
if t > 1 then
x  ReLU(x)
end if
x  Concat({x, temp}, axis=-1)
// Computing context for attention over current state 2RB⇥D
ctx  Dense(x, output dim=D)
// Computing query for attention over current state 2RB⇥D
q  Dense(x, output dim=D)
// Computing memory for attention over current state 2RB⇥(HD+3)
mem  Concat({block state, temp}, axis=-1)
// Compute result from attention 2RB⇥H⇥(HD+3)
spatial  SoftAttention(query=q, context=ctx, memory=mem, num heads=H)
// Reorganize result into shape B ⇥H(HD + 3)
spatial  Reshape(spatial, (B, H*(H*D+3)))
// Form input to the LS

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第6章-语言模型.ipynb`（sha `b95796cddf7b`）· 第6章-语言模型

```python
"""
部分代码参考了GitHub项目d2l-ai/d2l-zh的思路
（Copyright (c) 2022 Aston Zhang, Zachary C. Lipton,
Mu Li, and Alexander J. Smola, Apache-2.0 License（见附录））
"""
class AttentionRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(AttentionRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        # 循环神经网络参数
        self.W_xh = nn.Parameter(normal((input_size, hidden_size)))
        self.W_hh = nn.Parameter(normal((hidden_size, hidden_size)))
        self.b_h = nn.Parameter(torch.zeros(hidden_size))

    def init_rnn_state(self, batch_size, hidden_size):
        return (torch.zeros((batch_size, hidden_size),\
            dtype=torch.float),)

    # 缩放点乘注意力
    def attention(self, query, keys, values):
        """
        query: batch_size * hidden_size
        keys/values: batch_size * prev_len * hidden_size
        """
        # batch_size * 1 * hidden_size
        query = torch.unsqueeze(query, 1)
        # batch_size * hidden_size * prev_len
        keys = torch.permute(keys, (0, 2, 1))
        # batch_size * 1 * prev_len
        attention_scores = torch.bmm(query, keys) / np.sqrt(\
            self.hidden_size)
        # batch_size * 1 * prev_len
        attention_weights = F.softmax(attention_scores, dim=1)
        # batch_size * hidden_size
        attention_state = torch.squeeze(torch.bmm(attention_weights,\
            values))
        return attention_state

    def forward(self, inputs, states):
   

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第7章-序列到序列模型.ipynb`（sha `2d2b173534d5`）· 第7章-序列到序列模型

```python
"""
代码修改自GitHub项目pytorch/tutorials
（Copyright (c) 2023, PyTorch, BSD-3-Clause License（见附录））
"""
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super(BahdanauAttention, self).__init__()
        self.Wa = nn.Linear(hidden_size, hidden_size)
        self.Ua = nn.Linear(hidden_size, hidden_size)
        self.Va = nn.Linear(hidden_size, 1)

    def forward(self, query, keys):
        # query: batch * 1 * hidden_size
        # keys: batch * seq_length * hidden_size
        # 这一步用到了广播（broadcast）机制
        scores = self.Va(torch.tanh(self.Wa(query) + self.Ua(keys)))
        scores = scores.squeeze(2).unsqueeze(1)

        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)
        return context, weights

class AttnRNNDecoder(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super(AttnRNNDecoder, self).__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)
        self.attention = BahdanauAttention(hidden_size)
        # 输入来自解码器输入和上下文向量，因此输入大小为2 * hidden_size
        self.gru = nn.GRU(2 * self.hidden_size, self.hidden_size,\
            batch_first=True)
        # 用于将注意力的结果映射为词表上的分布
        self.out = nn.Linear(self.hidden_size, self.vocab_size)

    # 解码整个序列
    def forward(self, encoder_outputs, encoder_hidden, target_tensor=None):
        batch_size = encod

