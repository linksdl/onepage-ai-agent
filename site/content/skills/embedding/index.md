+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Embedding"
skill_id = "embedding"
level = "进阶"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "句向量训练、对比目标、指令化 embedding"
math = false
source = "sources/content/skills/embedding.md"
+++

# Embedding

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`embedding`

## 技能概述

句向量训练、对比目标、指令化 embedding

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| LLMs/llm-cookbook | 3.嵌入 Embeddings.ipynb | IPYNB |
| AI Basics/动手学深度学习 | word-embedding-dataset.md | MD |
| AI Basics/动手学深度学习 | subword-embedding_origin.md | MD |
| Learning/LLMs | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| Learning/LLMs | 3.嵌入 Embeddings.ipynb | IPYNB |
| Learning/LLMs-Interview | 02-Tokenizer与Embedding.pdf | PDF |
| Learning/LLMs-Interview | 02-Tokenizer与Embedding.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 让我们一起回顾一下检索增强生成（RAG）的整体工作流程：
- 4 检索增强生成整体流程 </div>
- 前两节课我们讨论了 `Document Loading`（文档加载）和 `Splitting`（分割）。
- 下面我们将使用前两节课的知识对文档进行加载分割。
- html ，可在该网站上下载对应的教程。
- 注意，本章节需要安装第三方库`pypdf`、`chromadb`
- PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.
- 在文档加载后，我们可以使用`RecursiveCharacterTextSplitter`(递归字符文本拆分器)来创建块。
- chunk_size = 1500, # 每个文本块的大小。
- 这意味着每次切分文本时，会尽量使每个块包含 1500 个字符。
- chunk_overlap = 150 # 每个文本块之间的重叠部分。
- 在机器学习和自然语言处理（NLP）中，`Embeddings`（嵌入）是一种将类别数据，如单词、句子或者整个文档，转化为实数向量的技术。
- 这些实数向量可以被计算机更好地理解和处理。
- 嵌入背后的主要想法是，相似或相关的对象在嵌入空间中的距离应该很近。
- 举个例子，我们可以使用词嵌入（word embeddings）来表示文本数据。
- 在词嵌入中，每个单词被转换为一个向量，这个向量捕获了这个单词的语义信息。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第3章-文本表示.ipynb`（sha `9277917aa7f1`）· 第3章-文本表示

```python
# 需要提前安装PyTorch
import torch
from torch import nn
import torch.nn.functional as F

# 实现skipgram算法，使用对比学习计算损失
class SkipGramNCE(nn.Module):
    def __init__(self, vocab_size, embed_size, distribution,\
                 neg_samples=20):
        super(SkipGramNCE, self).__init__()
        print(f'vocab_size = {vocab_size}, embed_size = {embed_size}, '+\
              f'neg_samples = {neg_samples}')
        self.input_embeddings = nn.Embedding(vocab_size, embed_size)
        self.output_embeddings = nn.Embedding(vocab_size, embed_size)
        distribution = np.power(distribution, 0.75)
        distribution /= distribution.sum()
        self.distribution = torch.tensor(distribution)
        self.neg_samples = neg_samples

    def forward(self, input_ids, labels):
        i_embed = self.input_embeddings(input_ids)
        o_embed = self.output_embeddings(labels)
        batch_size = i_embed.size(0)
        n_words = torch.multinomial(self.distribution, batch_size * \
            self.neg_samples, replacement=True).view(batch_size, -1)
        n_embed = self.output_embeddings(n_words)
        pos_term = F.logsigmoid(torch.sum(i_embed * o_embed, dim=1))
        # 负采样，用于对比学习
        neg_term = F.logsigmoid(- torch.bmm(n_embed, \
            i_embed.unsqueeze(2)).squeeze())
        neg_term = torch.sum(neg_term, dim=1)
        loss = - torch.mean(pos_term + neg_term)
        return loss
```

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第6章-语言模型.ipynb`（sha `b95796cddf7b`）· 第6章-语言模型

```python
"""
部分代码参考了GitHub项目d2l-ai/d2l-zh的思路
（Copyright (c) 2022 Aston Zhang, Zachary C. Lipton,
Mu Li, and Alexander J. Smola, Apache-2.0 License（见附录））
"""
import torch
from torch import nn
import torch.nn.functional as F

# 定义一个正态分布的函数用于初始化参数
def normal(shape):
    return torch.randn(size=shape) * 0.01

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        # 将输入与隐状态分别经过线性变化后相加
        self.W_xh = nn.Parameter(normal((input_size, hidden_size)))
        self.W_hh = nn.Parameter(normal((hidden_size, hidden_size)))
        self.b_h = nn.Parameter(torch.zeros(hidden_size))

    def init_rnn_state(self, batch_size, hidden_size):
        return (torch.zeros((batch_size, hidden_size), dtype=torch.float),)

    def forward(self, inputs, states):
        seq_len, batch_size, _ = inputs.shape
        hidden_state, = states
        hiddens = []
        for step in range(seq_len):
            # 输入hidden_state与inputs经过线性变换后相加，
            # 输出的hidden_state也是下一时刻输入的hidden_state
            xh = torch.mm(inputs[step], self.W_xh)
            hh = torch.mm(hidden_state, self.W_hh)
            hidden_state = xh + hh + self.b_h
            hidden_state = torch.tanh(hidden_state)
            hiddens.append(hidden_state)
        # 返回所有时刻的hidden_state: seq_len * batch_size * hidden_size
        # 以及最后时刻的hidden_state（可能用于后续输入）:
        # batch_size * hidden_size

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第7章-序列到序列模型.ipynb`（sha `2d2b173534d5`）· 第7章-序列到序列模型

```python
"""
代码修改自GitHub项目pytorch/tutorials
（Copyright (c) 2023, PyTorch, BSD-3-Clause License（见附录））
"""
import torch
import torch.nn as nn

class RNNEncoder(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super(RNNEncoder, self).__init__()
        # 隐层大小
        self.hidden_size = hidden_size
        # 词表大小
        self.vocab_size = vocab_size
        # 词嵌入层
        self.embedding = nn.Embedding(self.vocab_size,\
            self.hidden_size)
        self.gru = nn.GRU(self.hidden_size, self.hidden_size,\
            batch_first=True)

    def forward(self, inputs):
        # inputs: batch * seq_len
        # 注意门控循环单元使用batch_first=True，因此输入需要至少batch为1
        features = self.embedding(inputs)
        output, hidden = self.gru(features)
        return output, hidden
```

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第7章-序列到序列模型.ipynb`（sha `2d2b173534d5`）· 第7章-序列到序列模型

```python
class RNNDecoder(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super(RNNDecoder, self).__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        # 序列到序列任务并不限制编码器和解码器输入同一种语言，
        # 因此解码器也需要定义一个嵌入层
        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)
        self.gru = nn.GRU(self.hidden_size, self.hidden_size,\
            batch_first=True)
        # 用于将输出的隐状态映射为词表上的分布
        self.out = nn.Linear(self.hidden_size, self.vocab_size)

    # 解码整个序列
    def forward(self, encoder_outputs, encoder_hidden, target_tensor=None):
        batch_size = encoder_outputs.size(0)
        # 从<sos>开始解码
        decoder_input = torch.empty(batch_size, 1,\
            dtype=torch.long).fill_(SOS_token)
        decoder_hidden = encoder_hidden
        decoder_outputs = []

        # 如果目标序列确定，最大解码步数确定；
        # 如果目标序列不确定，解码到最大长度
        if target_tensor is not None:
            seq_length = target_tensor.size(1)
        else:
            seq_length = MAX_LENGTH

        # 进行seq_length次解码
        for i in range(seq_length):
            # 每次输入一个词和一个隐状态
            decoder_output, decoder_hidden = self.forward_step(\
                decoder_input, decoder_hidden)
            decoder_outputs.append(decoder_output)

            if target_tensor is not None:
                # teacher forcing: 使用真实目标序列作为下一步的输入
                decoder_input = target_tensor[:, i].unsqueeze(1)
            else:
                # 从当前步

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

