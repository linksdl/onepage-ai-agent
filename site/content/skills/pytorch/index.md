+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PyTorch"
skill_id = "pytorch"
level = "进阶"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "（复合技能）研究标配训练框架：autograd/数据/精度/显存"
math = false
source = "sources/content/skills/pytorch.md"
+++

# PyTorch

> **等级**：进阶 ｜ **子领域**：工具使用 ｜ **技能 ID**：`pytorch`

## 技能概述

（复合技能）研究标配训练框架：autograd/数据/精度/显存

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | autograd.md | MD |
| AI Basics/动手学深度学习 | autograd_origin.md | MD |
| LLMs/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| AI Basics/动手学强化学习 | Deep-Learning-with-PyTorch.pdf | PDF |
| AutoDrive/01-感知与融合 | 目标检测与PyTorch入门实践课程.pdf | PDF |
| Learning/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| Learning/LLMs | 54-pytorch 分布式计算 坑-bug 梳理篇.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 正如 :numref:`sec_calculus`中所说，求导是几乎所有深度学习优化算法的关键步骤。
- 虽然求导的计算很简单，只需要一些基本的微积分。
- 但对于复杂的模型，手工进行更新是一件很痛苦的事情（而且经常容易出错）。
- 深度学习框架通过自动计算导数，即*自动微分*（automatic differentiation）来加快求导。
- 实际中，根据设计好的模型，系统会构建一个*计算图*（computational graph），
- 来跟踪计算是哪些数据通过哪些操作组合起来产生输出。
- 自动微分使系统能够随后反向传播梯度。
- 这里，*反向传播*（backpropagate）意味着跟踪整个计算图，填充关于每个参数的偏导数。
- 作为一个演示例子，(**假设我们想对函数$y=2\mathbf{x}^{\top}\mathbf{x}$关于列向量$\mathbf{x}$求导**)。
- 首先，我们创建变量`x`并为其分配一个初始值。
- [**在我们计算$y$关于$\mathbf{x}$的梯度之前，需要一个地方来存储梯度。
- 重要的是，我们不会在每次对一个参数求导时都分配新的内存。
- 因为我们经常会成千上万次地更新相同的参数，每次都分配新的内存可能很快就会将内存耗尽。
- 注意，一个标量函数关于向量$\mathbf{x}$的梯度是向量，并且与$\mathbf{x}$具有相同的形状。
- `x`是一个长度为4的向量，计算`x`和`x`的点积，得到了我们赋值给`y`的标量输出。
- 接下来，[**通过调用反向传播函数来自动计算`y`关于`x`每个分量的梯度**]，并打印这些梯度。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Deep-Learning-with-PyTorch.pdf`（sha `923eba59ed66`）· 第5页

iv  CONTENTS
4The mechanics of learning 67
4.1 Learning is parameter estimation 70
4.2 PyTorch’s autograd: Backpropagate all things 83
5Using a neural network to fit your data 101
5.1 Artificial neurons 102
5.2 The PyTorch nn module 110
5.3 Subclassing nn.Module 120
 index 127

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

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第7章-序列到序列模型.ipynb`（sha `2d2b173534d5`）· 第7章-序列到序列模型

```python
"""
代码修改自GitHub项目pytorch/tutorials
（Copyright (c) 2023, PyTorch, BSD-3-Clause License（见附录））
"""
SOS_token = 0
EOS_token = 1

class Lang:
    def __init__(self, name):
        self.name = name
        self.word2index = {}
        self.word2count = {}
        self.index2word = {0: "<sos>", 1: "<eos>"}
        self.n_words = 2  # Count SOS and EOS

    def addSentence(self, sentence):
        for word in sentence.split(' '):
            self.addWord(word)

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

    def sent2ids(self, sent):
        return [self.word2index[word] for word in sent.split(' ')]

    def ids2sent(self, ids):
        return ' '.join([self.index2word[idx] for idx in ids])

import unicodedata
import string
import re
import random

# 文件使用unicode编码，我们将unicode转为ASCII，转为小写，并修改标点
def unicodeToAscii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
    )

def normalizeString(s):
    s = unicodeToAscii(s.lower().strip())
    # 在标点前插入空格
    s = re.sub(r"([,.!?])", r" \1", s)
    return s.strip()
```

### 来源：`PhyAI-shenlan/38-人形机器人系统：理论与实践第五期/第2章 基于强化学习的人形机器人行走控制/18. 实践：训练 G1 人形机器人行走控制强化学习模型 (1).pdf`（sha `1dc7997e5fe5`）· 第3页

bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
安装完成后，初始化Conda：
代码块
~/miniconda3/bin/conda init --all
source ~/.bashrc
1.2创建新环境
使⽤以下命令创建虚拟环境：
代码块
conda create -n unitree-rl python=3.8
1.3激活虚拟环境
代码块
conda activate unitree-rl
2安装依赖
2.1安装PyTorch
PyTorch是⼀个神经⽹络计算框架，⽤于模型训练和推理。使⽤以下命令安装：
代码块
conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-
cuda=12.1 -c pytorch -c nvidia
2.2安装IsaacGym
IsaacGym是Nvidia提供的刚体仿真和训练框架。
2.2.1下载
3
4
1
2
1
1
1

