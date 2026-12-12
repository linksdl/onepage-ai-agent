+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "长上下文"
skill_id = "long-ctx"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "RoPE 外推变体（NTK/YaRN/PI/基频缩放）、Ring Attention、LongLoRA、上下文压缩"
math = false
source = "sources/content/skills/long-ctx.md"
+++

# 长上下文

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`long-ctx`

## 技能概述

RoPE 外推变体（NTK/YaRN/PI/基频缩放）、Ring Attention、LongLoRA、StreamingLLM/Infini-Attention 记忆压缩、上下文压缩

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | attention-scoring-functions_origin.md | MD |
| AI Basics/动手学深度学习 | attention-scoring-functions.md | MD |
| PnC_Codes/PythonRobotics-master | k_means_object_clustering_main.rst | RST |
| LLMs/llm-cookbook | 5. 推断 Inferring.md | MD |
| LLMs/llm-cookbook | 6. 问答 Question Answering.md | MD |
| LLMs/LLMs | 【Air Street Capital】2023年AI现状报告.pdf | PDF |
| LLMs/LLMs | 10-Fast and Memory-Efficient Exact Attention.pdf | PDF |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- In the following implementation of the scaled dot product attention, we use dropout for model regularization.
- When they are the same, the scaled dot-product attention scoring function is more computationally efficient.
- Modify keys in the toy example and visualize attention weights.
- Do additive attention and scaled dot-product attention still output the same attention weights?
- Using matrix multiplications only, can you design a new scoring function for queries and keys with different vector lengths?
- When queries and keys have the same vector length, is vector summation a better design than dot product for the scoring function?
- :numref:`sec_nadaraya-watson`使用了高斯核来对查询和键之间的关系建模。
- 高斯核指数部分可以视为*注意力评分函数*（attention scoring function），
- 简称*评分函数*（scoring function），
- 然后把这个函数的输出结果输入到softmax函数中进行运算。
- 通过上述步骤，将得到与键对应的值的概率分布（即注意力权重）。
- 最后，注意力汇聚的输出就是基于这些注意力权重的值的加权和。
- :numref:`fig_qkv`中的注意力机制框架。
- 如何将注意力汇聚的输出计算成为值的加权和，
- [计算注意力汇聚的输出为值的加权和](.
- 注意力汇聚函数$f$就被表示成值的加权和：

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/Project1-摘要生成Part1.pdf`（sha `c86b009511d6`）· 第5页

GQA现在基本是大模型的标配，原始的 MHA(Multi-Head Attention)，QKV 三部分有
相同数量的头，且一一对应。每次做 Attention，head1 的 QKV 就做好自己运算就可
以，输出时各个头加起来就行。而 MQA(Multi-query Attention) 则是，让 Q 仍然保
持原来的头数，但 KV只有一个，相当于所有的 Q 头共享一组 K 和 V 头，所以叫做
Multi-Query 了。虽然MQA一般能提高 30%-40% 的计算性能，但是性能精度会有所
降低。而GQA 通过分组一定头数共享一组KV，从而达到性能和计算中的一个trade-
off，这样既不像MQA一样降低很多精度，也可以相比于NHA提高速度。针对小模型，
由于embedding参数量较大，qwen系列使用了tie embedding的方法让输入和输出层
共享参数，增加非embedding参数的占比。Tie Embedding技术提出可以将输入和输
出的嵌入层参数绑定，即让模型在处理输入词和输出词时使用相同的向量表示。 比如在
词嵌入模型（如Word2Vec或GloVe）中，每个词被映射到固定维度的向量空间上。但
是tie embedding 通过共享输入和输出层参数，可以使得相似语义的词拥有同样的词向
量表示。比如说tie_embedding('large') = tie_embedding('big)。
除了上述两个亮点之外Qwen系列还用了采用了多种先进技术以提升模型性能和效率：
双块注意力（Dual Chunk Attention, DCA） ：DCA双块注意力是一种改进的注
意力机制。DCA 技术将长序列分割成可管理的块，从而有效捕捉块内和跨块的相
对位置信息，提升长上下文处理能力。DCA双块注意力机制是一种无需额外训练即
可扩展大型语言模型（LLMs）上下文窗口的新框架, 其避免了线性缩放位置索引或
增加RoPE的基频。相反，它选择重用预训练模型中的原始位置索引及其嵌入，但
重新设计了相对位置矩阵的构建，以尽可能准确地反映两个标记之间的相对位置。
DCA通过将长文本分割成多个较小的“块”（chunks），然后在这些块内和块之
间应用注意力机制，有效地处理长文本。DCA的核心思想包括：
1. 内块注意力，将长文本分割成若干个小块，每个小块包含一部分文本。
2. 间块注意力，用于处理不同块之间的标记 ，对每个小块单独应用注意力机
制，减少了计算量。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/Project1-摘要生成Part1.pdf`（sha `c86b009511d6`）· 第7页

1. 注意力权重重新缩放 ：通过调整注意力权重，YARN使得模型在处理长序列时
能够保持稳定的性能。
2. 长上下文支持 ：YARN机制使得模型能够有效处理超过训练时上下文长度的序
列，这对于需要处理长文本的应用场景尤为重要。
SwiGLU 激活函数 ：使用 SwiGLU 作为激活函数，以提高模型的非线性表达能
力。SwiGLU 是2019年提出的新的激活函数，它结合了 SWISH 和 GLU 两种者的
特点。SwiGLU 主要是为了提升Transformer 中的 FFN(feed-forward network)
层的实现,其公式如:
RMSNorm 和预归一化 ：使用 RMSNorm 和预归一化技术以增强训练稳定性。
为了提高训练的稳定性，对每个transformer层的输入进行归一化，而不是输出进
行归一化。同时，使用 RMS Norm (Root Mean Square layer normalization) ，
与layernorm RMS Norm的主要区别在于去掉了减去均值的部分，RMS Norm 的
作者认为这种模式在简化了Layer Norm 的计算，可以在减少约 7%∼64% 的计算
时间, 其公式如下:
同GPT一样，Qwen系列也属于因果语言模型 (causal Language Models)，也被称为自
回归语言模型 (autoregressive language models) 或仅解码器语言模型 (decoder-
only language models) ，是一种机器学习模型，旨在根据序列中的前导 token 预测下
一个 token 。换句话说，它使用之前生成的 token 作为上下文，一次生成一个 token
的文本。”因果”方面指的是模型在预测下一个 token 时只考虑过去的上下文（即已生
成的 token ），而不考虑任何未来的 token 。Qwen系列 有关于Qwen2-1.5b模型的结
构如下：
Ps: 除了GPT 这种自回归的模型 同时还包括序列到序列模型(encoder-decoder model)
以及 仅解码语言模型(encoder-only model)。
SwiGLU(x, W , V , b, c, β) = Swish  xW + b ⊗β ( ) (xV + c)
 =aˉ i  g  , whereRMS(a) =RMS(a) a

