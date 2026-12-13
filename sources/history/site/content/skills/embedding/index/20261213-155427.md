+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Embedding"
skill_id = "embedding"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 15:47"
version = 2
description = "Embedding 嵌入：把文本/图像等转成语义向量，使语义相近者在向量空间里距离更近。含句向量训练与对比学习、余弦相似度、指令化 embedding、向量库与近似最近邻检索、RAG 中的检索链路、常见失败模式（重复块/检索错答案）与选型评测。"
math = true
+++

# Embedding 嵌入

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`embedding`

## 技能概述

Embedding（嵌入）是把单词、句子乃至整篇文档等离散数据**映射成实数向量**的技术。它的核心主张只有一句：**语义相近的对象，在嵌入空间里的向量距离应该很近**。于是"king" 与 "queen" 靠近、"apple" 与 "orange" 靠近，而 "king" 与 "apple" 相距较远。

有了这种语义向量，就能做语义检索：把查询和文档都编码成向量，在向量库里找出与查询向量最接近的文档。这正是 RAG（检索增强生成）的关键一环——**Embedding 决定了"能不能找对资料"，是 RAG 效果的上限之一**。

一句话记住 Embedding：**把语义压缩成向量，用距离度量语义相似度**。

## 从文本到向量：相似度怎么算

把一段文本编码成向量后，通常用**余弦相似度**衡量两段文本的语义接近程度：

$$
\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}
$$

点积越大、余弦越接近 1，说明两段文本语义越相似。一个直观例子：对"我喜欢狗""我喜欢犬科动物""外面天气很糟糕"三句话做嵌入后比较，前两句的相似度会明显高于它们与第三句的相似度——模型确实捕捉到了"狗 ≈ 犬科动物"的语义。

```python
from langchain.embeddings import OpenAIEmbeddings
import numpy as np

embedding = OpenAIEmbeddings()
v1 = embedding.embed_query("我喜欢狗")
v2 = embedding.embed_query("我喜欢犬科动物")
v3 = embedding.embed_query("外面的天气很糟糕")

# 语义相近的前两句，点积相似度明显更高
print(np.dot(v1, v2))   # ≈ 0.94
print(np.dot(v1, v3))   # ≈ 0.79
```

实际使用中若向量已归一化为单位长度，余弦相似度可直接用点积计算，这也是向量库常用的加速方式。

## 经典词向量：word2vec 与 GloVe

早期的词向量是**静态**的——每个词一个固定向量，一词一义。两条主线：

- **word2vec**：用浅层网络预测上下文来学词向量。两种架构——**CBOW** 用上下文词预测中心词，**SkipGram** 用中心词预测上下文词；训练时用**负采样（negative sampling）**把"预测某个词"变成二分类对比问题，大幅降低计算量。直观效果：语义相近的词向量靠近，还能支持类比（`king - man + woman ≈ queen`）。
- **GloVe**：基于全局词共现矩阵做矩阵分解，融合全局统计与局部上下文；预训练向量可直接加载（如 `gensim` 的 `most_similar` 查近义词、做类比）。

局限：静态向量无法处理一词多义（"bank" 在"银行"和"河岸"里是同一个向量），也无法给出句子/文档的整体表示。TF-IDF 则是更早的非神经表示法——用词频 $\mathrm{tf}=\log(\mathrm{count}+1)$ 乘逆文档频率 $\mathrm{idf}=\log\frac{N}{\mathrm{df}}$ 给每个词加权，得到稀疏的文档向量，常再做 L2 归一化便于比较（详见 `nlp-cls`/`ml-cluster` 的文本Pipeline）。

## 句向量是怎么训出来的

早期词向量（Word2Vec、GloVe）是静态的——一个词只有一个向量，无法处理一词多义。现代句向量模型走的是**预训练语言模型 + 对比学习**路线：

- **对比学习目标**：把语义相近的文本对（正样本）在向量空间里拉近，把不相关的文本对（负样本）推远，常用 InfoNCE 这类对比损失。
- **训练数据来源**：释义句对、问答对、"同一段文本的不同截断"等作为正样本；batch 内其他样本作为负样本（in-batch negatives）。
- **表征方式**：取 `[CLS]` 向量或对 token 表示做池化（mean pooling 常用），再归一化得到句向量。

$$
\mathcal{L}_{\text{InfoNCE}} = -\log\frac{\exp(\mathbf{q}\cdot\mathbf{k}^+/\tau)}{\sum_{i}\exp(\mathbf{q}\cdot\mathbf{k}_i/\tau)}
$$

其中 $\tau$ 是温度系数，控制分布的锐度。**指令化 embedding**（instruct embedding）是近年的重要实践：在编码时为查询和文档分别加上任务指令前缀（如"为检索表示以下句子："），让同一模型适配检索、聚类、分类等不同场景，显著提升特定任务的检索质量。

## 向量库与检索链路

Embedding 向量存进**向量数据库**（Chroma、FAISS、Milvus 等），检索时把查询编码成向量，做相似度搜索（similarity search）取 top-k：

```mermaid
flowchart LR
  A[文档] --> B[切分 Chunk]
  B --> C[Embedding 编码]
  C --> D[(向量库)]
  E[用户查询] --> F[Embedding 编码]
  F --> G[相似度检索 top-k]
  D --> G
  G --> H[相关文档块]
  H --> I[拼进 Prompt → LLM]
```

规模大时精确搜索太慢，需要用**近似最近邻**（ANN）算法加速，如 HNSW（分层可导航小世界图）、IVF（倒排索引）、PQ（乘积量化）。它们在"检索速度"与"召回精度"之间权衡，是向量库的核心技术。

切分（Chunking）策略同样关键：`chunk_size` 与 `chunk_overlap` 的设置直接影响检索质量——块太大引入噪声、太小丢失上下文，通常设一定重叠避免语义被切断。

## RAG 中的常见失败模式

基础的相似性检索很容易搞定 80% 的场景，但有几个典型边缘情况需要警惕：

- **重复块**：如果索引里混入了重复文档，语义搜索会返回多个完全相同的块——它只按相似度排序，**不保证结果多样性**。需要去重或做 MMR（最大边际相关性）重排。
- **检索到错误答案**：查询问的是"第二讲里对 Figure 说了什么"，但 top-k 里混进大量第一讲的内容。这说明单靠向量相似度不够，需要结合元数据过滤、重排序（rerank）等手段。
- **语义相近但事实不相关**：向量相似度高不代表能回答该问题，这正是需要 cross-encoder 重排序器精排的原因。

这些失败模式是"向量检索 → RAG 精排"演进的直接动机，也串起了 Embedding 与 Rerank 两个技能点。

## 选型与评测

选 Embedding 模型时关注几个维度：

| 维度 | 说明 |
| --- | --- |
| 语义表达力 | 在领域数据上的召回质量，可用 MTEB 等基准参考 |
| 维度 | 越高表达力越强，但存储与检索成本上升 |
| 语言支持 | 中文场景需用中文或 multilingual 模型 |
| 推理成本 | 编码速度与调用费用，影响大规模索引构建 |
| 指令支持 | 是否支持任务指令前缀，适配多场景 |

评测不能只看公开榜单，更要在自己的真实查询-文档对上测**召回率@k**，因为通用语义相似度与你的业务语义未必一致。

## 常见陷阱与面试追问链

- **核心区别**：词向量静态、一词一义（word2vec/GloVe）；句向量由 LM 编码、上下文相关；指令化 embedding 用任务前缀适配多场景。
- **Q：CBOW 和 SkipGram 区别？为什么用负采样？** → CBOW 由上下文预测中心词、SkipGram 反之；负采样把词预测转成对比式二分类，避免对全词表做 softmax，训练大幅加速。
- **追问链**：Embedding 做什么（语义→向量）→ 相似度怎么算（余弦/点积）→ 句向量怎么训（对比学习 + 正负数对）→ 向量库怎么检索（ANN：HNSW/IVF）→ RAG 里为什么会失败（重复块/检索错）→ 怎么修（去重 + rerank）。
- **概念辨析**：向量相似 ≠ 能回答问题；ANN 是"近似"，牺牲少量召回换速度；chunk 大小直接影响检索质量。
- **工程判断**：中文场景别用纯英文模型；领域数据上要自测召回率，别迷信榜单。

## 推荐学习资源

- [Sentence-BERT 论文](https://arxiv.org/abs/1908.10084)
- [MTEB 嵌入模型评测基准](https://github.com/embeddings-benchmark/mteb)
- [Hugging Face Embedding 模型文档](https://huggingface.co/docs/transformers/model_doc/sentence_bert)
- [RAG 权威综述](https://arxiv.org/abs/2312.10997)

## 关联技能点

→ `vecdb`、`rerank`、`llm-system`、`llm-eval`、`tokenization`、`transformer`
