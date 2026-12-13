+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RAG"
skill_id = "rag"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
updated_at = "2026-12-13 13:42"
version = 2
description = "检索增强生成：让大模型在回答前先从外部知识库检索证据，用证据约束生成，缓解幻觉、时效与私域数据问题。含完整链路、分块/检索/重排优化与评测。"
math = true
+++

# RAG 检索增强生成

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`rag`

## 技能概述

检索增强生成（Retrieval-Augmented Generation，RAG）在模型生成回答之前，先从外部知识库中检索与问题相关的证据，再把证据拼进上下文交给大模型生成。它把「知识」从模型参数里解耦出来，放进可随时更新的外部索引，因此能以低成本解决三类顽疾：**幻觉**（生成无依据的内容）、**时效性**（训练数据有截止日期）、**私域数据**（企业内部文档无法进入通用模型）。

一句话记住 RAG：**先查资料，再写答案**——像开卷考试，而不是闭卷背诵。

## 什么时候用 RAG，什么时候用微调

这是最常被问到的取舍。两者并非对立，解决的是不同问题：

| 维度 | RAG | 监督微调 SFT |
| --- | --- | --- |
| 解决什么 | 缺**知识**：事实、时效、私域文档 | 缺**行为**：风格、格式、固定任务范式 |
| 知识更新 | 改索引即可，秒级生效 | 需重新训练，周期长 |
| 可溯源 | 能给出引用来源，可核验 | 知识固化在参数里，难追溯 |
| 成本 | 索引 + 检索，相对低 | 标注 + 训练算力，相对高 |
| 典型场景 | 企业文档问答、客服知识库 | 固定输出格式、领域语气迁移 |

经验法则：**先试 RAG，除非要改变模型的"说话方式"才上微调**；实践中常两者结合——用微调对齐行为，用 RAG 注入知识。

## 完整工作流程

RAG 分为**索引（离线）**和**查询（在线）**两条链路。理解这两条链是掌握一切优化策略的基础。

```mermaid
flowchart TB
  subgraph 离线索引["① 离线索引链路"]
    A[原始文档<br/>PDF/Word/网页] --> B[文档解析<br/>版面/表格/图片]
    B --> C[分块 Chunking<br/>按语义/固定长度切分]
    C --> D[嵌入 Embedding<br/>文本 → 向量]
    D --> E[(向量数据库<br/>Milvus/FAISS/Chroma)]
  end

  subgraph 在线查询["② 在线查询链路"]
    Q[用户问题] --> R[查询改写/重写<br/>HyDE/多查询]
    R --> S[嵌入为向量]
    S --> T[相似度检索 Top-K]
    T --> U[重排 Rerank<br/>Cross-Encoder]
    U --> V[上下文组装<br/>压缩+去冗余]
    E -.检索.-> T
    V --> G[大模型生成<br/>带引用回答]
  end
```

**离线链路**把文档变成可检索的向量；**在线链路**把问题也变成向量，找出最相似的若干块，重排筛选后拼进提示词，让模型基于证据作答。任何一环掉链子，最终效果都会打折——这也是"RAG 优化"要分模块进行的原因。

## 核心数学：相似度检索

检索的本质是在向量空间里找与查询最相近的文档块。最常用的是**余弦相似度**：

$$
\mathrm{sim}(q, d) = \cos(\theta) = \frac{q \cdot d}{\|q\|\,\|d\|} = \frac{\sum_{i=1}^{n} q_i d_i}{\sqrt{\sum_{i=1}^{n} q_i^2}\,\sqrt{\sum_{i=1}^{n} d_i^2}}
$$

其中 $q$ 是查询向量、$d$ 是文档块向量。值越接近 1 表示越相似。工程上大规模检索常用**内积**（向量归一化后与余弦等价）以加速，在近似最近邻（ANN）索引（如 HNSW）中完成。

检索目标是返回 Top-K 个最相关的块：

$$
D^{*} = \underset{d \in \mathcal{D}}{\operatorname{arg\,top\text{-}K}}\ \mathrm{sim}(q, d)
$$

## 检索器（R）的三层优化

高质量检索要回答三个关键问题，对应三类优化：

### 1. 如何获得准确的语义表示

- **分块策略**：没有万能的最佳块大小，只有最适合的策略。要综合考虑文档特点、嵌入模型的最佳输入长度、查询的预期长度与复杂度。常见做法有固定长度切分、按语义/段落切分、句子滑窗、自动合并检索（Auto-merging）。
- **嵌入模型**：选在大规模语料上预训练过的模型，中文场景常用 BGE、M3E 等，英文常用 OpenAI text-embedding、Voyage 等。

### 2. 如何协调查询与文档的语义空间

用户原始查询往往表达不清或缺少关键信息，需要"对齐"：

- **查询重写**：用大模型把原始问题改写成更清晰的检索式。
- **HyDE（Hypothetical Document Embedding）**：让模型先生成一个"假想答案文档"，再把这个假想文档嵌入去检索——因为"答案与答案"比"问题与答案"在语义空间里更接近。
- **多查询检索（Multi-Query）**：让模型从多个角度生成若干个子查询，并行检索后合并结果，特别适合需要多个小问题共同解决的复杂问题。
- **嵌入变换**：在查询编码器后加一个可微调的适配器，让查询向量更贴合特定任务（如 LlamaIndex、SANTA 的做法）。

### 3. 如何对齐检索结果与大模型偏好

检索命中率高，不代表模型用得好——检索到的文档可能并不是模型需要的。解决思路：

- **监督训练**：如 REPLUG 用检索模型与大模型计算检索文档的概率分布，通过 KL 散度监督检索器，把大模型当作监督信号。
- **外部适配器**：当嵌入模型走 API、算力不足时，在检索模型外部挂一个轻量适配器实现对齐。
- **知识注入**：如 PKG 通过指令微调把知识直接注入白盒模型，甚至替换检索模块。

## 生成器（G）与后检索处理

检索到候选块后，不要直接一股脑塞给模型，先做**后检索处理**：

- **重排（Rerank）**：用 Cross-Encoder 对「查询-文档」对精排，取 Top-N。相比向量检索的"双塔"粗排，Cross-Encoder 交互更充分、精度更高，是性价比极高的提升手段。
- **信息压缩**：去掉冗余、抽取关键句，避免长上下文稀释注意力、推高成本。
- **上下文组装**：按相关度排序、加入来源编号，方便模型输出可核验的引用。

生成器负责把检索信息转化为流畅文本，关键是**忠于证据**：答案中的事实应能回溯到检索块，避免"检索对了但生成时自由发挥"。

## 从零搭一个最小 RAG（代码示例）

下面用 LlamaIndex 展示最小可用链路：加载文档 → 建索引 → 查询。这段代码对应上面流程图的骨架：

```python
from llama_index.core import (
    SimpleDirectoryReader, VectorStoreIndex, ServiceContext
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1) 加载文档：从目录读入 PDF/Word/Markdown
documents = SimpleDirectoryReader("./data").load_data()

# 2) 配置模型：LLM 用 GPT，嵌入用本地 BGE（中文友好）
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
service_context = ServiceContext.from_defaults(
    llm=llm, embed_model=embed_model, chunk_size=512
)

# 3) 建索引：切块 → 嵌入 → 存入向量库（默认内存 FAISS）
index = VectorStoreIndex.from_documents(
    documents, service_context=service_context
)

# 4) 查询：内部完成 嵌入→检索→组装→生成
query_engine = index.as_query_engine(similarity_top_k=5)
response = query_engine.query("如何开始一个人工智能个人项目？")
print(response)
```

把 `as_query_engine` 换成带 `Reranker` 的检索器，或在 `ServiceContext` 里挂载 `SentenceWindowNodeParser`，就能升级成"高级 RAG 管道"——底层原理与上面一致。

## 如何评测 RAG

RAG 评测要分开看**检索**和**生成**两段，否则出了问题无法定位：

- **检索质量**：召回率（Recall@K）、MRR、NDCG——衡量"该找的块找没找到"。
- **生成质量**：忠实度（Faithfulness，答案是否忠于证据）、答案相关性（Answer Relevancy）——衡量"用证据用得好不好"。
- **框架**：RAGAS、TruLens 提供上述指标的开箱即用实现；RAG 三元组（上下文相关性、忠实度、答案相关性）是常用的评测起点。

务必先测检索再测生成：如果 Recall 本身就低，优化提示词是徒劳的，应该回头改分块或检索策略。

## 常见陷阱

- **块太大或太小**：太大引入噪声并撑爆上下文，太小丢失上下文语义——用评测集校准，而非拍脑袋。
- **中文标点未归一化**：中英文标点混用会导致句子切分错误，进而让滑窗长度失控、超出模型上限。
- **只调生成不调检索**：生成提示词再花哨，也救不回没检索到正确证据的结果。
- **忽略重排**：双塔粗排的精度天花板明显，加一层 Cross-Encoder 重排往往是最划算的优化。

## 推荐学习资源

- [RAG 原论文 (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)
- [LlamaIndex 官方文档](https://docs.llamaindex.ai/)
- [LangChain 官方文档](https://python.langchain.com/)

## 关联技能点

→ `embedding`、`vecdb`、`rerank`、`llm-system`、`llm-eval`、`prompt-eng`
