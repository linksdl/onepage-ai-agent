+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "重排序"
skill_id = "rerank"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "cross-encoder 重排、混合检索融合、RRF 分数归一与 Top-K 质量问题定位。"
math = true
+++

# 重排序

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`rerank`

## 技能概述

重排序是检索系统的第二阶段：召回阶段用向量或关键词快速取回候选，重排阶段用更强的交叉编码模型对 query-document 对逐条打分，再把最相关的少量文档送进大模型。它解决的是"召回够全但前几名不准"的问题，是 RAG 和搜索问答里性价比最高的组件之一。

主线：**多路召回 → 候选合并 → cross-encoder 精排 → 去冗余 → Top-N 上下文**。

```mermaid
flowchart TD
    A[用户查询 q] --> B[向量召回 Top-K]
    A --> C[关键词召回 Top-K]
    B --> D[候选去重与合并]
    C --> D
    D --> E[Cross-Encoder 逐对打分]
    E --> F[按分数重排]
    F --> G[MMR/多样性过滤]
    G --> H[送入 LLM 生成]
```

## 核心机制

### 1. Bi-Encoder 与 Cross-Encoder

- **Bi-Encoder**：query 和 document 分别编码为向量，用内积/余弦相似度检索。可预计算文档向量，速度快。
- **Cross-Encoder**：把 $[q;d]$ 拼接后一起送入 Transformer，注意力能直接建模词项交互，相关性更准，但无法离线缓存全部组合。

打分形式：
$$
s(q,d)=\sigma\big(f_\theta([\\mathrm{CLS}]\,q\,[\\mathrm{SEP}]\,d)\big)
$$

其中 $f_\theta$ 输出相关性 logit。训练数据通常来自点击日志、人工标注或大模型标注的 query-document 对。

### 2. 混合检索融合

向量召回擅长语义近似，BM25 擅长精确术语、编号、人名。常用融合方式：
- 加权分数融合：先对两路分数归一化，再线性加权。
- RRF（Reciprocal Rank Fusion）：只依赖排名，跨系统更稳：
$$
\\mathrm{RRF}(d)=\sum_{r\in R}\frac{1}{k+\mathrm{rank}_r(d)}
$$
- 规则优先：对精确匹配、时间范围、权限过滤做硬约束。

### 3. 重排后的上下文构造

重排不是单纯取前 $N$ 条：
- 去掉高度重复段落，避免上下文被同一文档占满。
- 控制 token 预算，优先保留支持答案的片段。
- 保留来源元信息，便于后续引用与校验。
- 对长文档先切片再重排，避免整篇文档稀释相关段落。

## 代码骨架

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def hybrid_retrieve(query, vector_index, bm25_index, topk=50):
    vec_hits = vector_index.search(query, topk=topk)
    kw_hits = bm25_index.search(query, topk=topk)
    return reciprocal_rank_fusion([vec_hits, kw_hits], k=60)

def rerank(query, candidates, topn=8):
    pairs = [(query, c.text) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return deduplicate([c for c, _ in ranked[:topn]])
```

工程注意点：
- cross-encoder 延迟随候选数线性增长，召回 Top-K 需要压到合理范围。
- 领域差异大时要微调重排模型，通用模型会误判内部术语。
- 用 NDCG@10、MRR、答案命中率评估，而不是只看离线 AUC。

## 对比表

| 方案 | 速度 | 相关性 | 是否可缓存文档向量 | 典型用途 |
|---|---:|---:|---:|---|
| BM25 | 快 | 中 | 是 | 关键词精确匹配 |
| Bi-Encoder | 快 | 中高 | 是 | 大规模召回 |
| Cross-Encoder | 慢 | 高 | 否 | Top-50 精排 |
| LLM Reranker | 慢且贵 | 高 | 否 | 复杂判断、解释性排序 |
| ColBERT / 晚交互 | 中 | 高 | 部分可缓存 | 细粒度匹配 |

## 面试追问链

- **Q：为什么召回后还要重排？** → 召回追求高召回率，使用可预计算的双塔向量；重排追求前几名精度，用交叉注意力看 query-document 交互。
- **Q：cross-encoder 为什么不能替代向量检索？** → 它需要对每个候选对单独前向，无法在海量语料中低延迟检索。
- **Q：RRF 为什么适合混合检索？** → 它只用排名，不依赖不同检索器的分数尺度，工程上更稳健。
- **Q：如何选择重排候选数？** → 用端到端指标做消融：候选越多召回上限越高，但延迟与误排风险也上升。
- **Q：重排后送入 LLM 还要注意什么？** → 去重复、控预算、保留来源、按证据强度排序，避免长文档淹没关键片段。
- **Q：怎么评估 RAG 里的重排效果？** → 分层看召回命中率、NDCG、上下文忠实度和最终答案正确率，不能只看相似度指标。

## 推荐学习资源

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)
- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction (arXiv:2004.12832)](https://arxiv.org/abs/2004.12832)
- [Sentence Transformers Cross-Encoder 文档](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- [LlamaIndex 官方文档](https://docs.llamaindex.ai/)

## 关联技能点

→ `embedding`、`algo-search`、`llm-system`、`deep-research`、`data-pipeline`、`llm-eval`

