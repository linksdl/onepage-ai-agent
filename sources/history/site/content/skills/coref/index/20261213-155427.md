+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "篇章与语义分析"
skill_id = "coref"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 15:50"
version = 2
description = "篇章与语义分析：共指消解（提及检测/提及聚类、双仿射打分、e2e 模型）、WordNet 词义资源（同义词集/上位下位词/词义相似度），含打分公式、代码骨架与面试追问链。以动手学自然语言处理篇章/语义分析章节为主体。"
math = true
+++

# 篇章与语义分析

> **等级**：高阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`coref`

## 技能概述

篇章分析研究**句子之间/跨句**的语言现象，核心任务是**共指消解（Coreference Resolution）**：找出文本里指向同一现实实体的不同提及（mention），如"小明……他……这位工程师"都指同一个人，把它们聚成一簇。语义分析则在**词义层面**给出资源与方法，经典代表是 WordNet。两者都是让 NLP 从"词/句"走向"篇章理解"的关键。

```mermaid
flowchart TD
    A[篇章文本] --> B[提及检测<br/>找出候选 span]
    B --> C[提及表示<br/>首子词/span 编码]
    C --> D[双仿射打分<br/>两提及是否共指]
    D --> E[下三角约束<br/>只看当前提及之前]
    E --> F[聚类/解码<br/>合并共指簇]
    G[WordNet 词义资源] --> H[同义词集/上下位/相似度]
```

## 共指消解：提及聚类

**任务拆解**：
1. **提及检测**：枚举/预测文本中可能指代实体的跨度（span），如名词短语、代词；
2. **提及表示**：用 span 的编码作特征——中文里常用该提及**第一个子词（第一个字）**的 BERT 表示，也可用 span 起止位置的表示拼接；
3. **共指打分**：判断两个提及是否指向同一实体；
4. **聚类解码**：把共指的提及合并成簇。

**双仿射打分**：对提及 $i$（当前）和 $j$（候选先行词）的表示 $x_i,x_j$，用双仿射函数算共指分数 $s(i,j)=x_i^\top \mathbf U x_j+\dots$。因为只关注**当前提及之前的词**是否与它共指，把分数矩阵做成**下三角**、上三角置为负无穷（$-\infty$，softmax 后权重为 0）——这既符合语言习惯（先行词一般在前），也避免未来信息泄漏。

**训练损失**：只对非 `[NA]`（空提及）的真实提及计算，把金标先行词的负对数似然作为 loss，让模型给正确先行词更高分。推理时按得分把提及逐步并入已有簇或新建簇。

与 `ner` 的区别：NER 给每个词打实体类型标签，共指消解把**跨句的不同提及**链接到同一实体；两者常串联使用（先找实体，再消解指代）。

## WordNet：词义资源

WordNet 是英语的词汇语义数据库，把词按**同义词集（synset）**组织——一个 synset 代表一个概念（如 `cat.n.01` = "cat 作为名词的第一个义项"）。核心关系：

- **上位词（hypernym）/ 下位词（hyponym）**：`cat` 的上位词是 `feline`，下位词是 `tiger`/`lion`——构成一棵概念树；
- **多义性**：同一个词形对应多个 synset（cat.n.01/cat.n.02…），体现一词多义；
- **词义相似度**：基于两 synset 在上位词树中的路径距离（路径越短越相似）计算，如 `boy.n.01` 与 `girl.n.01` 的相似度高于与 `cat.n.01`。

通过 NLTK 的 WordNet 接口可查某词的义项、定义、词目、上下位词与相似度。局限：资源是人工构建的，覆盖有限、更新慢、对中文支持弱——现代方法多用上下文 embedding（见 `embedding`）学词义。

## 代码骨架

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.corpus import wordnet as wn

# WordNet：查义项、上下位词、词义相似度
syn = wn.synset('cat.n.01')
print(syn.definition(), syn.hypernyms(), syn.hyponyms())
print(wn.synset('boy.n.01').path_similarity(wn.synset('girl.n.01')))

# 共指：双仿射打分 + 下三角掩码
def coref_scores(word_features):
    # word_features: [L, d]，每个提及取首子词表示
    scores = biaffine(word_features, word_features)   # [L, L]
    L = scores.size(0)
    mask = torch.tril(torch.ones(L, L, dtype=torch.bool))  # 只看之前的提及
    scores = scores.masked_fill(~mask, float('-inf'))
    return scores
```

## 面试追问链

- **Q：共指消解做什么？和 NER 区别？** → 把指向同一实体的不同提及（含代词）聚成簇；NER 是给词打类型标签，共指是跨提及的实体同一性判断。
- **Q：为什么共指打分要下三角掩码？** → 只让当前提及与它之前的候选先行词比较，既符合"先行词在前"的语言习惯，也避免未来信息泄漏。
- **Q：提及怎么表示？** → 取 span 首子词（中文首字）的 BERT 表示，或 span 起止位置表示拼接；再过双仿射打分。
- **Q：WordNet 怎么算词义相似度？** → 基于同义词集在上位词树里的路径距离，路径越短越相似；也可结合信息内容。
- **Q：WordNet 的局限？** → 人工构建、覆盖有限、更新慢、中文弱；现代多用上下文 embedding 学动态词义。

## 推荐学习资源

- [动手学自然语言处理（Hands-on NLP）](https://hnlp.boyuai.com/)
- [WordNet 官方站点](https://wordnet.princeton.edu/)
- [End-to-end Neural Coreference Resolution (Lee et al., 2017)](https://aclanthology.org/D17-1283/)
- [SpanBERT (Joshi et al., 2020)](https://aclanthology.org/2020.tacl-1.18/)

## 关联技能点

→ `syn-parse`、`ner`、`embedding`、`transformer`、`tf-attention`
