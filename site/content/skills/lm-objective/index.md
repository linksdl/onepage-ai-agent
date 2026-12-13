+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "语言模型训练目标"
skill_id = "lm-objective"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "语言模型预训练目标：自回归 CLM（GPT）、掩蔽 MLM（BERT）与 NSP、编码器-解码器目标，并延伸到 FIM 填充、MTP 多 token 预测（DeepSeek-V3）与 Scaling Law。以动手学深度学习 word2vec/BERT 预训练章节为主体，含公式、图与面试追问链。"
math = true
+++

# 语言模型训练目标

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`lm-objective`

## 技能概述

预训练语言模型的核心创新之一，是设计了**自监督**训练目标——无需人工标注，直接从文本本身构造监督信号。不同架构对应不同目标：**因果语言模型（CLM）**用前文预测下一个词（GPT），**掩蔽语言模型（MLM）**挖空让模型填（BERT），编码器-解码器用"破坏-重建"。理解训练目标，就理解了不同模型的能力边界。动手学深度学习的 word2vec（自监督的雏形）与 BERT（MLM/NSP）章节是绝佳起点。

```mermaid
flowchart TD
    A[自监督预训练目标] --> B[CLM 因果语言模型<br/>P x_t | x_1..x_{t-1}<br/>GPT/Llama]
    A --> C[MLM 掩蔽语言模型<br/>遮住token预测<br/>BERT]
    A --> D[Seq2Seq 目标<br/>破坏输入→重建<br/>T5/BART]
    B --> E[FIM 中间填充<br/>前缀+后缀→中间]
    B --> F[MTP 多token预测<br/>一次预测多个未来token]
    C --> G[NSP 下一句预测]
    A --> H[Scaling Law<br/>损失随数据/参数幂律下降]
```

## 自监督的起点：word2vec

word2vec 用局部上下文做自监督：Skip-Gram 用中心词预测上下文词，CBOW 用上下文预测中心词。它证明了"**从文本自身构造任务**"能学到有意义的词表示。GloVe 进一步融入全局共现统计；fastText/BPE 用子词解决未登录词。这些都是"预测 token"思想的早期形态（详见 `embedding` 的词向量基础）。

## CLM：因果语言模型（自回归）

GPT 系的目标是按顺序预测下一个 token，最大化：

$$P(\mathbf{x})=\prod_{t=1}^{T}P(x_t\mid x_1,\dots,x_{t-1})$$

训练损失是负对数似然（交叉熵）：$\mathcal{L}=-\sum_t\log P_\theta(x_t\mid x_{<t})$。用**因果掩码**保证位置 $t$ 只能看到 $t$ 及之前（不能偷看未来）。CLM 天然适合生成任务，是当今主流大模型（GPT/Llama/Qwen）的目标。

## MLM：掩蔽语言模型

BERT 的目标：随机把输入中约 15% 的 token 替换为 `[MASK]`（或小概率替换成别的词/保持原词），让模型双向地预测被遮住的原词。因为每个位置能看到左右两侧上下文，BERT 学到**双向**表示，理解任务（分类、抽取、问答）特别强，但不适合直接生成。

**NSP（下一句预测）**：BERT 原论文的辅助目标，给两个句子判断是否句子 A 后面接句子 B，建模句间关系（后续 RoBERTa 证明它作用有限，被移除）。

## 编码器-解码器目标

T5/BART 用"破坏输入 → 重建"：把原文做遮蔽/删除/重排等扰动，让编码器读损坏文本、解码器重建原文。兼顾理解与生成，适合翻译、摘要等序列到序列任务。

## 现代扩展（延伸）

- **FIM（Fill-In-the-Middle）**：训练时把部分序列挪到末尾，让模型学会"给定前缀和后缀，填充中间"，使代码补全等中间填充任务变强。
- **MTP（Multi-Token Prediction）**：DeepSeek-V3 等让模型一次预测多个未来 token（加多个预测头），提升训练效率与推理能力。
- **Scaling Law**：模型损失随参数量 $N$、数据量 $D$、算力 $C$ 呈幂律下降——"更大模型 + 更多数据 + 更算力"是可预期的性能提升路径，指导大模型资源规划。

## 代码

```python
import torch, torch.nn.functional as F

# CLM：因果语言建模损失（shift 对齐）
def clm_loss(logits, tokens):
    # logits: [B,T,V], tokens: [B,T]
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                           tokens[:, 1:].reshape(-1))

# MLM：只在 mask 位置算损失
def mlm_loss(logits, tokens, mask):
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           tokens.reshape(-1), reduction='none')
    return (loss * mask.reshape(-1)).sum() / mask.sum()
```

## 面试追问链

- **Q：CLM 和 MLM 区别？** → CLM 单向自回归预测下一个词（生成强，GPT）；MLM 双向预测挖空词（理解强，BERT）。
- **Q：为什么 BERT 双向、GPT 单向？** → BERT 用 MLM 无生成需求可看全文；GPT 生成时必须因果、不能看未来。
- **Q：自监督是什么意思？** → 从数据本身构造监督信号（如预测被遮的词），无需人工标注。
- **Q：word2vec 和 BERT 的表示有何不同？** → word2vec 静态（一个词一个向量）、上下文无关；BERT 动态、同一词在不同上下文表示不同。
- **Q：FIM 解决什么？** → 传统 CLM 只会往后生成，FIM 让模型能填中间（代码补全场景）。
- **Q：MTP 的好处？** → 一次预测多 token，提高训练信号密度与推理效率。
- **Q：Scaling Law 说什么？** → 损失随模型/数据/算力幂律下降，可据此预测大规模训练收益。

## 推荐学习资源

- [动手学深度学习：BERT 预训练（在线版）](https://zh.d2l.ai/chapter_natural-language-processing-pretraining/bert-pretraining.html)
- [BERT 论文 (arXiv:1810.04805)](https://arxiv.org/abs/1810.04805)
- [GPT-2 / Language Models are Unsupervised Multitask Learners](https://www.cs.ubc.ca/~amuham01/LING530/papers/radford2018improving.pdf)
- [DeepSeek-V3 技术报告 (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437)

## 关联技能点

→ `embedding`
