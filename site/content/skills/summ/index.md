+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "文本摘要"
skill_id = "summ"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "文本摘要：抽取式与生成式方法、Seq2Seq/Transformer 与大模型摘要、长文档处理（分层/检索）、评估指标 ROUGE，含对比表与面试追问链。"
math = false
+++

# 文本摘要

> **等级**：进阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`summ`

## 技能概述

文本摘要把长文本压缩成简短要点，分两大范式：**抽取式**（从原文挑句子，忠实但生硬）与**生成式**（重新组织语言，流畅但可能失真）。现代方法用 Transformer/大模型做生成式摘要，长文档靠分层或检索+RAG 处理。核心挑战：忠实度（不胡编）、信息覆盖、长度控制。

主线：**抽取式 vs 生成式 → 模型方法 → 长文档处理 → 评估 → 大模型摘要**。

```mermaid
flowchart TD
    A[长文档] --> B{摘要范式}
    B --> C[抽取式<br/>TextRank/BertSum<br/>挑原句]
    B --> D[生成式<br/>Seq2Seq/Transformer<br/>重述]
    D --> E[大模型摘要<br/>GPT/LLM 直接生成]
    A --> F[长文档处理]
    F --> F1[分层摘要<br/>分段摘要再汇总]
    F --> F2[检索式<br/>RAG 选关键段落]
    C & D & E --> G[摘要]
    G --> H[评估<br/>ROUGE/忠实度]
```

## 抽取式 vs 生成式

- **抽取式**：给每个句子打分（TextRank 图排序、BERT 句向量分类，见 `embedding`/`tf-attention`），选 top-k 句。优点：句子来自原文、忠实、可控；缺点：连贯性差、不能概括/改写；
- **生成式**：encoder-decoder（Pointer-Generator、BERT2BERT）或大模型自回归生成新文本。优点：流畅、能抽象概括；缺点：可能幻觉（编造原文没有的内容）、训练数据需求大。

| 范式 | 方法 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 抽取式 | TextRank/BertSum | 忠实、简单 | 生硬、不能改写 |
| 生成式 | PointerNet/Transformer | 流畅、抽象 | 幻觉、需数据 |
| 大模型 | LLM 直接摘要 | 免训练、质量高 | 成本、长度限制 |

## 模型方法

**Pointer-Generator Network**：Seq2Seq + copy 机制——既能生成新词，也能从原文拷贝词（解决 OOV 与事实忠实），加 coverage 机制防止重复。

**Transformer 摘要**：BART/T5 这类 encoder-decoder 预训练模型在摘要数据（CNN/DailyMail、XSum）上微调，效果强。大模型（GPT/LLaMA）用指令"总结以下文字"零样本/少样本就能摘要，且质量高。

## 长文档处理

大模型有上下文长度限制，长文档摘要用：
- **分层（hierarchical）**：先分段各自摘要，再把段摘要汇总成总摘要；
- **检索式（RAG）**：先检索与主题相关段落，只把关键部分喂给模型（见 `rag`）；
- **滑动窗口 / 压缩**：分块处理 + 迭代压缩。

关键是信息不丢失、保持全局一致性。

## 评估

**ROUGE**（Recall-Oriented Gist Evaluation）：ROUGE-1/2（uni/bi-gram 重叠）、ROUGE-L（最长公共子序列），衡量与参考摘要的词 overlap。**不足**：只测表面重叠、不测语义与忠实度。补充：**BERTScore**（语义相似）、**事实一致性/忠实度**（摘要内容能否被原文支持，用 NLI 或 LLM 判断）、人工评估。大模型摘要常用 LLM-as-judge 评估忠实度与覆盖。

## 代码：抽取式 TextRank / 大模型摘要

```python
# 抽取式：简单句频打分（TextRank 思路简化）
import numpy as np
def extractive_summary(text, topk=3):
    sents = [s.strip() for s in text.split("。") if s.strip()]
    words = [set(s) for s in sents]
    score = np.zeros(len(sents))
    for i in range(len(sents)):
        for j in range(len(sents)):
            if i != j:
                score[i] += len(words[i] & words[j]) / (len(words[j]) + 1e-8)
    idx = np.argsort(-score)[:topk]
    return "。".join(sents[i] for i in sorted(idx))

# 生成式（大模型）：把长文分段摘要再汇总
# summary = llm.invoke(f"请用3句话总结：{text[:4000]}")
```

## 面试追问链

- **Q：抽取式和生成式摘要区别？** → 抽取式挑原句、忠实但生硬；生成式重述、流畅但可能幻觉。
- **Q：Pointer-Generator 解决什么问题？** → copy 机制允许从原文拷贝词，缓解 OOV 与事实失真；coverage 防重复。
- **Q：ROUGE 的局限？** → 只测 n-gram 表面重叠，不反映语义、连贯与事实正确性，需补 BERTScore/忠实度。
- **Q：长文档怎么摘要？** → 分层（分段摘要再汇总）或检索式（RAG 选关键段落）。
- **Q：什么是摘要幻觉？** → 生成原文不存在的内容；用 copy 机制、事实一致性约束、RAG 缓解。
- **Q：BART/T5 为什么适合摘要？** → encoder-decoder 预训练、去噪/文本生成目标天然适配摘要任务。
- **Q：大模型做摘要还需要训练吗？** → 零样本/少样本即可、质量高；特定风格/领域可用 SFT 微调（见 `sft`）。
- **Q：怎么评估摘要忠实度？** → NLI 判断摘要是否被原文蕴含，或用 LLM-as-judge 逐条核查。

## 推荐学习资源

- [Pointer-Generator 论文](https://arxiv.org/abs/1704.04368)
- [Hugging Face NLP Course（摘要）](https://huggingface.co/learn/nlp-course/)
- [ROUGE 论文](https://aclanthology.org/W04-1013/)

## 关联技能点

→ `mt`（序列生成）、`tf-attention`（注意力）、`rag`（长文档检索）、`llm-eval`（评估）、`embedding`（句向量）、`ie`（信息抽取）
