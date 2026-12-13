+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机器翻译"
skill_id = "mt"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "机器翻译：NMT 编码器-解码器与注意力、Transformer 翻译模型、多语言翻译与零样本迁移、译后编辑与质量评估（BLEU/COMET），含架构、对比表、代码与面试追问链。"
math = true
+++

# 机器翻译

> **等级**：进阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`mt`

## 技能概述

机器翻译（MT）从统计方法（SMT）演进到神经机器翻译（NMT），再到今天基于大模型的多语言翻译。NMT 用编码器-解码器 + 注意力把源语言句子映射到目标语言，Transformer 成为主流骨架。现代重点转向：多语言单模型、低资源语言的零样本迁移、以及译后编辑（MTPE）与自动质量估计。

```mermaid
flowchart TD
    A[源语言句子] --> B[编码器<br/>Transformer Encoder]
    B --> C[上下文表征]
    C --> D[解码器 + 交叉注意力<br/>自回归生成]
    D --> E[目标语言句子]
    F[多语言并行语料] --> G[单模型多语言翻译]
    G --> H[零样本迁移: 低资源语言]
    E --> I[质量估计 BLEU/COMET]
    I --> J[译后编辑 MTPE]
```

## NMT 核心机制

- **编码器-解码器**：编码器把源句压成表征，解码器自回归生成目标句。
- **注意力机制**：解码每一步动态对齐源句相关位置，解决长句信息瓶颈（详见 `tf-attention`）。
- **Transformer**：自注意力替代 RNN，并行高效，成为 NMT 标准骨架。
- ** Beam Search**：解码时用集束搜索平衡质量与多样性（详见 `decode-strategy`）。

## 质量评估

| 指标 | 原理 | 局限 |
|---|---|---|
| BLEU | n-gram 精确率匹配 | 不捕捉语义、对同义改写不友好 |
| ROUGE | 召回导向 | 多用于摘要 |
| COMET | 神经质量估计，用表示相似度 | 需训练好的评估模型 |
| chrF | 字符级 F-score | 对形态丰富语言友好 |

BLEU 公式核心：$BLEU=BP\cdot\exp\left(\sum_n w_n\log p_n\right)$，其中 $BP$ 是 brevity penalty（短句惩罚）、$p_n$ 是 n-gram 精确率。

## 多语言与译后编辑

- **多语言单模型**：一个模型处理多语言对，共享参数带来迁移；高资源语言能"教会"低资源语言（zero-shot translation）。
- **译后编辑（MTPE）**：机器先译、人工润色，是工业界主流人机协作模式；关键是估计哪些句子需要人工介入（质量估计 + 置信度）。
- **领域适配**：通用模型在垂直领域（法律/医疗）表现下降，需领域语料微调或术语约束。

## 代码：BLEU 计算骨架

```python
from collections import Counter
def ngram_precision(cand, ref, n=4):
    def ngrams(toks, n):
        return Counter(tuple(toks[i:i+n]) for i in range(len(toks)-n+1))
    c, r = ngrams(cand, n), ngrams(ref, n)
    match = sum((c & r).values())
    total = sum(c.values())
    return match / total if total else 0.0

# 工业实践直接用 sacrebleu / evaluate 库
# import evaluate; bleu = evaluate.load('sacrebleu')
```

## 面试追问链

- **Q：NMT 相对 SMT 的优势？** → NMT 端到端训练、用稠密表征与注意力捕捉长距离依赖，翻译流畅度显著优于基于短语的 SMT。
- **Q：注意力在翻译里解决什么问题？** → 让解码器每步聚焦源句相关位置，避免把整句压成单一向量的信息瓶颈。
- **Q：BLEU 的局限？** → 只看 n-gram 表面匹配，无法识别语义正确的同义改写；需要 COMET 等神经指标补充。
- **Q：什么是零样本翻译？** → 多语言单模型从未见过的语言对（如 A→C，但只见过 A→B、B→C）仍能翻译，靠共享表征的迁移。
- **Q：译后编辑为什么重要？** → 机器翻译尚不能保证专业领域100%准确，MTPE 用质量估计决定人工介入程度，是成本与质量的可控折中。

## 推荐学习资源

- [Stanford CS224n：神经机器翻译](https://web.stanford.edu/class/cs224n/)
- [Hugging Face NLP Course：Translation](https://huggingface.co/learn/nlp-course/)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## 关联技能点

→ `tf-attention`（注意力机制）、`transformer`（Transformer 架构）、`decode-strategy`（Beam Search）、`tokenization`（分词与词表）、`summ`（摘要对照）、`metrics`（评估指标）
