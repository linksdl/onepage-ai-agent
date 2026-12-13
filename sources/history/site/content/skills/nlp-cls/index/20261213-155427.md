+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "文本分类"
skill_id = "nlp-cls"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 15:47"
version = 2
description = "文本分类：从词向量+RNN/CNN 到预训练模型（BERT）微调，多标签与层次分类、自然语言推理，以及类别不平衡与长文本处理。以动手学深度学习 BERT 微调/自然语言推理章节为主体，含代码与面试追问链。"
math = false
+++

# 文本分类

> **等级**：基础 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`nlp-cls`

## 技能概述

文本分类把文本归入预定义类别：情感判断、新闻主题、意图识别、自然语言推理（NLI）等都是其变体。动手学深度学习展示了从传统（词向量+RNN/CNN）到现代（**预训练 BERT 微调**）的演进——如今后者是绝对主流：拿预训练模型，加一个分类头，在下游数据上微调即可。

```mermaid
flowchart TD
    A[输入文本] --> B[分词 + 特 tokenizer]
    B --> C[预训练模型<br/>BERT 编码]
    C --> D[CLS 句向量]
    D --> E[分类头 Linear]
    E --> F[类别概率]
    G[单标签分类 softmax] -.-> F
    H[多标签分类 sigmoid] -.-> F
    I[自然语言推理<br/>蕴含/矛盾/中立] -.-> F
    J[微调策略<br/>冻结底层/分层学习率] -.-> C
```

## 从传统到预训练微调

传统流程：分词 → 词嵌入（预训练或随机）→ 编码器（RNN/CNN）→ 池化 → 分类头。现代流程：**预训练 Transformer（BERT 等）→ 取 `[CLS]` 表示 → 分类头 → 端到端微调**。预训练模型已在海量语料上学到通用语言知识，下游只需少量标注就能达到好效果。

### 经典文本分类 Pipeline（深度学习之前）

在 BERT 之前，文本分类靠"人工特征 + 浅层模型"，这套流程至今仍是小数据/可解释场景的基线：

1. **预处理**：大小写/繁简统一 → 去标点（否则 `Hi,` 与 `Hi` 被当成两个词）→ 分词 → 去停用词（`I`/`is`/`的`）→ 建词表（忽略极低频词）→ 词转 ID。
2. **文本表示**：词袋（BoW）或 **TF-IDF** 加权得到文档向量（TF-IDF 优于纯词频，见 `embedding`）。
3. **分类器**：
   - **朴素贝叶斯**：数先验 + 似然得类别概率，用**拉普拉斯平滑**避免零概率，**取对数**防连乘下溢（见 `naive-bayes`）；
   - **逻辑斯谛回归**：TF-IDF 向量过一层线性 + sigmoid/softmax，可看作一层神经网络，用 PyTorch 自动求导训练。

**评估**：类别不平衡时不能只看 accuracy，要看**宏平均（macro-F1）**与**微平均（micro-F1）**——宏平均对各类别一视同仁（平等权重），微平均按样本数加权（等同于整体准确率）；小类重要时用宏平均。

微调实践要点：
- **学习率要小**（如 2e-5 ~ 5e-5），比从头训练小一个量级，避免破坏预训练表示；
- **分层学习率**：底层冻结或用更小 lr，分类头用更大 lr；
- **warmup + 衰减**：训练更稳定；
- 数据少时可以**冻结大部分层**只调顶层。

## 任务变体

- **单标签分类**：softmax + 交叉熵，如新闻分类（恰好一个类别）。
- **多标签分类**：每个类别独立 sigmoid + BCE，如"标签:体育+娱乐"可同时成立。
- **层次分类**：类别有层级结构（如"体育→球类→足球"），可用层次化分类头或逐级预测。
- **自然语言推理（NLI）**：给定前提和假设，判断蕴含/矛盾/中立——本质是三分类，输入是"前提 + 分隔符 + 假设"的句子对（d2l 用 BERT 做 SNLI）。

## 代码

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

inputs = tokenizer("A man is playing soccer.", "He is an athlete.",
                   return_tensors="pt", truncation=True, max_length=128)
outputs = model(**inputs)                  # NLI 三分类 logits
pred = outputs.logits.argmax(-1)

# 微调时用小学习率 + warmup
from torch.optim import AdamW
optimizer = AdamW(model.parameters(), lr=2e-5)
```

## 面试追问链

- **Q：文本分类方法演进？** → 词典规则 → TF-IDF+ML（朴素贝叶斯/逻辑斯谛回归）→ 词向量+RNN/CNN → 预训练模型微调。
- **Q：经典文本分类流程？** → 预处理（大小写/去标点/分词/去停用词/建词表）→ BoW/TF-IDF 表示 → NB 或逻辑斯谛回归；NB 用拉普拉斯平滑+对数概率。
- **Q：macro-F1 和 micro-F1 区别？** → 宏平均各类别等权、小类影响大；微平均按样本数加权、等价于整体准确率；类别不平衡看宏平均。
- **Q：为什么微调学习率要小？** → 预训练权重已在好区域，大 lr 会破坏已学到的通用表示。
- **Q：单标签 vs 多标签分类？** → 单标签 softmax（互斥），多标签 sigmoid（可多选），损失函数不同。
- **Q：BERT 做分类为什么取 CLS？** → `[CLS]` 位置经自注意力聚合了全句信息，作为句表示接分类头。
- **Q：NLI 怎么用 BERT 做？** → 把前提和假设拼成句子对输入，取 CLS 做三分类（蕴含/矛盾/中立）。
- **Q：类别不平衡怎么办？** → 重采样、类别权重、focal loss、关注少数类指标（F1/PR-AUC）。
- **Q：长文本超 max_length 怎么办？** → 截断（头/尾/关键段）、分段编码后池化、用长上下文模型。

## 推荐学习资源

- [动手学深度学习：微调 BERT（在线版）](https://zh.d2l.ai/chapter_natural-language-processing-applications/finetuning-bert.html)
- [Hugging Face NLP Course](https://huggingface.co/learn/nlp-course/)
- [BERT 论文 (arXiv:1810.04805)](https://arxiv.org/abs/1810.04805)
- [Stanford CS224n NLP](https://web.stanford.edu/class/cs224n/)

## 关联技能点

→ `tokenization`、`embedding`、`transformer`、`sentiment`、`llm`
