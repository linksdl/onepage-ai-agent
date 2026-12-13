+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "情感分析"
skill_id = "sentiment"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "情感分析：文本情感极性分类，用 RNN/CNN/BERT 与预训练词向量建模，并延伸到细粒度情感、方面级情感（ABSA）与立场检测。以动手学深度学习情感分析章节为主体，含代码与面试追问链。"
math = false
+++

# 情感分析

> **等级**：基础 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`sentiment`

## 技能概述

情感分析（Sentiment Analysis）判断文本的情感倾向（正面/负面/中性），是最经典的 NLP 分类任务。动手学深度学习以 IMDB 影评为数据集，演示了用**预训练词向量 + RNN** 或 **CNN/BERT** 把变长文本编码成固定向量再分类的完整流程。现代应用进一步细化为方面级情感、细粒度情感与立场检测。

```mermaid
flowchart TD
    A[文本: 一段影评] --> B[分词 tokenize]
    B --> C[词嵌入<br/>预训练词向量 GloVe]
    C --> D{编码模型}
    D -->|RNN| E[末隐状态/池化<br/>句向量]
    D -->|CNN| F[卷积+n-gram特征<br/>最大池化]
    D -->|BERT| G[CLS 向量]
    E --> H[全连接分类]
    F --> H
    G --> H
    H --> I[正面/负面]
    J[方面级 ABSA<br/>针对某属性情感] -.-> I
```

## 文本表示与建模

分词后每个词映射为词向量（可用预训练的 GloVe/word2vec 初始化，见 `embedding`），得到词向量序列。如何把变长序列变成固定长度的**句子表示**：

- **RNN 法**：取最后一个隐状态 $\mathbf{h}_T$ 或对所有隐状态做池化（mean/max）作为句向量，再接全连接分类。能捕捉序列依赖。
- **CNN 法**：用不同宽度的卷积核提取 n-gram 局部特征，全局最大池化，擅长抓关键短语（如"非常好"）。
- **BERT 法**：取 `[CLS]` 位置的表示接分类头，预训练带来的语义理解最强，是当前主流（见 `nlp-cls`）。

文档的关键实践：**用预训练词向量初始化嵌入层**（冻结或微调），在数据有限时显著提升效果——迁移学习的思想。

## 细粒度方向（延伸）

- **方面级情感分析（ABSA）**：不只判整句情感，而是针对具体方面（"屏幕好但电池差"→ 屏幕:正、电池:负），常结合注意力聚焦方面词。
- **细粒度情感**：从正/负扩展到 1-5 星、情绪类别（喜/怒/哀/惧）。
- **立场检测**：判断作者对某目标的支持/反对/中立，与情感相关但不同（对某对象负面情感未必是反对立场）。

## 代码

```python
import torch.nn as nn

class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, pretrained_emb=None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        if pretrained_emb is not None:
            self.emb.weight.data.copy_(pretrained_emb)   # 预训练词向量初始化
        self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)               # 正面/负面

    def forward(self, x, lengths):
        e = self.emb(x)
        out, h = self.rnn(e)                 # h: [1, B, hidden]
        return self.fc(h.squeeze(0))
```

## 面试追问链

- **Q：情感分析有哪些建模方式？** → 规则/词典法、传统 ML（TF-IDF+SVM）、深度学习（RNN/CNN/BERT）。
- **Q：为什么用预训练词向量？** → 数据有限时提供通用语义先验，缓解数据稀疏、加速收敛。
- **Q：RNN 和 CNN 做情感分析各有何优劣？** → RNN 捕捉长程上下文，CNN 抓关键 n-gram、并行快；BERT 效果最好。
- **Q：方面级情感和普通情感区别？** → 前者针对句子中具体属性分别判断，需定位方面词并结合注意力。
- **Q：情感分析和立场检测区别？** → 情感是情绪正负，立场是对目标的支持/反对，二者不总一致。
- **Q：如何处理变长文本？** → padding + masking、取末隐状态/池化、打包序列（pack_padded_sequence）。

## 推荐学习资源

- [动手学深度学习：情感分析（在线版）](https://zh.d2l.ai/chapter_natural-language-processing-applications/sentiment-analysis-rnn.html)
- [Stanford CS224n NLP](https://web.stanford.edu/class/cs224n/)
- [Hugging Face NLP Course](https://huggingface.co/learn/nlp-course/)

## 关联技能点

→ `embedding`、`nlp-cls`、`tokenization`、`transformer`、`llm`
