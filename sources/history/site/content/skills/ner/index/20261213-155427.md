+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "命名实体识别"
skill_id = "ner"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "命名实体识别 NER：BIO/BILOU 标注、BiLSTM-CRF/BERT-CRF、嵌套实体与跨度方法、少样本与大模型抽取，含对比表与面试追问链。"
math = true
+++

# 命名实体识别

> **等级**：进阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`ner`

## 技能概述

命名实体识别（NER）从文本中找出实体（人名/地名/机构/时间等）并分类，是信息抽取、知识图谱构建、搜索问答的基础。主流是**序列标注**（给每个 token 打 BIO 标签），BERT-CRF 是强基线；复杂场景有嵌套实体、少样本、领域迁移，大模型抽取正成为新范式。

主线：**标注体系 → 序列标注模型（BiLSTM-CRF/BERT-CRF）→ 解码 CRF → 嵌套实体 → 少样本/大模型**。

```mermaid
flowchart TD
    A[文本 token 序列] --> B[标注体系 BIO/BILOU]
    B --> C[编码器]
    C --> C1[BiLSTM]
    C --> C2[BERT]
    C1 & C2 --> D[CRF 层<br/>建模标签转移约束]
    D --> E[Viterbi 解码最优标签序列]
    E --> F[实体片段]
    C --> G[嵌套实体<br/>span 枚举/多层]
    C --> H[大模型抽取<br/>指令/结构化输出]
```

## 标注体系

- **BIO**：B-开始、I-内部、O-非实体（如 B-PER/I-PER）；
- **BILOU**：B 开始、I 内部、L 结束、O 外部、U 单字实体，信息更丰富。

标注体系决定了标签间的合法转移（如 I-PER 不能跟在 B-ORG 后），CRF 能建模这些约束。

## 序列标注模型

**BiLSTM-CRF**：BiLSTM 编码每个 token 的上下文，输出各标签分数，CRF 层建模标签间转移，用 Viterbi 解码全局最优序列。CRF 的转移矩阵学习"B-X 后应该是 I-X 而非 O"这类约束，比独立分类更准。

**BERT-CRF / BERT-Softmax**：BERT 提特征后接 CRF 或简单 softmax。BERT 的强上下文表示让 softmax 往往就够好，CRF 提升有限但在小数据/严格约束下仍有用。

CRF 损失（条件随机场）：给定序列 $\mathbf{x}$ 和标签 $\mathbf{y}$：
$$P(\mathbf{y}|\mathbf{x})=\frac{\exp\big(\sum_t s_t(y_t)+\sum_t T_{y_{t-1},y_t}\big)}{\sum_{\mathbf{y}'}\exp(\cdots)}$$
学习发射分数 $s$ 和转移 $T$。

## 嵌套实体与复杂场景

BIO 难处理**嵌套实体**（"中国人民银行行长"里"中国人民银行"是机构、整体也是职位相关）。方法：
- **Span 枚举**：枚举所有候选跨度并分类（用于嵌套/不连续实体）；
- **多层序列标注**：每层标一类实体；
- **MRC（机器阅读理解）式**：用问答抽取每类实体。

**领域迁移**：通用模型在医疗/法律等领域下降，需领域数据微调或继续预训练。**少样本**：原型网络、prompt 方法、数据增强。

## 大模型抽取

用 LLM 做 NER：指令"提取文本中的人名和机构，输出 JSON"，零样本可用、能处理嵌套与新类型；不足是成本/延迟、结构化输出稳定性（用 constrained decoding/JSON schema）。工业上常小模型（BERT-CRF）跑大规模+大模型处理难例。

| 方法 | 特点 |
| --- | --- |
| BiLSTM-CRF | 经典、轻量 |
| BERT-CRF/Softmax | 强基线 |
| Span 方法 | 处理嵌套 |
| LLM 抽取 | 零样本、灵活 |

## 代码：BERT-CRF 骨架

```python
# 概念示意（torchcrf）
# from transformers import AutoModel
# from torchcrf import CRF
bert = AutoModel.from_pretrained("bert-base-chinese")
crf = CRF(num_tags=9, batch_first=True)
# logits = bert(input_ids).last_hidden_state → 分类头 → [B,T,num_tags]
# loss = -crf(logits, labels, mask)         # CRF 负对数似然
# best_path = crf.decode(logits, mask)      # Viterbi 解码
print("NER: BERT 编码 → CRF 约束 → Viterbi 解码")
```

## 面试追问链

- **Q：BIO 和 BIOUL 区别？** → BILOU 额外区分结束(L)和单字(U)，信息更丰富、边界更清晰。
- **Q：为什么用 CRF 而不是 softmax？** → CRF 建模标签间转移约束（B-X→I-X），解码全局最优序列，避免非法标注。
- **Q：BERT 后还需要 CRF 吗？** → BERT 强表示下 softmax 常够用；CRF 在小数据/强约束场景仍有增益。
- **Q：Viterbi 算法做什么？** → 动态规划求 CRF 概率最高的标签序列。
- **Q：嵌套实体怎么处理？** → span 枚举/多层标注/MRC 式抽取，BIO 本身难表达嵌套。
- **Q：领域 NER 效果差怎么办？** → 领域数据微调、继续预训练、术语词典增强（见 `kg`）。
- **Q：大模型做 NER 的优劣？** → 零样本灵活、能处理新类型；成本高、结构化输出需约束。
- **Q：NER 和实体链接/对齐的区别？** → NER 找出并分类实体，实体链接把实体指称关联到知识库条目（见 `kg`）。

## 推荐学习资源

- [BiLSTM-CRF 论文](https://arxiv.org/abs/1508.01991)
- [Hugging Face NER 教程](https://huggingface.co/docs/transformers/tasks/token_classification)
- [嵌套 NER 综述](https://arxiv.org/abs/2004.12230)

## 关联技能点

→ `kg`、`ie`、`transformer`、`embedding`、`llm-eval`、`mt`

