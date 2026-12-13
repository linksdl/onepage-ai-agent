+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "分词与词表"
skill_id = "tokenization"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "分词与词表：BPE/SentencePiece、token 成本、中文词表设计与跨模型兼容。"
math = false
+++

# 分词与词表

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`tokenization`

## 技能概述

Tokenizer 把文本切成模型可处理的 token，是数据成本、上下文长度和多语言能力的第一道关口。BPE 与 SentencePiece 主导现代 LLM，中文因无空格和字符/词边界模糊，token 效率差异特别明显。词表设计不当会导致中文 token 数膨胀、格式字符被拆碎、跨模型迁移失败。

主线：**文本规范化 → 切分算法 → 词表训练 → 特殊符号 → 成本评估 → 推理兼容**。

```mermaid
flowchart TD
    A[原始语料] --> B[规范化: Unicode/空白/全半角]
    B --> C[BPE / Unigram / WordPiece]
    C --> D[词表与合并规则]
    D --> E[特殊 token: BOS/EOS/PAD/tool]
    E --> F[编码: text -> ids]
    F --> G[token 数与成本统计]
    G --> H{效率达标?}
    H -->|否| C
    H -->|是| I[训练/推理使用]
```

## 核心机制

### 1. 常见算法

- **BPE**：从字符开始，反复合并最高频 pair。
- **Unigram LM**：从大词表逐步删除贡献最小的 token。
- **WordPiece**：类似 BPE，但按似然增益合并。
- **Byte-level BPE**：以字节为基础，能表示任意 Unicode，但中文可能更费 token。

### 2. 中文词表

关注点：
- 单字、常用词、短语的平衡。
- 标点、全角半角、繁简体规范化。
- 数字与代码标识符的切分。
- 中英混排场景。
- 词表大小与 embedding 参数成本。

评价不是"看起来切得对"，而是同等语义下 token 数、下游困惑度与任务表现。

### 3. token 成本

成本影响：
- 训练：序列长度决定算力与上下文覆盖。
- 推理：输出 token 数决定延迟与费用。
- RAG：文档切片和上下文预算受 token 限制。
- 缓存：token 边界影响语义缓存命中。

### 4. 特殊符号与兼容

- BOS/EOS/PAD 必须明确。
- 工具调用分隔符要唯一，避免自然语言冲突。
- 不同模型 tokenizer 不通用。
- 投机解码要求草稿与目标 tokenizer 一致。
- 升级 tokenizer 通常需要重新训练或大量适配。

## 代码骨架

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(model_name)
ids = tok.encode("中文 tokenizer 成本分析", add_special_tokens=True)

print("tokens:", len(ids))
print([tok.decode([i]) for i in ids])
```

工程要点：
- 统计 Chinese chars/token、tokens/1000 chars 和格式符号拆分率。
- 对 prompt 模板做 token 级别回归，防止改版后长度暴涨。
- 保留原始文本与 token ids 的双向诊断工具。
- 多语言任务不要只用英文语料训练词表。

## 对比表

| 算法 | 代表 | 优点 | 局限 |
|---|---|---|---|
| BPE | GPT 系列 | 简单高效 | 可能产生不自然切分 |
| Unigram | SentencePiece | 概率化、可控 | 训练更复杂 |
| Byte-BPE | GPT-2/3 | 全覆盖 | 中文效率可能低 |
| 字符级 | 早期模型 | 稳健 | 序列过长 |

## 面试追问链

- **Q：为什么中文 token 成本常高于英文？** → 字节级词表可能把常用中文拆成多个 token，词表覆盖不足。
- **Q：BPE 和 Unigram 区别？** → BPE 按合并频次贪心扩展，Unigram 用语言模型概率删减词表。
- **Q：为什么要规范化 Unicode？** → 同义字符不同编码会造成 token 碎片化和训练信号分散。
- **Q：特殊 token 冲突会怎样？** → 用户输入可能伪造结构标记，破坏工具调用或对话边界。
- **Q：tokenizer 升级为什么危险？** → 同一文本映射改变，prompt、缓存、上下文长度和模型输入分布都会变。
- **Q：如何评估中文词表好坏？** → 看 token 效率、下游任务表现、格式稳定性和混排覆盖。

## 推荐学习资源

- [Hugging Face Tokenizer 文档](https://huggingface.co/docs/transformers/tokenizer_summary)
- [SentencePiece 项目](https://github.com/google/sentencepiece)
- [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://aclanthology.org/P16-1162/)
- [GPT-2 Byte-level BPE 说明](https://huggingface.co/docs/transformers/model_doc/gpt2)

## 关联技能点

→ `llm`、`transformer`、`embedding`、`prompt-eng`、`quant`、`pt-data`、`scaling-law`、`vllm`
