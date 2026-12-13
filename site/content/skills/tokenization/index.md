+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "文本规范化与分词"
skill_id = "tokenization"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 16:02"
version = 2
description = "文本规范化与分词：文本规范化（大小写折叠/词目还原）、空格与正则分词、BPE 完整算法（频次合并/词尾符/贪心切分）、SentencePiece、分句、token 成本、中文词表设计与跨模型兼容。"
math = false
+++

# 分词与词表

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`tokenization`

## 技能概述

Tokenizer 把文本切成模型可处理的 token，是数据成本、上下文长度和多语言能力的第一道关口。它包含一条完整链路：先**规范化**文本、再按某种**切分策略**（规则或子词）断词、训练出词表、定义特殊符号、最后评估 token 成本与推理兼容性。BPE 与 SentencePiece 主导现代 LLM；中文因无空格、字符/词边界模糊，token 效率差异特别明显。

主线：**文本规范化 → 分词（规则 → 子词）→ 词表训练 → 特殊符号 → 成本评估 → 分句与推理兼容**。

```mermaid
flowchart TD
    A[原始语料] --> B[规范化: 大小写折叠/词目还原/Unicode]
    B --> C[切分: 空格/正则 → BPE/Unigram/WordPiece]
    C --> D[词表与合并规则]
    D --> E[特殊 token: BOS/EOS/PAD/tool]
    E --> F[编码: text -> ids]
    F --> G[token 数与成本统计]
    G --> H{效率达标?}
    H -->|否| C
    H -->|是| I[训练/推理使用 + 分句]
```

## 文本规范化

切分之前先把"写法不同但语义相同"的形式统一，减少词表膨胀、提升匹配率：

- **大小写折叠（case folding）**：把英文大写统一成小写。搜索场景用户常用小写，而计算机视大小写为不同字符，不折叠会导致人名/地名的大小写变体匹配失败。
- **词目还原（lemmatization）**：把变形词还原为词典原型——`am/is/are → be`、`cats/cat's → cat`。它借助词典（如 NLTK 的 WordNet），不同于更粗糙的**词干还原（stemming）**（按规则截断词缀，可能得到非真实词）。词形对语义影响小，却大幅撑大词表，故很多任务先做还原。
- **Unicode / 空白 / 全半角规范化**：同义字符不同编码会造成 token 碎片化，训练信号被分散。

注意：是否大小写折叠要看任务——NER、大小写敏感的场景可能要保留原始大小写信号。

## 分词方法：从规则到子词

### 空格与正则分词

印欧语系用空格分词，最简单就是按空格切（`text.split()`），但它**切不开紧跟单词的标点**。改进路线是用正则表达式描述"合法的词元模式"：

| 要处理的现象 | 正则思路 | 例 |
|---|---|---|
| 单词/标点 | `\w+`（字母数字下划线）、`\S\w*`（非空白起头） | 拆出 `No, it's free!` |
| 连字符 | `(?:[-']\w+)*`（非捕获组匹配连字符后接词） | `state-of-the-art` |
| 缩写 / 网址 | `(\w+\.)+\w+(\.)*`，`.` 需转义为 `\.` | `U.S.A.`、`arxiv.org` |
| 货币 / 百分比 | `\$?\d+(\.\d+)?%?` | `$3.40`、`3.5%` |
| 省略号 | `\.\.\.` | `...`（本身表意，需保留） |

要点：`.`、`+`、`?`、`(`、`)`、`$` 在正则中是元字符，匹配字面值必须加反斜杠转义；`\d` 是数字、`?` 表示前一项 0 或 1 次、`*` 是 0 或多次。规则法可控但难覆盖全部语言现象，现代系统多用子词算法。

NLTK 等工具包封装了上述分词、词性标注、词干还原、句法/语义分析等能力，可作为规则分词的现成实现。

### 子词分词与 BPE 算法

子词分词在字符与整词之间取平衡，兼顾词表规模与未登录词。**BPE（Byte-Pair Encoding）** 的训练是一个迭代合并过程：

1. 以字符为初始词表，按空格把语料切成词元，并可加词尾标识符（如 `_`）标记词边界——这样能更好区分相似子串（如 `form` **`al`** 与 `al` **`most`**）；
2. 统计语料中**最常相邻的两个符号** $C_1C_2$；
3. 把新符号 $C_1C_2$ 加入词表，并把语料中所有相邻的 $C_1,C_2$ 替换为它；
4. 重复 $k$ 次（$k$ 即目标合并次数 / 词表增量）。

**切分新句子**时，按合并规则在词表中习得的先后顺序（越早学得优先级越高）**贪心**地把字符反复合并，直到无法再合并。例：`nanjing beijing` 会先合成 `ng`、再合成 `be`、`bei`……得到子词序列。其他主流算法：

- **Unigram LM**：从大词表出发，逐步删除对语料似然贡献最小的 token。
- **WordPiece**：类似 BPE，但按似然增益而非纯频次合并（BERT 采用）。
- **Byte-level BPE**：以字节为基础，可表示任意 Unicode，但中文可能更费 token。

## 中文词表与成本

关注点：
- 单字、常用词、短语的平衡；标点、全角半角、繁简体规范化；数字与代码标识符的切分；中英混排场景；词表大小与 embedding 参数成本。

评价不是"看起来切得对"，而是同等语义下 token 数、下游困惑度与任务表现。

**token 成本**影响：训练时序列长度决定算力与上下文覆盖；推理时输出 token 数决定延迟与费用；RAG 文档切片和上下文预算受 token 限制；缓存命中受 token 边界影响。

**特殊符号与兼容**：BOS/EOS/PAD 必须明确；工具调用分隔符要唯一，避免与自然语言冲突；不同模型 tokenizer 不通用；投机解码要求草稿与目标 tokenizer 一致；升级 tokenizer 通常需要重训或大量适配。

## 分句

长文本（新闻、财报、日志）需先切成句子。最直觉是按 `! ? .` 等标点切，但存在**歧义**：英文句号 `.` 同时是缩写符（`Inc.`、`Ph.D.`、`Mr.`）和小数点（`3.5`、`.3%`）。稳妥做法是**先分词、再据词元判断句子边界**——缩写词元后不切、数字内部不切。

## 代码骨架

```python
import re
from transformers import AutoTokenizer

# 规则分词：组合多种模式（单词/缩写/货币/省略号）
pattern = r"\$?\d+(\.\d+)?%?|(\w+\.)+\w+|[a-zA-Z]+(?:[-'][a-zA-Z]+)*|\S\w*"
tokens = re.findall(pattern, "U.S.A. costs $3.40, not 3.5% ...")

tok = AutoTokenizer.from_pretrained(model_name)
ids = tok.encode("中文 tokenizer 成本分析", add_special_tokens=True)
print("tokens:", len(ids), [tok.decode([i]) for i in ids])
```

工程要点：统计 Chinese chars/token、tokens/1000 chars 和格式符号拆分率；对 prompt 模板做 token 级回归，防止改版后长度暴涨；保留原文与 token ids 的双向诊断工具；多语言任务不要只用英文语料训练词表。

## 对比表

| 算法 | 代表 | 优点 | 局限 |
|---|---|---|---|
| 空格/正则 | 早期系统 | 简单可控 | 难覆盖全部语言现象 |
| BPE | GPT 系列 | 简单高效 | 可能产生不自然切分 |
| Unigram | SentencePiece | 概率化、可控 | 训练更复杂 |
| Byte-BPE | GPT-2/3 | 全覆盖 | 中文效率可能低 |
| 字符级 | 早期模型 | 稳健 | 序列过长 |

## 面试追问链

- **Q：BPE 的训练与切分过程？** → 从字符集出发，迭代把最高频相邻符号对合并进词表；切分时按习得优先级贪心合并字符成子词。词尾标识符有助于区分跨词相同子串。
- **Q：为什么中文 token 成本常高于英文？** → 字节级词表可能把常用中文拆成多个 token，词表覆盖不足。
- **Q：BPE 和 Unigram / WordPiece 区别？** → BPE 按合并频次贪心扩展；Unigram 用语言模型概率删减词表；WordPiece 按似然增益合并。
- **Q：lemmatization 和 stemming 区别？** → 前者借词典还原为真实词目（cats→cat），后者按规则截词缀、可能不是真词。
- **Q：为什么要规范化 Unicode / 大小写？** → 同义字符不同编码或大小写会造成 token 碎片化、匹配失败、训练信号分散。
- **Q：分句为什么不能只按句号切？** → 句号可能是缩写（`Inc.`）或小数点（`3.5`），需先分词再判断边界。
- **Q：特殊 token 冲突会怎样？** → 用户输入可能伪造结构标记，破坏工具调用或对话边界。
- **Q：tokenizer 升级为什么危险？** → 同一文本映射改变，prompt、缓存、上下文长度和模型输入分布都会变。
- **Q：如何评估中文词表好坏？** → 看 token 效率、下游任务表现、格式稳定性和混排覆盖。

## 推荐学习资源

- [Hugging Face Tokenizer 文档](https://huggingface.co/docs/transformers/tokenizer_summary)
- [SentencePiece 项目](https://github.com/google/sentencepiece)
- [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://aclanthology.org/P16-1162/)
- [GPT-2 Byte-level BPE 说明](https://huggingface.co/docs/transformers/model_doc/gpt2)

## 关联技能点

→ `llm`、`transformer`、`embedding`、`prompt-eng`、`quant`、`pt-data`
