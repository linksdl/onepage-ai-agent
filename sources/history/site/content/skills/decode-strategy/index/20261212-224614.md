+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "自回归解码策略"
skill_id = "decode-strategy"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Greedy/Beam Search、Temperature/Top-k/Top-p（Nucleus）采样、Repetition Penalty、确定性与多样性权衡调参"
math = false
source = "sources/content/skills/decode-strategy.md"
+++

# 自回归解码策略

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`decode-strategy`

## 技能概述

Greedy/Beam Search、Temperature/Top-k/Top-p（Nucleus）采样、Repetition Penalty、确定性与多样性权衡调参

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | beam-search_origin.md | MD |
| AI Basics/动手学深度学习 | beam-search.md | MD |
| LLMs/llm-cookbook | 5.重排 Rerank.ipynb | IPYNB |
| LLMs/llm-cookbook | 2.关键词检索 Keyword Search.ipynb | IPYNB |
| LLMs/LLMs | Summary of ChatGPT GPT-4 Research .pdf | PDF |
| AutoDrive/03-规划控制与预测 | 12_2.2 课件-基于采样的规划算法.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | A Survey of Embodied AI：From Simulators to Research Tasks.pdf | PDF |
| Learning/03-规划控制与预测 | 12_2.2 课件-基于采样的规划算法.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- This strategy has been used to predict sequences in :numref:`sec_seq2seq`.
- Once "&lt;eos&gt;" is outputted or the output sequence has reached its maximum length $T'$, the output sequence is completed.
- So what can go wrong with greedy search?
- Let us illustrate it with an example.
- The conditional probability of this output sequence is $0.
- At time step 2, the token "C", which has the second highest conditional probability, is selected.
- Suppose that we choose the token "B" at time step 3.
- Therefore, the conditional probability of generating each token at time step 4 in :numref:`fig_s2s-prob2` is also different from that in :numref:`fig_s2s-prob1`.
- For example, when $|\mathcal{Y}|=10000$ and $T'=10$, we will need to evaluate $10000^{10} = 10^{40}$ sequences.
- This is next to impossible!
- What if only accuracy matters?
- Obviously, exhaustive search.
- What if only computational cost matters?
- Clearly, greedy search.
- It has a hyperparameter named *beam size*, $k$.
- The candidate output sequences are $A$, $C$, $AB$, $CE$, $ABD$, and $CED$.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
