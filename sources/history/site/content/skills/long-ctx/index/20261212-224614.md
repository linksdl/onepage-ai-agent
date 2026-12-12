+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "长上下文"
skill_id = "long-ctx"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "RoPE 外推变体（NTK/YaRN/PI/基频缩放）、Ring Attention、LongLoRA、上下文压缩"
math = false
source = "sources/content/skills/long-ctx.md"
+++

# 长上下文

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`long-ctx`

## 技能概述

RoPE 外推变体（NTK/YaRN/PI/基频缩放）、Ring Attention、LongLoRA、StreamingLLM/Infini-Attention 记忆压缩、上下文压缩

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | attention-scoring-functions_origin.md | MD |
| AI Basics/动手学深度学习 | attention-scoring-functions.md | MD |
| PnC_Codes/PythonRobotics-master | k_means_object_clustering_main.rst | RST |
| LLMs/llm-cookbook | 5. 推断 Inferring.md | MD |
| LLMs/llm-cookbook | 6. 问答 Question Answering.md | MD |
| LLMs/LLMs | 【Air Street Capital】2023年AI现状报告.pdf | PDF |
| LLMs/LLMs | 10-Fast and Memory-Efficient Exact Attention.pdf | PDF |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- In the following implementation of the scaled dot product attention, we use dropout for model regularization.
- When they are the same, the scaled dot-product attention scoring function is more computationally efficient.
- Modify keys in the toy example and visualize attention weights.
- Do additive attention and scaled dot-product attention still output the same attention weights?
- Using matrix multiplications only, can you design a new scoring function for queries and keys with different vector lengths?
- When queries and keys have the same vector length, is vector summation a better design than dot product for the scoring function?
- :numref:`sec_nadaraya-watson`使用了高斯核来对查询和键之间的关系建模。
- 高斯核指数部分可以视为*注意力评分函数*（attention scoring function），
- 简称*评分函数*（scoring function），
- 然后把这个函数的输出结果输入到softmax函数中进行运算。
- 通过上述步骤，将得到与键对应的值的概率分布（即注意力权重）。
- 最后，注意力汇聚的输出就是基于这些注意力权重的值的加权和。
- :numref:`fig_qkv`中的注意力机制框架。
- 如何将注意力汇聚的输出计算成为值的加权和，
- [计算注意力汇聚的输出为值的加权和](.
- 注意力汇聚函数$f$就被表示成值的加权和：

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
