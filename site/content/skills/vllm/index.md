+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "vLLM 推理服务"
skill_id = "vllm"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "vLLM/SGLang 推理服务：PagedAttention、连续批处理、吞吐调优"
math = false
source = "sources/content/skills/vllm.md"
+++

# vLLM 推理服务

> **等级**：高阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`vllm`

## 技能概述

vLLM/SGLang 推理服务：PagedAttention、连续批处理、吞吐调优；vLLM-Omni 多模态生成推理

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 64-大模型推理加速工具 —— vLLM.pdf | PDF |
| Learning/LLMs | 64-大模型推理加速工具 —— vLLM.pdf | PDF |
| Learning/LLMs-Interview | output_1754208752.txt | TXT |
| Learning/LLMs-Interview | output_1754209653.txt | TXT |
| Learning/LLMs-Git | output_1754208752.txt | TXT |
| Learning/LLMs-Git | output_1754209653.txt | TXT |
| LLMs/LLMs | 63-LLM（大语言模型）部署加速方法——PagedAttention篇.pdf | PDF |
| Learning/LLMs | 63-LLM（大语言模型）部署加速方法——PagedAttention篇.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 宁静致远 2023年09月29日 12:56
- 随着大语言模型（LLM）的不断发展，这些模型在很大程度上改变了人类使用 AI 的方式。
- 模型提供服务仍然存在挑战，即使在昂贵的硬件上也可能慢得惊人。
- 最近，来自加州大学伯克利分校的研究者开源了一个项目 vLLM，该项目主要用于快
- vLLM 的核心是 PagedAttention，这是一种新颖的注意力算法，它将在操作系统的虚拟内
- 存中分页的经典思想引入到 LLM 服务中。
- 配备了 PagedAttention 的 vLLM 将 LLM 服务状态重新定义：它比 HuggingFace Transformers 提供高达 24 倍的
- 简之，vLLM是一个开源的LLM推理和服务引擎。
- 它利用了全新的注意力算法「PagedAttention」，有效地管理注
- 配备全新算法的vLLM，重新定义了LLM服务的最新技术水平：
- 与HuggingFace Transformers相比，它提供高达24倍的吞吐量，而无需进行任何模型架构更改。
- 值得一提的是，「小羊驼」Vicuna在demo中用到的就是FastChat和vLLM的一个集成。
- 正如研究者所称，vLLM最大的优势在于——提供易用、快速、便宜的LLM服务。
- 这意味着，未来，即使对于像LMSYS这样计算资源有限的小型研究团队也能轻松部署自己的LLM服务。
- 4 vLLM 支持哪些 Huggingface 模型 ?
- • PagedAttention 可以有效的管理注意力的键和值；

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
