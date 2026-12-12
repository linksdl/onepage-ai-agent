+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "KV Cache 优化"
skill_id = "infer-kv"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "KV Cache 原理与优化：PagedAttention、KV 量化、前缀缓存、显存与首 token 时延权衡"
math = false
source = "sources/content/skills/infer-kv.md"
+++

# KV Cache 优化

> **等级**：高阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`infer-kv`

## 技能概述

KV Cache 原理与优化：PagedAttention、KV 量化、前缀缓存、显存与首 token 时延权衡；KV 缓存感知路由

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3. 迭代优化 Iterative.md | MD |
| LLMs/llm-cookbook | 2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md | MD |
| LLMs/LLMs | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf | PDF |
| LLMs/LLMs | 43-显存优化策略篇.pdf | PDF |
| AI Basics/DeepLearning-master | 8 深度模型中的优化.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 机器学习优化方法知识点.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 深度学习优化方法知识点.md | MD |
| AI Basics/动手学强化学习 | 第17章-基于模型的策略优化.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
