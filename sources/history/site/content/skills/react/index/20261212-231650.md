+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ReAct"
skill_id = "react"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "推理-行动交替、轨迹组织、失败恢复、CoT-only 幻觉/Act-only 规划缺失对照、扩展推理与工具调用原生统一"
math = false
source = "sources/content/skills/react.md"
+++

# ReAct

> **等级**：基础 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`react`

## 技能概述

推理-行动交替、轨迹组织、失败恢复、CoT-only 幻觉/Act-only 规划缺失对照、扩展推理与工具调用原生统一

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 4. 协同推理和行动 ReAct.ipynb | IPYNB |
| Learning/LLMs | 4. 协同推理和行动 ReAct.ipynb | IPYNB |
| Learning/LLMs-Interview | 4. 协同推理和行动 ReAct.ipynb | IPYNB |
| PhyAI-shenlan/41-工业级 RAG系统与Agent应用开发实践 | 13第2讲课件 提示词与ReAct基础_学员版.pdf | PDF |
| Learning/LLMs-Interview | 14-评测与幻觉.pdf | PDF |
| LLMs/llm-cookbook | 5. 处理输入-思维链推理 Chain of Thought Reasoning.md | MD |
| LLMs/LLMs | 62-LLMs 推理性能面.pdf | PDF |
| LLMs/LLMs | 71-如何缓解大模型幻觉？.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 用示例或伪代码让模型学习格式与逻辑。
- • 或者使用这样的提示词分阶段推理：
- • 在大模型记忆有限或知识更新不及时时尤其有用
- 层级：L5-推理与部署（质控）｜ 前置依赖：08、11 题库来源：《35-评测面》《69-幻觉面》《70-幻觉问题篇》
- 《71-缓解幻觉》《79-测试集数据泄露》 MMLU/长上下文/LLM-as-judge 等新基准与 2024-26 幻觉口径标注【外部
- 说清大模型评测维度（honest 原则、人工/自动评估、工具链）与传统 benchmark 失效原因
- 系统讲幻觉：定义与分类（Faithfulness/Factualness）、八类成因、度量与缓解（题库三部曲）
- 掌握测试集数据泄露问题：定义、三步解法、泄露比例实证（79 号）
- 补全现行评测体系：MMLU/GSM8K/长上下文/Arena、LLM-as-judge、防污染动态基准【含外部补充】
- 【浅】评测维度与 honest 原则 · 幻觉定义 · 数据泄露是什么
- 【中】幻觉八成因（源目标差异/重复/噪声/解码随机性…） · SelfCheckGPT · 泄露三分类
- 【深】幻觉缓解七法分层（数据/模型/对齐/解码） · LLM-as-judge 偏差 · 动态防污染基准
- 来源：《35-大模型（LLMs）评测面》
- 当前superGLUE, GLUE, 包括中文的CLUE 的benchmark都在不太合适评估大模型。
- 2 大模型的honest原则是如何实现的？
- 模型如何判断回答的知识是训练过的已知的知识，怎么训练这种能

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/41-工业级 RAG系统与Agent应用开发实践/第1章 大模型与Agent入门/1.Agent第三期开班.pdf`（sha `540e960ac0ed`）· 第7页

《工业级RAG系统与Agent应用开发实践》- 第三期
第一周 6月18日 第1章：大模型与Agent入门
第二周 6月26日 第2章：提示词与ReAct基础
第三周 7月3日 第3章：朴素RAG搭建与评估
第四周 7月10日 第4章：RAG深度优化
第五周 7月17日 第5章：MCP入门与Agent协议
第六周 7月24日 第6章：DeepResearch复现
第七周 7月31日 第7章：多Agent架构与常用工具集成
第八周 8月7日 第8章：通用智能体Manus类应用实现
课程内容：见目录
更新时间：每周五晚7点（北京时间）
更新速度：每周更新1章，如果章节内容较多会分2次
更新
视频时长：每次1-2小时左右
课程周期：3个月左右
服务（答疑+批改作业）周期：同课程周期（约3个月）
注：如遇特殊情况，每周具体更新时间及内容以群内通知为准。
课程安排

