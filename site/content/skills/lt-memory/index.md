+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "跨会话持久记忆"
skill_id = "lt-memory"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "写入/检索策略、会话状态沉淀、生命周期四阶段（编码/组织/检索/遗忘）、三路混合检索（向量+BM25+图）、时近度×重要度×相关度加权、时态知识图谱/海马体索引"
math = false
source = "sources/content/skills/lt-memory.md"
+++

# 跨会话持久记忆

> **等级**：进阶 ｜ **子领域**：记忆与知识 ｜ **技能 ID**：`lt-memory`

## 技能概述

写入/检索策略、会话状态沉淀、生命周期四阶段（编码/组织/检索/遗忘）、三路混合检索（向量+BM25+图）、时近度×重要度×相关度加权、时态知识图谱/海马体索引

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 91-向量检索常见面试篇.pdf | PDF |
| Learning/LLMs | 91-向量检索常见面试篇.pdf | PDF |
| LLMs/llm-cookbook | 5. 检索 Retrieval.md | MD |
| LLMs/llm-cookbook | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| LLMs/LLMs | 大模型如何处理事实？西湖大学等最新《大型语言模型中的事实性研究》综述，详述_LLM的知识、检索与领域特异性.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 面向量产的端到端实战小班课（视频+答疑）.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 三、一段式端到端算法介绍.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 多模态-模态编码器.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 宁静致远 2024年01月12日 06:45
- Annoy是高维空间求近似最近邻的一个开源库。
- Yeah，是一种适合实际应用的快速相似查找算法。
- Annoy构建一个二叉树，查询时间为O（logn）。
- 直接通过pip install annoy安装。
- gauss为随机生成高斯分布的随机数
- 上面的例子为官方github提供的例子。
- annoy接口中一般需要调整的参数有两个：树的数量n_trees和搜索过程中检查的节点数量search_k
- Faiss库是由 Facebook 开发的适用于稠密向量匹配的开源库，支持 c++ 与 python 调用。
- Faiss 支持多种向量检索方式，包括内积、欧氏距离等，同时支持精确检索与模糊搜索。
- get_nns_by_item(i, n, search_k=-1, include_distances=False): 返回最接近 i 的n个item。
- 询过程中，将检查search_k个节点，默认为n_trees* n。
- serarch_k实现了准确性和速度之间的
- include_distances为True时将返回一个包含两个列表的2元素元组:第二个包含
- get_nns_by_vector(v, n, search_k=-1, include_distances=False): 和上面的根据item查询一
- 样，只不过这里时给定一个查询向量v,比如给定一个用户embedding， 返回n个最近邻的item,

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
