+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "知识图谱"
skill_id = "kg"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "知识图谱：实体关系抽取、图谱构建与存储（Neo4j/SPARQL）、知识推理与补全、GraphRAG，含对比表与面试追问链。"
math = true
+++

# 知识图谱

> **等级**：高阶 ｜ **子领域**：知识图谱 ｜ **技能 ID**：`kg`

## 技能概述

知识图谱（Knowledge Graph）用**实体-关系-实体**的三元组组织世界知识，把信息从"文本"变成"可推理的结构"。它支撑搜索增强、问答、推荐、风险控制，以及当下热门的 **GraphRAG**——用图结构组织检索知识，解决传统 RAG 缺乏全局关联的问题。核心链路：从文本抽取实体关系 → 对齐融合 → 存储查询 → 推理补全 → 应用。

主线：**三元组模型 → 实体关系抽取 → 构建与存储 → 推理补全 → GraphRAG 与应用**。

```mermaid
flowchart TD
    A[非结构化文本] --> B[实体识别 NER]
    A --> C[关系抽取 RE]
    B & C --> D[三元组 头实体,关系,尾实体]
    D --> E[实体对齐/消歧/融合]
    E --> F[图存储<br/>Neo4j / RDF三元组库]
    F --> G[查询 SPARQL/Cypher]
    F --> H[推理补全<br/>TransE/规则]
    F --> I[GraphRAG<br/>图检索+LLM]
    H & I --> J[问答/搜索/推荐]
```

## 三元组与表示

知识图谱的基本单位是三元组 $(h,r,t)$（头实体、关系、尾实体），如（姚明，出生于，上海）。两种组织方式：
- **RDF/OWL**：W3C 标准，主体-谓词-客体，配 SPARQL 查询，强调语义与推理（学术/语义网）；
- **属性图**（Neo4j）：节点可带属性、边可带属性与标签，Cypher 查询，工程易用（工业主流）。

## 实体关系抽取

- **实体识别（NER）**：从文本找实体并分类（见 `ner`），BiLSTM-CRF、BERT-CRF 是经典；
- **关系抽取（RE）**：判断两个实体间的关系，远程监督（用已有知识库自动标注）、联合抽取（同时抽实体与关系）、基于 LLM 的抽取（当前主流，提示词+结构化输出）；
- **实体对齐/消歧**：把"乔布斯/Steve Jobs"归一到同一实体，解决同名异义。

## 存储与查询

- **图数据库 Neo4j**：属性图，Cypher 声明式查询，如 `MATCH (a:Person)-[:BORN_IN]->(c:City) RETURN a,c`；擅长多跳关联查询；
- **RDF 三元组库**（Virtuoso/Jena）：SPARQL 查询，适合语义推理；
- 大规模可存图数据库或向量库 + 图结构混合。

## 知识推理与补全

图谱通常不完整，需补全缺失三元组：
- **张量分解/嵌入**：TransE 把关系看作头到尾的平移 $\mathbf{h}+\mathbf{r}\approx\mathbf{t}$，得分 $\|\mathbf{h}+\mathbf{r}-\mathbf{t}\|$，还有 TransR/ComplEx/RotatE（见 `embedding`）；
- **规则推理**：PRA、AMIE 挖掘 Horn 规则；
- **LLM 补全**：用大模型推理缺失关系。

## GraphRAG

传统 RAG 只做向量相似检索，难以回答"跨文档全局关联"问题。GraphRAG 用图组织知识：**从文档抽取实体关系建图 → 社区聚类（Leiden）+ 摘要 → 检索时结合图结构与社区摘要**，能回答全局性、多跳问题（如"这个领域的主要主题和关联"）。微软 GraphRAG 是代表实现。

| 技术 | 用途 |
| --- | --- |
| Cypher/SPARQL | 图查询 |
| TransE/RotatE | 知识图谱补全 |
| Neo4j | 属性图存储 |
| GraphRAG | 图增强检索问答 |

## 代码：Neo4j Cypher 查询

```cypher
// 建关系并做两跳查询
MERGE (y:Person {name:'姚明'})-[:BORN_IN]->(s:City {name:'上海'});

MATCH (p:Person)-[:BORN_IN]->(c:City)
WHERE c.name = '上海'
RETURN p.name, c.name;

// 多跳：某人出生的城市所属国家
MATCH (p:Person)-[:BORN_IN]->(c:City)-[:IN_COUNTRY]->(n:Country)
RETURN p.name, n.name;
```

## 面试追问链

- **Q：知识图谱和向量数据库的区别？** → 图谱存显式结构化关系、可推理多跳；向量库存隐式语义相似、擅长模糊检索。二者互补（GraphRAG 结合）。
- **Q：属性图 vs RDF？** → 属性图（Neo4j）工程易用、节点边可带属性；RDF/OWL 标准化、语义推理强。
- **Q：关系抽取有哪些方法？** → 远程监督、联合抽取、pipeline、基于 LLM 的结构化抽取。
- **Q：TransE 的原理？** → 把实体和关系嵌入向量空间，关系作平移 $\mathbf{h}+\mathbf{r}\approx\mathbf{t}$，用距离打分。
- **Q：什么是实体对齐？** → 把不同来源/表述指向同一现实实体的节点合并，解决歧义与重复。
- **Q：GraphRAG 相比普通 RAG 优势？** → 利用图结构与社区摘要，能回答跨文档全局/多跳问题。
- **Q：知识图谱为什么难做？** → 抽取噪声、实体歧义、图谱稀疏、构建成本高、维护困难。
- **Q：Cypher 和 SPARQL 区别？** → Cypher 查属性图（Neo4j），SPARQL 查 RDF 三元组，语法与数据模型不同。

## 推荐学习资源

- [知识图谱综述](https://arxiv.org/abs/2003.02320)
- [Neo4j Cypher 文档](https://neo4j.com/docs/cypher-manual/current/)
- [Microsoft GraphRAG](https://github.com/microsoft/graphrag)
- [TransE 论文](https://papers.nips.cc/paper/5071-translating-embeddings-for-modeling-multi-relational-data)

## 关联技能点

→ `ner`（实体识别）、`embedding`（知识图谱嵌入）、`rag`（GraphRAG 基础）、`gnn`（图神经网络）、`llm-system`（检索系统）
