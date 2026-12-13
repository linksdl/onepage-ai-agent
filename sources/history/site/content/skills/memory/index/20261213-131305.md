+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "记忆与上下文管理"
skill_id = "memory"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "记忆系统：分层记忆、上下文压缩、会话状态持久化、CoALA 四类记忆（工作/情节/语义/程序）、失效治理与级联溯源清理，含架构、对比表、代码与面试追问链。"
+++

# 记忆与上下文管理

> **等级**：进阶 ｜ **子领域**：记忆与知识 ｜ **技能 ID**：`memory`

## 技能概述

Agent 的记忆不是简单地"存聊天记录"，而是按用途分层、可写入可检索、还需要治理的知识系统。CoALA 框架把记忆分成四类：**工作记忆**（当前上下文窗口）、**情节记忆**（过往交互轨迹）、**语义记忆**（事实与知识图谱）、**程序记忆**（技能与 SOP）。记忆系统的核心挑战是：写什么、何时写、怎么检索、如何失效治理（避免陈旧/幻觉污染）。

```mermaid
flowchart TD
    A[交互事件] --> B[工作记忆<br/>当前上下文窗口]
    B --> C{值得长期保留?}
    C -->|情节| D[情节记忆<br/>交互轨迹/事件]
    C -->|事实| E[语义记忆<br/>事实库/知识图谱]
    C -->|流程| F[程序记忆<br/>SOP/技能]
    D & E & F --> G[检索: 向量+关键词+图]
    G --> H[注入工作记忆]
    H --> B
    I[失效治理: 被取代/陈旧/幻觉污染] --> D & E & F
```

## CoALA 四类记忆

| 类型 | 存什么 | 生命周期 | 典型实现 |
|---|---|---|---|
| 工作记忆 | 当前对话/推理上下文 | 会话内、易失 | context window |
| 情节记忆 | "上次做了什么"的轨迹 | 跨会话、可回溯 | 事件日志 + 时间索引 |
| 语义记忆 | 世界事实、用户偏好 | 持久、可更新 | 向量库 + 知识图谱 |
| 程序记忆 | 怎么做事的流程/SOP | 持久、少变 | skill/规则库 |

## 写入与检索

- **写入策略**：不是什么都存——用重要性/新颖度/复用价值筛选；情节记忆带时间戳与来源，语义记忆做冲突消解。
- **检索策略**：三路混合（向量语义 + BM25 关键词 + 图关系），按时近度 × 重要度 × 相关度加权排序。
- **上下文压缩**：把长轨迹摘要成要点再注入，避免窗口溢出（详见 `ctx-window`）。

## 失效治理

记忆会"变坏"：
- **被取代**：用户改了偏好，旧事实被新事实取代，需标记失效而非两者共存。
- **陈旧**：事实过时（"我住在北京"→搬走了），需时效衰减与定期核验。
- **幻觉污染**：模型生成的错误被写入记忆，之后反复被检索放大。

治理手段：每条记忆带来源与置信度、支持溯源清理（改一条能级联更新相关条目）、写入前校验、定期审计。

## 代码：记忆写入与混合检索骨架

```python
def write_memory(event, importance_threshold=0.6):
    imp = estimate_importance(event)          # 重要性打分
    if imp < importance_threshold:
        return None
    mem = {'content': event['text'],
           'type': classify(event),           # episodic/semantic/procedural
           'source': event['source'],
           'timestamp': now(),
           'confidence': event.get('conf', 1.0)}
    store.insert(mem)
    if mem['type'] == 'semantic':
        kg.upsert_fact(mem['content'])        # 冲突消解/取代旧事实
    return mem

def retrieve(query, k=5):
    vec_hits = vecdb.search(query, k=k)
    kw_hits = bm25.search(query, k=k)
    graph_hits = kg.neighbors(query)
    fused = reciprocal_rank_fusion([vec_hits, kw_hits, graph_hits])
    return rerank_by_recency_importance(fused)[:k]
```

## 面试追问链

- **Q：Agent 为什么要分层记忆？** → 不同信息的用途、生命周期、检索方式不同；分层能按需存取、避免把全部历史塞进上下文。
- **Q：情节记忆和语义记忆的区别？** → 情节记"发生过什么"（带时间/轨迹），语义记"什么是对的"（事实/知识），后者要冲突消解。
- **Q：为什么记忆需要失效治理？** → 陈旧/被取代/幻觉污染的记忆会被反复检索放大，导致 Agent 持续基于错误信息行动。
- **Q：如何防止幻觉写入记忆？** → 写入前校验、绑定来源与置信度、关键事实需外部确认、定期审计与溯源清理。
- **Q：记忆检索为什么多路混合？** → 向量擅长语义相似、关键词擅长精确匹配、图擅长关系推理，互补提升召回与准确。

## 推荐学习资源

- [CoALA: Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427)
- [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
- [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)

## 关联技能点

→ `lt-memory`（跨会话持久记忆）、`ctx-window`（上下文窗口管理）、`rag`（检索增强）、`vecdb`（向量库）、`agent-framework`（Agent 框架）、`hallucination`（幻觉抑制）
