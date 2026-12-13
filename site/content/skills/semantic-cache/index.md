+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "语义缓存"
skill_id = "semantic-cache"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "基于 embedding 相似度的语义缓存：命中判定、失效、隐私隔离与推理降本。"
math = false
+++

# 语义缓存

> **等级**：进阶 ｜ **子领域**：大小模型协同 ｜ **技能 ID**：`semantic-cache`

## 技能概述

语义缓存不要求查询字符串完全相同，而是用 embedding 相似度判断"这个问题是否已经被回答过"。GPTCache 类系统把 query、上下文摘要、模型输出和元数据存入缓存，命中时直接返回或改写答案，从而降低 LLM 延迟和成本。难点在于阈值校准、上下文/权限隔离、时效失效和错误答案传播。

主线：**请求规范化 → embedding → 相似检索 → 命中判定 → 权限/时效检查 → 返回或回源**。

```mermaid
flowchart TD
    A[用户请求 q] --> B[规范化与敏感信息清洗]
    B --> C[Embedding 编码]
    C --> D[向量库检索 Top-K]
    D --> E{相似度达阈值?}
    E -->|否| F[调用模型生成]
    E -->|是| G[权限与时效检查]
    G --> H{有效?}
    H -->|是| I[返回缓存答案]
    H -->|否| F
    F --> J[质量检查后写入缓存]
    I --> K[记录命中与反馈]
    J --> K
```

## 核心机制

### 1. 命中判定

常见相似度：
$$
s(q,q_i)=\frac{e(q)\cdot e(q_i)}{\|e(q)\|\|e(q_i)\|}
$$

但只用余弦相似会误判：
- "如何退款"与"如何不退款"很接近但意图相反。
- 数字、日期、否定词变化会改变答案。
- 多轮对话中上下文不同，答案不能复用。

实践做法：
- embedding 相似 + 关键词/规则校验。
- 对关键实体、数值、否定词做强校验。
- 用 answer verifier 或轻量模型二次判定。

### 2. 缓存键设计

缓存键不等于 query 文本，通常包括：
- 规范化 query。
- 文档/检索上下文指纹。
- 模型与 prompt 模板版本。
- 用户权限域。
- 语言与输出格式要求。

### 3. 失效与隐私

- TTL：时效性问题必须过期。
- 事件失效：文档更新后清理相关缓存。
- 租户隔离：不同用户/权限域不能共享答案。
- PII 脱敏：进入缓存前移除敏感信息。
- 审计：记录命中来源，便于追踪错误答案。

### 4. 成本收益

缓存适合：
- 高频重复问题。
- 客服/文档问答。
- 结构化摘要与固定格式任务。

不适合：
- 需要实时信息。
- 强个性化输出。
- 高风险决策且无法验证缓存答案。

## 代码骨架

```python
def cached_answer(query, context, user_scope):
    key_text = normalize(query) + "\n" + context_fingerprint(context)
    q_emb = embedder.encode(key_text)

    hits = vector_store.search(q_emb, top_k=5, filter={"scope": user_scope})
    for hit in hits:
        if hit.score < sim_threshold:
            break
        if not fresh(hit) or not permission_ok(hit, user_scope):
            continue
        if not intent_compatible(query, hit.query):
            continue
        return hit.answer

    answer = llm.generate(query, context)
    if quality_ok(answer):
        vector_store.upsert(q_emb, {"query": query, "answer": answer,
                                    "scope": user_scope, "ts": now()})
    return answer
```

工程要点：
- 阈值应按业务类别分别标定，而不是全局固定。
- 缓存命中率与错误命中率要同时监控。
- 对温度高的生成任务，缓存输出需要降噪和人工抽检。
- 数据更新频繁时，失效策略比命中率更重要。

## 对比表

| 缓存类型 | 判定方式 | 命中率 | 风险 |
|---|---|---:|---|
| 精确字符串 | hash 完全匹配 | 低 | 几乎无误命中 |
| 归一化文本 | 去空白/大小写 | 中 | 仍难覆盖改写 |
| 语义向量 | embedding 相似 | 高 | 意图相反误命中 |
| 语义 + 规则 | 向量 + 实体校验 | 较高 | 实现复杂 |
| 结果级缓存 | 工具调用结果 | 中 | 时效与权限风险 |

## 面试追问链

- **Q：语义缓存和 RAG 的区别？** → RAG 检索文档供模型生成，语义缓存直接复用历史答案。
- **Q：为什么高相似不等于可复用？** → 否定、数值、实体和上下文变化都可能让答案完全不同。
- **Q：缓存 key 应包含哪些信息？** → query、上下文指纹、模型/prompt 版本、权限域和时效信息。
- **Q：如何防止跨租户泄露？** → 在存储和检索层都按 scope 强制过滤，并对命中结果做权限二次检查。
- **Q：缓存答案错了怎么办？** → 记录命中链路，支持失效、回滚和反馈触发重生成。
- **Q：什么业务最适合语义缓存？** → 高频、答案稳定、可验证、对实时性要求低的问答场景。

## 推荐学习资源

- [GPTCache 项目](https://github.com/zilliztech/GPTCache)
- [Sentence Transformers 文档](https://www.sbert.net/)
- [LlamaIndex 官方文档](https://docs.llamaindex.ai/)
- [OpenAI 生产实践相关文档](https://platform.openai.com/docs/guides/production-best-practices)

## 关联技能点

→ `embedding`、`rerank`、`llm`、`llm-system`、`vllm`、`llm-eval`、`agentops`、`prompt-eng`、`data-pipeline`
