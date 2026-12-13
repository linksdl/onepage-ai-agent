+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "深度研究 Agent"
skill_id = "deep-research"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "深度研究 Agent：任务分解与反思、多轮检索-阅读-综合、证据溯源与引文、长报告生成、BrowseComp/DeepResearch 复现，含架构、对比表、代码与面试追问链。"
+++

# 深度研究 Agent

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`deep-research`

## 技能概述

深度研究（Deep Research）Agent 把"查资料写报告"这件事自动化：给定一个开放问题，自主拆解子问题、多轮检索网页、阅读与筛选证据、交叉验证、最终生成带引文的长篇研究报告。它区别于普通 RAG——RAG 是一次检索+一次生成，Deep Research 是**长程、多步、带反思的研究循环**，核心挑战是上下文管理、证据溯源和防止幻觉。

```mermaid
flowchart TD
    A[研究问题] --> B[任务分解<br/>生成研究计划]
    B --> C[子问题队列]
    C --> D[检索: 搜索/浏览网页]
    D --> E[阅读与抽取证据]
    E --> F[评估: 充分性/冲突/可信度]
    F -->|不足| C
    F -->|充分| G[综合与写作]
    G --> H[带引文的长报告]
```

## 核心机制

- **任务分解**：把大问题拆成可检索的子问题，形成研究计划（Planning-first，类似 ReWOO）。
- **检索-阅读循环**：每个子问题做搜索、打开网页、抽取关键段落，边读边记证据。
- **反思与补检**：评估当前证据是否充分、来源是否冲突，不足则生成新子问题继续查——这是 Deep Research 与普通 RAG 的本质差别。
- **证据溯源**：每个结论绑定来源 URL/片段，写作时附引文，防止张冠李戴。
- **上下文管理**：长程研究信息量巨大，需要摘要、压缩、结构化笔记，避免上下文溢出与"迷失在中间"。

| 维度 | 普通 RAG | Deep Research Agent |
|---|---|---|
| 检索轮次 | 一次 | 多轮、动态 |
| 任务结构 | 单步问答 | 分解 + 规划 + 反思 |
| 输出 | 短答案 | 长报告 + 引文 |
| 关键能力 | 检索召回 | 证据管理、上下文工程 |

## 代码：研究循环骨架

```python
def deep_research(question, max_rounds=8):
    plan = llm.plan(question)             # 分解成子问题
    evidence = []
    for subq in plan:
        hits = search(subq)               # 检索
        for url in hits[:5]:
            content = browse_and_extract(url)
            evidence.append({'claim': extract_claims(content),
                             'source': url})
        # 反思：证据够不够？要不要补检？
        gap = llm.reflect(question, evidence)
        if gap:
            plan.append(gap)              # 动态补充子问题
    report = llm.write_report(question, evidence, with_citations=True)
    return report
```

## 工程要点

- **引文一致性**：写作时严格按 evidence 的 source 标注，杜绝"引文对不上内容"。
- **来源可信度分级**：优先一手来源（论文、官方文档），给来源打可信度分。
- **冲突处理**：多来源结论矛盾时，显式呈现分歧而非强行统一。
- **成本控制**：检索与 LLM 调用昂贵，设置轮次/预算上限、缓存中间结果。

## 面试追问链

- **Q：Deep Research 和普通 RAG 的区别？** → RAG 单次检索生成短答案；Deep Research 多轮检索、动态反思、产出带引文的长报告。
- **Q：为什么要任务分解？** → 开放问题无法一次检索命中；拆成子问题才能逐个查证、覆盖全面。
- **Q：如何防止长程研究中的幻觉？** → 每条结论绑定证据来源、多源交叉验证、写作时强制引文、反思环节核查充分性。
- **Q：上下文爆炸怎么办？** → 结构化笔记 + 分层摘要 + 相关性筛选，只把关键证据带入写作上下文。
- **Q：如何处理来源冲突？** → 保留分歧、标注可信度与日期、优先一手来源，而不是简单取平均或隐藏矛盾。

## 推荐学习资源

- [OpenAI Deep Research 介绍](https://openai.com/index/introducing-deep-research/)
- [LangGraph：构建有状态的研究 Agent](https://langchain-ai.github.io/langgraph/)
- [BrowseComp 基准](https://openai.com/index/browsecomp/)

## 关联技能点

→ `planning`（任务分解）、`reflection`（反思循环）、`rag`（检索增强）、`multi-agent`（多 Agent 协作）、`ctx-window`（上下文管理）、`tracing`（全链路追踪）、`agent-eval`（Agent 评测）
