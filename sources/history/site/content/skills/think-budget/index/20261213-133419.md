+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "推理预算控制"
skill_id = "think-budget"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "推理预算控制：思考 token 分配、成本-质量权衡、分级思考与动态路由。"
math = false
+++

# 推理预算控制

> **等级**：高阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`think-budget`

## 技能概述

推理模型的测试时计算不再是固定成本：同一任务可以选择快速回答、短链思考、长链思考或多路径搜索。推理预算控制就是在延迟、token 成本和质量之间做动态取舍。简单任务用高预算会浪费钱，复杂任务用低预算会失败；系统化做法是任务难度预估、分级思考、预算感知路由和质量回归。

主线：**难度估计 → 预算分配 → 推理执行 → 质量验证 → 预算校准**。

```mermaid
flowchart TD
    A[用户请求] --> B[难度/风险估计]
    B --> C{预算等级}
    C -->|低| D[直接回答/短 CoT]
    C -->|中| E[标准 CoT]
    C -->|高| F[长 CoT / 多路径 / 工具]
    D --> G[质量验证]
    E --> G
    F --> G
    G --> H{达标?}
    H -->|否| I[升级预算重试]
    H -->|是| J[返回]
    I --> C
```

## 核心机制

### 1. 预算维度

- 最大思考 token 数。
- 最大工具调用次数。
- 最大搜索/采样路径数。
- 最大延迟与费用。
- 允许的模型档位。

预算不只是 prompt 中的"少想一点"，而是系统层的硬约束与路由策略。

### 2. 分级思考

常见三档：
- **Fast**：小模型/短答案，适合闲聊、简单改写、格式转换。
- **Standard**：标准 CoT，适合一般问答与代码修改。
- **Deep**：长 CoT、多路径、外部工具，适合数学证明、复杂调试和规划。

难估任务可先跑轻量估算器，或根据历史同类任务成功率动态选择。

### 3. 动态升级

失败信号包括：
- 输出明显不确定。
- 自检发现矛盾。
- verifier 不通过。
- 工具调用失败。
- 用户追问或否定。

升级路径应保留已获得上下文，避免从头重来。

### 4. 质量与成本监控

必须同时记录：
- 每档预算的任务占比。
- 成功率、返工率和用户满意度。
- 平均/分位 token 与延迟。
- 升级率与升级后收益。

如果高预算没有显著提升，说明路由或推理训练有问题。

## 代码骨架

```python
def answer_with_budget(query, router, models, verifier):
    level = router.predict(query)
    max_tokens = BUDGET[level]

    for attempt in range(MAX_UPGRADES + 1):
        out = models[level].generate(query, max_reasoning_tokens=max_tokens)
        if verifier.accept(query, out):
            return out, level
        level = upgrade(level)
        max_tokens = BUDGET[level]
    return out, level
```

工程要点：
- 低档模型输出也要记录，便于路由模型训练。
- 预算升级要有上限，避免无限烧钱。
- 高风险任务应设置最低思考档位。
- 长思考内容不一定要全部展示给用户，可展示摘要与关键依据。

## 对比表

| 策略 | 成本 | 质量 | 适用 |
|---|---:|---:|---|
| 固定低预算 | 低 | 波动大 | 高频简单任务 |
| 固定高预算 | 高 | 稳定 | 离线高质量生成 |
| 规则路由 | 低中 | 中 | 场景清晰 |
| 学习路由 | 中 | 高 | 大规模混合流量 |
| 验证升级 | 中高 | 高 | 可验证任务 |

## 面试追问链

- **Q：为什么推理预算需要动态控制？** → 任务难度差异大，统一预算会在简单任务上浪费、复杂任务上失败。
- **Q：prompt 说"少想一点"可靠吗？** → 不可靠，只能作为软约束，系统层要设置 token 和工具预算。
- **Q：如何判断是否需要升级预算？** → 用 verifier、自检矛盾、低置信度或用户反馈。
- **Q：高预算一定提升质量吗？** → 不一定，若模型不会有效利用长链，只会增加重复和延迟。
- **Q：路由模型如何训练？** → 用历史任务的成功率、成本和难度标签做监督或强化学习。
- **Q：如何防止预算控制降低安全性？** → 对高风险任务设最低档位和安全规则，不允许被成本路由绕过。

## 推荐学习资源

- [Chain-of-Thought Prompting (arXiv:2201.11903)](https://arxiv.org/abs/2201.11903)
- [Tree of Thoughts (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601)
- [vLLM 官方文档](https://docs.vllm.ai/)
- [Latency-aware LLM Serving 相关研究](https://arxiv.org/abs/2309.07402)

## 关联技能点

→ `reasoning-train`、`prompt-eng`、`llm-system`、`llm-eval`、`agent-eval`、`vllm`、`spec-decode`、`fast-token`、`cost-ctrl`
