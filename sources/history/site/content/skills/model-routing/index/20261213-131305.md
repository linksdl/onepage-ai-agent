+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型分级路由"
skill_id = "model-routing"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "模型分级路由：按任务难度选模型、降级链路与成本控制、级联推理、Bridge 跨厂商适配层（协议转换/上下文序列化/故障切换），含架构、对比表、代码与面试追问链。"
+++

# 模型分级路由

> **等级**：高阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`model-routing`

## 技能概述

大模型应用的成本与延迟压力，催生了"分级路由"：不是所有请求都用最大的模型，而是按任务难度动态选择——简单问题走小模型/缓存，复杂问题才升级到大模型。同时要处理多厂商模型的接入（Bridge 适配层）、故障降级链路与预算控制。核心是**在质量、成本、延迟之间做动态权衡**。

```mermaid
flowchart TD
    A[用户请求] --> B[语义缓存<br/>命中直接返回]
    B -->|未命中| C[难度评估/分类器]
    C -->|简单| D[小模型 / 快速路径]
    C -->|中等| E[中模型]
    C -->|复杂| F[大模型 / 深度推理]
    D & E & F --> G{质量达标?}
    G -->|否| F
    G -->|是| H[返回结果]
    I[Bridge 适配层: 协议转换/故障切换] --> D & E & F
```

## 路由策略

| 策略 | 依据 | 适用 |
|---|---|---|
| 规则路由 | 任务类型/长度/关键词 | 简单可控 |
| 分类器路由 | 训练一个小模型预测难度 | 大规模、自适应 |
| 级联推理（Cascade） | 先用小模型，置信度低再升级 | 成本敏感 |
| 语义缓存 | 相似问题复用历史答案 | 高频重复问题 |

**级联推理**的关键：设一个置信度阈值，小模型置信度高就直接返回，低则把请求转给大模型。阈值决定成本-质量的平衡点。

## Bridge 跨厂商适配层

不同厂商模型 API 协议、上下文格式、工具调用语义都不同。Bridge 层统一：
- **协议转换**：把内部统一请求格式转成各厂商 API 格式。
- **上下文序列化**：不同模型的消息模板/token 预算差异适配。
- **故障切换**：某厂商限流/宕机时自动切到备用模型（failover）。
- **成本控制**：按 token 计价、预算上限、配额管理。

## 代码：级联路由骨架

```python
def cascade_route(query, cache, small, large, conf_threshold=0.8, budget=1.0):
    # 1. 语义缓存
    hit = cache.lookup(query, sim_threshold=0.95)
    if hit:
        return hit, 'cache'

    # 2. 小模型先答
    ans_small, conf = small.answer_with_confidence(query)
    if conf >= conf_threshold:
        return ans_small, 'small'

    # 3. 升级大模型（检查预算）
    if budget <= 0:
        return ans_small, 'small-budget-exceeded'
    ans_large = large.answer(query)
    cache.store(query, ans_large)
    return ans_large, 'large'
```

## 面试追问链

- **Q：为什么要模型分级路由？** → 大模型贵且慢，简单任务用大模型浪费；按难度分级能在可接受质量下大幅降成本、降延迟。
- **Q：级联推理的阈值怎么定？** → 用验证集标定：阈值高则更多请求升级到大模型（质量高、成本高），阈值低则相反；按业务 SLA 选平衡点。
- **Q：语义缓存的风险？** → 相似问题答案未必适用（细节不同），需相似度阈值保守、答案带来源、敏感问题不走缓存。
- **Q：Bridge 适配层解决什么？** → 屏蔽多厂商 API 差异，让上层业务与具体模型解耦，并能做故障切换与统一成本控制。
- **Q：故障切换要注意什么？** → 保证幂等与状态一致、避免级联重试风暴、切换后上下文格式正确、对不同模型的输出做统一后处理。

## 推荐学习资源

- [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)
- [FrugalGPT: How to Use Large Language Models While Reducing Cost](https://arxiv.org/abs/2305.05176)
- [LiteLLM 统一 API 网关](https://docs.litellm.ai/)

## 关联技能点

→ `semantic-cache`（语义缓存）、`llm-eval`（评测）、`observability`（可观测性）、`tracing`（全链路追踪）、`vllm`（推理服务）、`think-budget`（思考预算）、`cost-ctrl`（成本控制）
