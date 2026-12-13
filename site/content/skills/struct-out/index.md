+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "结构化输出"
skill_id = "struct-out"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 2
description = "结构化输出：JSON Schema 约束、函数式调用、校验修复与契约演进。"
math = false
+++

# 结构化输出

> **等级**：基础 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`struct-out`

## 技能概述

结构化输出把自然语言模型变成可被调用的组件：模型不再返回一段自由文本，而是返回满足 schema 的 JSON/对象。常见实现有 prompt 约束、function/tool calling、grammar-constrained decoding 和 Pydantic 校验。真正的工程难点不是"生成 JSON"，而是类型安全、缺失字段、枚举漂移、修复重试和 schema 版本兼容。

主线：**定义 schema → 约束生成 → 解析校验 → 失败修复 → 版本兼容**。

```mermaid
flowchart TD
    A[任务输入] --> B[Schema 定义]
    B --> C[模型生成/工具调用]
    C --> D[JSON 解析]
    D --> E{Schema 校验}
    E -->|通过| F[业务处理]
    E -->|失败| G[错误反馈给模型修复]
    G --> C
    F --> H[记录 schema 版本与输出]
```

## 核心机制

### 1. Schema 设计

一个稳定 schema 应包含：
- 明确字段名与类型。
- 必填/可选边界。
- 枚举值与说明。
- 范围约束与最小/最大长度。
- 示例与失败示例。

避免：
- 用自由字符串承载多字段信息。
- 数字字段用中文表示。
- 枚举值频繁变动。
- 嵌套过深导致模型难以遵守。

### 2. 约束方式

| 方式 | 强度 | 成本 | 说明 |
|---|---:|---:|---|
| Prompt 要求 JSON | 低 | 低 | 模型可能违反 |
| Function Calling | 中高 | 中 | 平台原生结构化能力 |
| JSON Schema mode | 高 | 中 | 受限解码保证格式 |
| Pydantic 校验 | 高 | 低 | 运行期验证与修复 |
| 自修复重试 | 中高 | 中 | 把校验错误反馈模型 |

### 3. 校验修复

校验失败时不要直接丢弃，应把具体错误返回：
```python
for attempt in range(3):
    raw = call_model(prompt, schema)
    try:
        return ModelOutput.model_validate_json(raw)
    except ValidationError as e:
        prompt += f"\n上次输出不合法: {e.errors()}"
return fallback_output()
```

### 4. 版本兼容

- schema 增加可选字段：向后兼容。
- 删除/重命名字段：major 版本变更。
- 枚举扩展：消费者必须容忍未知值。
- 每次输出记录 schema_version，便于回放。

## 代码骨架

```python
from pydantic import BaseModel, Field
from typing import Literal

class ExtractResult(BaseModel):
    title: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    priority: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0.0, le=1.0)

result = ExtractResult.model_validate_json(model_response)
```

工程要点：
- Schema 说明要与业务逻辑一致，不能只给字段名。
- 校验失败率应作为线上指标监控。
- 对高风险输出保留原始文本，便于审计。
- 不要让模型自由决定 schema 版本。

## 对比表

| 维度 | 自由文本 | 结构化输出 |
|---|---|---|
| 可解析性 | 低 | 高 |
| 表达力 | 高 | 中 |
| 自动化难度 | 高 | 低 |
| 适合场景 | 创作/解释 | 工具调用/数据抽取 |

## 面试追问链

- **Q：结构化输出为什么重要？** → 让模型输出直接进入程序逻辑，减少脆弱的文本解析。
- **Q：Function Calling 一定合法吗？** → 不一定，仍需运行期校验。
- **Q：schema 越复杂越好吗？** → 不是，嵌套过深会降低模型遵守率。
- **Q：如何处理枚举漂移？** → 固定枚举版本、消费者容错、未知值走 fallback。
- **Q：什么时候用受限解码？** → 严格 API 契约、工具调用和抽取任务。
- **Q：为什么要自修复重试？** → 大多数格式错误可由模型根据校验错误快速修正，不必人工介入。

## 推荐学习资源

- [OpenAI Structured Outputs 文档](https://platform.openai.com/docs/guides/structured-outputs)
- [JSON Schema 官方文档](https://json-schema.org/)
- [Pydantic 官方文档](https://docs.pydantic.dev/)
- [Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)

## 关联技能点

→ `prompt-eng`、`llm`、`agent-framework`、`tool-routing`、`llm-eval`、`embodied-data`

