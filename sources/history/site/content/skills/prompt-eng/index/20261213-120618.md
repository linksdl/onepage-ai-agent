+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "提示词工程"
skill_id = "prompt-eng"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "提示词工程：结构化提示、few-shot、思维链、角色设定与输出约束，含模式对比表与面试追问链。"
math = false
+++

# 提示词工程

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`prompt-eng`

## 技能概述

提示词工程是**在不更新模型参数的前提下，通过输入设计引导模型产出期望结果**的技术。尽管微调/RAG 能解决很多问题，但提示词仍是成本最低、迭代最快的第一手段。核心要素：清晰的**角色与任务**、充分的**上下文**、示例（**few-shot**）、**思维链**（让模型先推理再作答）、以及**输出格式约束**（JSON schema 等）。随着模型能力增强，"提示词工程"正从"措辞技巧"转向"上下文工程"——把正确的信息在正确的时间放进有限的上下文窗口。

主线：**任务拆解 → 结构化提示 → few-shot 示例 → 思维链推理 → 输出约束与验证**。

```mermaid
flowchart TD
    A[任务需求] --> B[角色 + 目标 + 约束]
    B --> C[上下文/知识注入<br/>RAG]
    C --> D[few-shot 示例]
    D --> E[思维链<br/>step-by-step]
    E --> F[输出格式约束<br/>JSON/schema]
    F --> G[自检/校验/重试]
    G -->|不合格| B
    G -->|通过| H[结果]
```

## 结构化提示的要素

一个好的提示通常包含：

- **角色（Persona）**：设定专家身份，激活相关知识与语气；
- **任务（Task）**：明确、具体的指令，避免歧义，说明"做什么、不做什么"；
- **上下文（Context）**：背景信息、输入数据、边界条件（可来自 RAG）；
- **示例（Examples）**：few-shot 演示输入输出模式；
- **格式（Format）**：期望的输出结构（JSON、表格、Markdown）；
- **约束（Constraints）**：长度、风格、禁止事项。

模板示例：

```
你是一位资深的{角色}。任务：{明确目标}。
背景：{上下文}。
请按以下步骤思考：{思维链引导}。
参考示例：
  输入：{...} → 输出：{...}
仅输出符合以下 JSON schema 的结果：{schema}。
```

## 关键模式对比

| 模式 | 做法 | 适用场景 | 代价 |
| --- | --- | --- | --- |
| Zero-shot | 直接下指令 | 简单、模型熟悉的task | 复杂任务不稳定 |
| Few-shot | 给 2~5 个示例 | 格式/风格、分类边界 | 占上下文 token |
| Chain-of-Thought | "一步步思考" | 数学、多步推理 | 输出更长、更慢 |
| Self-consistency | 多次采样投票 | 高难推理 | 成本 ×N |
| ReAct | 思考-行动-观察循环 | 需要工具调用（见 `rl-agent`、`agent-lowcode`） | 流程复杂 |
| 角色扮演 | 设定专家身份 | 语气/专业深度控制 | 效果因模型而异 |

## 思维链与进阶技巧

- **CoT**：让模型显式写出推理步骤，显著提高多步推理准确率；"Let's think step by step" 是经典触发；
- **Self-consistency**：采样多条推理路径取多数答案，降低单次随机性；
- **ReAct**：交替"推理 + 调用工具 + 观察结果"，是 Agent 的基础模式；
- **提示链（Prompt Chaining）**：把复杂任务拆成多步，每步输出作为下一步输入，便于调试与中间校验；
- **输出约束**：用 JSON mode / function calling / grammar 约束（如 Outlines、Guidance）保证结构化输出可解析；
- **防注入**：系统提示与用户输入分离，对工具调用做权限控制，警惕 prompt injection（见 `eval-protocol` 的安全讨论）。

## 上下文工程与局限

- **上下文窗口有限**：长文档要分块检索（RAG），把最相关片段放进提示，而非全塞进去；
- **lost in the middle**：模型对上下文中间部分Attention 较弱，重要信息放开头/结尾；
- **不要迷信提示词**：事实性错误靠 RAG/工具解决，能力边界靠微调/训练解决；提示词主要解决"表达与格式"；
- **评估驱动**：提示词改动要做 A/B 评测（见 `eval-protocol`），用固定测试集验证是否真的变好，避免"感觉变好了"。

## 面试追问链

1. **Q**：few-shot 的示例数量怎么定？
   **A**：通常 2~5 个即可，过多占用上下文且收益递减；关键是示例要覆盖典型和边界情况、格式一致，且不能与测试样本泄漏。
2. **Q**：思维链为什么有效？
   **A**：把一步到位的答案拆成可验证的中间步骤，让模型把计算分布到更多 token 上，降低跳步错误；对多步推理/数学题提升明显。
3. **Q**：如何保证模型输出能被程序解析的 JSON？
   **A**：用 JSON mode / function calling / 受约束解码（grammar/JSON schema），并在提示中给出 schema 与示例；再对输出做校验，失败则重试或修复。
4. **Q**：提示词工程能不能替代微调？
   **A**：不能。提示词擅长表达任务、格式和少量上下文，但无法注入大量新知识或改变模型固有能力；需要稳定领域适配时用 RAG 或微调。
5. **Q**：什么是 prompt injection，如何防范？
   **A**：用户在输入中嵌入恶意指令覆盖系统意图。防范：系统/用户提示隔离、最小权限工具、对工具调用二次确认、输入输出过滤。

## 推荐学习资源

- [Prompt Engineering Guide](https://www.promptingguide.ai/)
- [OpenAI Prompt Engineering 指南](https://platform.openai.com/docs/guides/prompt-engineering)
- [Anthropic Prompt Engineering](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview)
- [Chain-of-Thought 论文 (arXiv:2201.11903)](https://arxiv.org/abs/2201.11903)

## 关联技能点

`rl-agent`（RL for Agent）、`agent-lowcode`（低代码 Agent）、`llm-system`（推理系统）、`eval-protocol`（评测协议）、`vlm`（视觉语言模型）、`tool-use`（工具调用）。
