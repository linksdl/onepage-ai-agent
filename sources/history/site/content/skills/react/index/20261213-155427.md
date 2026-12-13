+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ReAct"
skill_id = "react"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "ReAct：推理-行动交替、轨迹组织、失败恢复、CoT-only 幻觉/Act-only 规划缺失对照、扩展推理与工具调用原生统一，含机制、对比表与面试追问链。"
math = false
+++

# react

> **等级**：基础 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`react`

## 技能概述

ReAct（Reasoning + Acting）让 LLM 交替进行"推理"和"行动"：先思考下一步做什么，调用工具获得观察，再基于观察继续推理，直到完成任务。相比纯 CoT（只推理不行动，易幻觉）和纯 Act（只行动不规划，无策略），ReAct 用外部工具 grounding 推理过程，显著提升任务成功率与可信度。

```mermaid
flowchart TD
    A[任务] --> B[Thought 推理]
    B --> C[Action 调用工具]
    C --> D[Observation 观察结果]
    D --> E{完成?}
    E -->|否| B
    E -->|是| F[最终答案]
```

## 轨迹组织

ReAct 轨迹是 Thought-Action-Observation 的交替序列：
```
Thought: 需要查今天天气
Action: search("今天天气")
Observation: 晴, 25°C
Thought: 已知天气, 可以回答
Answer: 今天晴, 25°C
```
关键是让模型学会"何时推理、何时行动、何时停止"。

## 三种范式对照

| 范式 | 特点 | 问题 |
|---|---|---|
| CoT-only | 只推理不行动 | 易幻觉、无外部信息 |
| Act-only | 只行动不推理 | 缺规划、盲目试错 |
| ReAct | 推理+行动交替 | 兼顾规划与 grounding |

## 失败恢复

ReAct 的强项之一是能从观察中纠错：工具返回错误/意外结果时，模型在下一步 Thought 中反思并调整策略（重试、换工具、换参数）。这需要在 prompt/轨迹中体现失败-反思-重试的模式。

## 扩展推理与工具原生统一

新趋势是把"扩展思考"（extended thinking，如 o1/R1 的长 CoT）与工具调用统一：模型在内部长推理中决定何时调工具，推理与行动不再是简单的外层交替，而是深度融合。

## 代码：ReAct 循环骨架

```python
def react_loop(task, llm, tools, max_steps=10):
    history = [f'Task: {task}']
    for _ in range(max_steps):
        step = llm.generate('\n'.join(history))
        if step.action == 'finish':
            return step.answer
        obs = tools[step.action.name](**step.action.args)
        history.append(f'Thought: {step.thought}')
        history.append(f'Action: {step.action}')
        history.append(f'Observation: {obs}')
    return 'max steps exceeded'
```

## 面试追问链

- **Q：ReAct 相对 CoT 的优势？** → CoT 只内部推理易幻觉；ReAct 通过工具获得真实观察 grounding 推理，更可信、能交互外部世界。
- **Q：为什么 CoT-only 容易幻觉？** → 无外部信息源，模型只能凭参数化知识推理，对事实性问题易编造。
- **Q：Act-only 的问题？** → 没有显式规划与反思，工具调用盲目、难以处理需要多步推理的任务。
- **Q：ReAct 如何实现失败恢复？** → 观察中の错误进入下一轮 Thought，模型反思后调整行动（重试/换工具/改参数）。
- **Q：ReAct 和 planning（计划先行）的区别？** → ReAct 边想边做、适应反馈；planning 先出完整计划再执行（ReWOO）；前者灵活、后者省 token 可并行。

## 推荐学习资源

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [LangChain ReAct Agent 文档](https://python.langchain.com/docs/modules/agents/)
- [Reflexion: 语言反馈强化 ReAct](https://arxiv.org/abs/2303.11366)

## 关联技能点

→ `planning`、`reflection`、`tot`、`func-call`、`tool-routing`、`agent-framework`

