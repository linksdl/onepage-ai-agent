+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Agent Skills"
skill_id = "agent-skills"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Agent Skills：SKILL.md 规范、渐进式披露、打包分发、Prompt/Tool/Skill/Subagent 四层边界、自由度分级与三级发现优先级，含对比表与面试追问链。"
math = false
+++

# Agent Skills

> **等级**：进阶 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`agent-skills`

## 技能概述

Agent Skills 是一种把**领域知识/工作流程打包成可复用能力单元**的机制：每个 Skill 是一个含 `SKILL.md` 的目录，描述"何时用、怎么用"，并可附带脚本、模板、资源。核心设计是**渐进式披露**（先只加载简短描述，按需再读正文/资源），避免把所有知识塞进上下文。要理清 **Prompt / Tool / Skill / Subagent 四层边界**：它们共同构成 Agent 的能力栈但粒度与用途不同。Skill 的**自由度分级**（启发式/参数化/确定性）指导"给模型多大自主空间"，**三级发现优先级**决定多个 Skill 匹配时如何选。

主线：**能力分层 → SKILL.md 规范 → 渐进式披露 → 自由度分级 → 发现与分发**。

```mermaid
flowchart TD
    A[Prompt 指令层] --> B[Tool 原子工具]
    B --> C[Skill 打包能力<br/>SKILL.md+资源]
    C --> D[Subagent 独立执行体]
    C --> E[渐进披露<br/>元数据→正文→资源]
    E --> F{自由度}
    F -->|启发式| G[模型自由发挥]
    F -->|参数化| H[给定流程调参]
    F -->|确定性| I[固定脚本]
    C --> J[三级发现优先级]
    J --> K[打包分发]
```

## 四层能力边界

| 层 | 定位 | 粒度 | 谁控制流程 |
| --- | --- | --- | --- |
| Prompt | 指令与上下文 | 一句话~长文 | 模型解读 |
| Tool | 原子操作（读文件/调API） | 单次调用 | 代码定义 |
| Skill | 打包的知识+流程+资源 | 一个能力单元 | 半结构化指导 |
| Subagent | 独立上下文的执行体 | 完整任务 | 自主规划 |

- **Tool  vs Skill**：Tool 是无状态的原子动作，Skill 是有状态的"怎么做一件事"的方法论 + 工具组合；
- **Skill vs Subagent**：Skill 被主 Agent 加载进上下文执行，Subagent 是独立上下文、可长程自治（见 `agent-framework`）。

## SKILL.md 规范与渐进式披露

一个 Skill 目录通常包含：

- `SKILL.md`：必需，含元数据（名称、描述）与正文（使用说明、步骤、示例）；
- 可选的 `scripts/`（可执行脚本）、`references/`（参考文档）、`assets/`（模板/资源）。

**渐进式披露**（progressive disclosure）分三级加载：

1. **元数据层**：只把名称+一句描述放进系统提示，成本极低——让模型"知道有这个能力"；
2. **正文层**：当任务匹配时，才读 `SKILL.md` 正文；
3. **资源层**：正文引用到的脚本/参考文档，按需再加载。

好处：上下文里始终只放"当前需要"的信息，支持装很多 Skill 而不爆炸（这与 `prompt-eng` 的上下文工程、`agent-handoff` 的上下文压缩同理）。

## 自由度分级

写 Skill 时按任务的确定性给模型不同程度的自由度：

| 级别 | 说明 | 适用 |
| --- | --- | --- |
| 启发式 | 给目标和原则，模型自行决定步骤 | 开放性、多解任务（如"优化这段设计"） |
| 参数化 | 给定流程/脚本，模型只需填参数 | 有固定套路，输入可变 |
| 确定性 | 固定脚本直接跑，模型只决定何时触发 | 精确、不容错的任务（如数据格式转换） |

**原则**：越确定越用脚本（稳定、省 token），越开放越给启发式（发挥模型能力）。这本质是在可靠性与灵活性间权衡（见 `agent-product`）。

## 三级发现优先级

当多个 Skill 都可能匹配一个任务时，需要明确的优先级：通常 **用户显式指定 > 任务描述高度匹配 > 通用默认**。发现机制依赖 `SKILL.md` 里清晰、特异的描述——描述写得越准确，路由越可靠。工程上可用检索式匹配（把 Skill 描述做 embedding，按相似度召回）。

## 打包与分发

- Skill 作为目录可版本化、打包、分发（类似插件），便于团队复用；
- 打包时带上依赖说明与示例，注意脚本安全（可执行代码要审查，见 `agent-safety`）；
- 与 MCP（工具协议，见 `mcp`）、A2A（协作协议，见 `a2a`）互补：Skill 管"能力方法论"，MCP 管"工具接入"，A2A 管"Agent 协作"。

## 面试追问链

1. **Q**：什么是渐进式披露，为什么重要？
   **A**：先只加载 Skill 的简短元数据，任务匹配时才读正文和按需读资源。这样上下文只放当前所需信息，能装载大量 Skill 而不撑爆上下文，也降低干扰。
2. **Q**：Skill 和 Tool 的区别？
   **A**：Tool 是无状态原子动作（读文件、调 API），由代码定义；Skill 是打包的知识+流程+资源，指导"如何完成一类任务"，通常组合多个工具，半结构化。
3. **Q**：自由度分级怎么指导写 Skill？
   **A**：确定性高的任务用固定脚本（稳定省 token），开放多解的任务给启发式原则（发挥模型），中间用参数化流程。越确定越脚本化，越开放越给自主空间。
4. **Q**：为什么要明确 Skill 的发现优先级？
   **A**：多个 Skill 可能同时匹配一个任务，若无明确优先级（用户指定 > 高度匹配 > 默认）会路由混乱。清晰特异的描述和优先级是可靠发现的关键。

## 推荐学习资源

- [Anthropic Agent Skills 文档](https://docs.anthropic.com/en/docs/agents-and-tools/agent-skills/overview)
- [Agent Skills 规范](https://agentskills.io/)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)
- [Model Context Protocol 官方文档](https://modelcontextprotocol.io/)

## 关联技能点

`mcp`（工具协议）、`a2a`（协作协议）、`agent-framework`（Agent 框架工程）、`prompt-eng`（提示词工程）、`tool-use`（工具调用）、`agent-safety`（Agent 安全）、`agent-product`（Agent 产品架构）。
