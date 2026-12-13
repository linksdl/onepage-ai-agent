+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "A2A"
skill_id = "a2a"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "A2A 协议：Agent Card 发现与签名、跨 Agent 委托、Task 生命周期（中断等待/主动拒绝）、Message/Artifact 分离、与 MCP 分工，含对比表与面试追问链。"
math = false
+++

# A2A

> **等级**：高阶 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`a2a`

## 技能概述

A2A（Agent2Agent Protocol）是**Agent 之间互相发现、通信、协作**的开放协议，解决"不同厂商/框架的智能体如何对话并互相委托任务"。它把每个 Agent 抽象成一个可发现的服务端点：通过 **Agent Card** 声明能力与身份（含签名防伪造），通过标准化 **Task 生命周期**管理长程异步任务（支持中断等待用户输入、主动拒绝），并区分**Message（对话消息）与 Artifact（产出物）**。它与 MCP 是**互补分工**：MCP 管"Agent 怎么用工具/数据"，A2A 管"Agent 之间怎么协作"。

主线：**Agent Card 发现 → 身份认证 → 任务委托 → 状态生命周期 → 消息与产出物 → 与 MCP 协同**。

```mermaid
flowchart TD
    A[客户端Agent] --> B[发现 Agent Card<br/>.well-known]
    B --> C[验证签名/身份]
    C --> D[发起 Task 委托]
    D --> E[Task 状态机<br/>submitted/working/...]
    E --> F{需要人工/拒绝?}
    F -->|输入等待| G[input-required 中断]
    F -->|拒绝| H[rejected]
    E --> I[Message 对话]
    E --> J[Artifact 产出物]
    I & J --> K[completed 完成]
```

## 核心概念

- **Agent Card**：JSON 元数据，声明 Agent 的名称、描述、端点 URL、支持的能力/技能、认证方式。通常托管在 `/.well-known/agent.json` 供发现。**签名**用于证明 Card 确实来自声明的主体，防止钓鱼/伪造；
- **Task**：A2A 的核心工作单元，有唯一 id 和明确状态机。客户端把任务委托给远端 Agent，可异步推进、查询状态、取消；
- **Message**：任务过程中的对话/指令 interchange，分角色（user/agent）与 Part（文本/结构化数据）；
- **Artifact**：任务产出的**结果物**（文件、结构化结果、多部分内容），与过程消息分离，便于单独存取与引用。

## Task 生命周期（八态）

A2A Task 状态覆盖从创建到终结的完整流程：

| 状态 | 含义 |
| --- | --- |
| submitted | 已提交，等待接收 |
| working | 执行中 |
| input-required | **中断等待**用户输入/授权后才能继续 |
| completed | 成功完成 |
| canceled | 被取消 |
| rejected | **主动拒绝**（Agent 不支持或不愿执行） |
| failed | 执行失败 |
| unknown | 状态未知 |

`input-required` 和 `rejected` 是关键设计：前者让长程任务能停下来等人（而非超时失败），后者让 Agent 明确拒绝越界或不支持的请求，是安全与协作的基础。

## 与 MCP 的分工

| 维度 | A2A | MCP |
| --- | --- | --- |
| 解决什么 | Agent **之间**协作/委托 | Agent **使用工具/数据** |
| 对象 | 对等 Agent（有自主性） | 工具/资源服务（被动能力） |
| 抽象 | Task / Message / Artifact | Tool / Resource / Prompt |
| 发现 | Agent Card | Server capabilities |
| 关系 | 宏观协作协议 | 微观工具调用 |

（MCP 细节见 `mcp`。）二者常组合：Agent 用 MCP 调用本地工具，用 A2A 把子任务委托给另一个 Agent。

## 工程要点

- **远程信任**：验证 Agent Card 签名、最小权限委托、对敏感 Artifact 加密；
- **长程任务**：Task 可能持续很久，`input-required` 要能持久化并恢复，配合事件推送而非轮询；
- **互操作**：同一 Task 在不同实现间流转要严格遵守 schema，Message 与 Artifact 不可混用；
- **与 Agent 框架结合**：A2A 负责协议层，Agent 内部规划/工具调用见 `agent-lowcode`、`tool-use`、`a2a` 之外的编排技能。

## 面试追问链

1. **Q**：A2A 和 MCP 的分工是什么？
   **A**：A2A 解决 Agent 之间的发现与协作（对等实体、任务委托），MCP 解决 Agent 如何调用工具和数据（被动能力）。二者互补而非竞争。
2. **Q**：为什么 Task 要有 `input-required` 状态？
   **A**：长程任务常需要人提供信息或授权才能继续。显式中断等待状态让任务可暂停恢复，而不是超时失败或擅自行动，是人机协作与安全的需要。
3. **Q**：Agent Card 为什么要签名？
   **A**：防止攻击者伪造一个 Agent 的元数据来钓鱼或截获任务。签名证明 Card 来自声称的主体，建立协作前的身份信任。
4. **Q**：Message 和 Artifact 为什么要分离？
   **A**：Message 是过程对话，Artifact 是最终/中间产出物。分离后产出物可独立存储、版本化、引用和复用，而不必淹没在对话流里。

## 推荐学习资源

- [A2A 协议官网](https://google.github.io/A2A/)
- [A2A 规范 GitHub](https://github.com/google/A2A)
- [Model Context Protocol 官方文档](https://modelcontextprotocol.io/)

## 关联技能点

`mcp`（工具协议）、`agent-lowcode`（低代码 Agent）、`tool-use`（工具调用）、`prompt-eng`（提示词工程）、`rl-agent`（RL for Agent）、`tracing`（可观测性）、`eval-protocol`（评测协议）。
