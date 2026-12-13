+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "低代码 Agent 平台"
skill_id = "agent-lowcode"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 2
description = "低代码 Agent 平台：Dify/Coze/n8n 可视化编排、工作流与工具调用、RAG 知识库接入、多 Agent 协作与发布集成，含对比表与面试追问链。"
math = false
+++

# 低代码 Agent 平台

> **等级**：进阶 ｜ **子领域**：Agent 工具链 ｜ **技能 ID**：`agent-lowcode`

## 技能概述

低代码 Agent 平台把"大模型 + 提示词 + 工具调用 + 知识库 + 流程控制"封装成可视化拖拽界面，让不懂代码的人也能搭建 AI 应用。代表产品：**Dify**（开源，兼具 LLMOps）、**Coze/扣子**（字节，插件生态丰富）、**n8n**（通用工作流自动化，节点式）。它们本质是**编排层**——把模型能力组织成可复用的工作流与 Agent。

主线：**核心概念（工作流 vs Agent）→ 平台能力对比 → RAG/工具/多Agent → 发布集成 → 与手写框架的取舍**。

```mermaid
flowchart TD
    A[低代码 Agent 平台] --> B[工作流 Workflow<br/>固定 DAG 步骤]
    A --> C[Agent 模式<br/>模型自主规划+工具]
    B & C --> D[能力组件]
    D --> D1[LLM 节点<br/>提示词编排]
    D --> D2[工具/插件<br/>API 调用]
    D --> D3[RAG 知识库<br/>检索增强]
    D --> D4[记忆/变量]
    D --> E[触发器<br/>Webhook/定时/对话]
    E --> F[发布<br/>API/Web App/IM 机器人]
```

## 工作流 vs Agent 模式

两种范式要分清：
- **工作流（Workflow）**：预定义的固定 DAG，节点按顺序/条件执行，路径确定、可控、可复现，适合流程稳定的任务（如"上传文档→抽取→分类→入库→回复"）。
- **Agent 模式**：给模型目标 + 一组工具，让它自主决定调用顺序、多轮推理（ReAct/Function Calling），灵活但不确定、成本与延迟更高，适合开放任务。

实际产品常两者混合：主流程用工作流保证骨架，个别节点内嵌 Agent 处理开放子任务（见 `func-call`/`cot`）。

## 平台能力对比

| 平台 | 定位 | 开源 | 强项 | 适合 |
| --- | --- | --- | --- | --- |
| Dify | LLMOps + 应用编排 | 是 | 私有化部署、RAG/Agent/工作流齐全、API 化 | 企业自建 AI 应用 |
| Coze/扣子 | 对话式 Bot + 插件 | 否 | 插件商店、多平台发布（飞书/微信）、上手快 | 快速搭建聊天 Bot |
| n8n | 通用工作流自动化 | 是 | 400+ 集成节点、连接各种 SaaS/数据库 | 自动化流水线/系统集成 |

搭建要点：**提示词规范化**（系统提示 + 变量插值 + 输出格式约束）、**知识库配置**（切分策略/相似度阈值/top-k，见 `rag`）、**工具描述清晰**（Function Calling 靠 description 选工具）、**错误兜底**（超时/重试/降级节点）。

## RAG 与工具接入

低代码平台的 RAG 通常内置：上传文档→自动切分→向量化入库→检索拼进提示词。关键是**切分粒度、embedding 模型、top-k 与重排**——这些直接决定回答质量（详见 `rag`/`embedding`）。工具接入走两种形式：平台内置插件（Coze 商店）或自定义 HTTP 工具（Dify 的 OpenAPI Schema），本质都是把外部 API 包装成 Function Calling 可调用的函数。

多 Agent 协作：把复杂任务拆给多个角色节点（规划者/执行者/审查者），通过变量与消息传递协作，类似 MetaGPT/AutoGen 的可视化版本（见 `multi-agent`/`agent-memory`）。

## 发布与集成

搭好的应用通常可发布为：**API 服务**（供业务系统调用）、**Web App**（分享链接）、**IM 机器人**（飞书/钉钉/微信）。工程关注点：鉴权（API Key）、并发与限流、日志与可观测（见 `observability`）、版本管理与回滚（LLMOps）。私有化部署（Dify/n8n 自托管）要保证数据不出域，适合合规场景。

## 面试追问链

- **Q：工作流和 Agent 模式区别？** → 工作流路径固定可控可复现；Agent 自主规划灵活但不确定，成本/延迟高。
- **Q：低代码平台的本质是什么？** → 编排层——把模型/提示词/工具/知识库组织成工作流或 Agent，降低搭建门槛。
- **Q：Dify 和 Coze 怎么选？** → Dify 开源可私有化、偏 LLMOps；Coze 插件生态与多平台发布强、上手快。
- **Q：RAG 效果差怎么排查？** → 看切分粒度、embedding 匹配度、top-k 与重排、提示词模板、知识库是否命中（见 `rag`）。
- **Q：工具调用为什么失败？** → 工具 description 不清、参数 schema 不明确、模型没学会调用，需优化描述与 few-shot。
- **Q：低代码 vs 手写 LangGraph/代码框架？** → 低代码快、易上手，适合标准场景；手写框架灵活可控，适合复杂定制与深度优化。
- **Q：多 Agent 协作有什么坑？** → 角色职责重叠、消息循环、成本失控、错误累积，需明确边界与终止条件。
- **Q：私有化部署要注意什么？** → 数据合规不出域、模型/向量库本地化、资源与并发规划、版本与权限管理。

## 推荐学习资源

- [Dify 官方文档](https://docs.dify.ai/)
- [Coze 官方文档](https://www.coze.cn/open/docs)
- [n8n 官方文档](https://docs.n8n.io/)
- [LangGraph 文档（手写框架对照）](https://langchain-ai.github.io/langgraph/)

## 关联技能点

→ `func-call`、`rag`、`multi-agent`、`observability`、`prompt-eng`、`mcp`

