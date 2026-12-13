+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "OpenAPI / JSON-RPC"
skill_id = "openapi"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "OpenAPI 与 JSON-RPC：接口描述协议、schema 驱动的工具生成、代码生成与 API 调试，含规范对比、代码与面试追问链。"
math = false
+++

# openapi

> **等级**：基础 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`openapi`

## 技能概述

接口描述协议让"API 是什么"机器可读：OpenAPI（原 Swagger）描述 REST API 的路径、参数、请求/响应结构；JSON-RPC 是轻量远程过程调用协议。在 Agent 工具调用场景里，schema 驱动的工具生成是关键——把 API 描述自动转成 LLM 可调用的函数定义。

```mermaid
flowchart TD
    A[API 定义 OpenAPI/JSON-RPC] --> B[schema 解析]
    B --> C[代码生成<br/>客户端 SDK]
    B --> D[工具 schema 生成<br/>供 LLM function calling]
    B --> E[API 调试文档<br/>Swagger UI/Postman]
    D --> F[Agent 调用工具]
```

## OpenAPI 核心结构

一份 OpenAPI 文档含：`paths`（端点与 HTTP 方法）、`components/schemas`（数据模型）、`parameters`、`responses`、`security`。用 YAML/JSON 书写，可生成交互式文档（Swagger UI）和客户端代码（openapi-generator）。

## 协议对比

| 协议 | 风格 | 适用 | 特点 |
|---|---|---|---|
| OpenAPI | REST 描述 | Web API、微服务 | 生态成熟、代码生成强 |
| JSON-RPC | RPC 调用 | 轻量服务、链上/内部 | 简单、无状态 |
| gRPC/protobuf | RPC + 二进制 | 高性能内部服务 | 强类型、高效 |
| GraphQL | 查询语言 | 前端灵活取数 | 端点少、查询灵活 |

## schema 驱动的工具生成

Agent 调用外部 API 时，把 OpenAPI 的 operation（路径 + 参数 schema）转成 function calling 的工具定义（name/description/parameters），LLM 就能生成结构化调用。关键是参数描述清晰、类型准确、必填项标注正确——schema 质量直接决定调用成功率。

## 代码：从 OpenAPI 生成工具定义骨架

```python
import yaml
def openapi_to_tools(spec_path):
    spec = yaml.safe_load(open(spec_path))
    tools = []
    for path, methods in spec['paths'].items():
        for method, op in methods.items():
            params = op.get('parameters', [])
            props = {p['name']: {'type': p['schema']['type'],
                                 'description': p.get('description','')}
                     for p in params}
            tools.append({
                'name': op['operationId'],
                'description': op.get('summary',''),
                'parameters': {'type':'object', 'properties':props,
                               'required':[p['name'] for p in params if p.get('required')]}
            })
    return tools
```

## 面试追问链

- **Q：OpenAPI 解决什么问题？** → 让 API 契约机器可读，支持自动生成文档、SDK、测试用例，减少手写与不一致。
- **Q：schema 驱动的工具生成为什么重要？** → 把现成 API 自动转成 LLM 可调用工具，省去人工逐个封装，且 schema 保证参数结构正确。
- **Q：OpenAPI 和 JSON-RPC 区别？** → OpenAPI 描述 REST 资源型 API（HTTP 语义），JSON-RPC 是轻量 RPC 协议（方法调用）；前者适合 Web 服务，后者适合内部轻量调用。
- **Q：工具 schema 质量为什么关键？** → LLM 靠 schema 理解工具怎么用；描述含糊、类型错误会导致参数生成错误、调用失败。
- **Q：API 调试工具怎么配合？** → Postman/ApiFox 等可导入 OpenAPI 直接生成请求集合，便于联调与验证 schema 正确性。

## 推荐学习资源

- [OpenAPI 规范](https://spec.openapis.org/oas/latest.html)
- [Swagger/OpenAPI 官方工具](https://swagger.io/tools/)
- [JSON-RPC 规范](https://www.jsonrpc.org/specification)

## 关联技能点

→ `mcp`、`func-call`、`tool-routing`、`struct-out`

