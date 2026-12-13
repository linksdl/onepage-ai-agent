+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Function Calling"
skill_id = "func-call"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Function Calling 函数调用：让大模型输出结构化的工具调用请求（函数名+参数），由应用执行后再把结果回传模型。含工具 schema 设计、auto/none/强制三种模式、完整调用闭环、与 ReAct/Agent 的关系、错误处理与循环终止条件。"
math = false
+++

# Function Calling 函数调用

> **等级**：基础 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`func-call`

## 技能概述

Function Calling（函数调用）是大模型与外部工具之间的结构化接口：应用把一组可用函数（工具）的定义随请求传给模型，模型在判断需要时**不生成普通文本，而是返回一个结构化的调用请求——要调哪个函数、传什么参数**。应用拿到这个请求后真正执行函数，再把结果回传给模型，由模型生成最终回答。

一个必须讲清的关键点：**模型本身并不会执行函数**。它只是"决定调用哪个函数、参数是什么"，真正的执行在应用侧。这是理解 Function Calling 的第一原则。

一句话记住：**模型负责"决定调什么"，应用负责"真的去调"，再把结果喂回去**。

Function Calling 是 AI Agent 的基石——ReAct 里的"行动（Action）"、工具调用循环、多步任务编排，底层都依赖这套机制。

## 工具 Schema：模型如何知道怎么调

函数通过 JSON Schema 描述给模型，一份典型定义包含：

```json
{
  "name": "get_current_weather",
  "description": "获取指定地点的当前天气",
  "parameters": {
    "type": "object",
    "properties": {
      "location": {"type": "string", "description": "城市名，如'北京'"},
      "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
    },
    "required": ["location"]
  }
}
```

- `name`：函数名，模型用它指定调用目标。
- `description`：**最关键**，模型靠它判断"该不该调这个函数"。
- `parameters`：参数的 JSON Schema，含类型、描述、枚举值、`required` 必填项。

`description` 和每个参数的描述会直接传给模型、作为它决策的依据，因此写工具定义时**描述要清晰具体**——这是工具设计的核心。schema 本身也计入 token 用量，工具多时要权衡。

## 三种调用模式

通过一个控制参数可以决定模型是否/如何调用工具：

| 模式 | 行为 |
| --- | --- |
| `auto`（默认） | 模型自行判断是否需要调用函数 |
| `none` | 强制模型不调用任何函数，正常文本回答 |
| 指定函数名 | 强制调用某个特定函数 |

有意思的是强制模式的边界：当强制调用一个与本轮问题无关的函数时，模型仍会返回一个调用请求，但参数是它**编造**的（例如问无关问题却强制查天气，它会凭空填一个城市）。这说明"强制调用"不保证参数合理，工程上要谨慎使用。

## 完整调用闭环

一次完整的函数调用是一个多轮交互，而不只是模型返回一次：

```mermaid
sequenceDiagram
    participant U as 用户
    participant App as 应用
    participant M as 大模型
    participant T as 工具函数
    U->>App: "北京天气怎么样？"
    App->>M: 问题 + 工具定义列表
    M-->>App: function_call{name, arguments}
    App->>T: 用 arguments 真正执行
    T-->>App: 结果（如 22°C 晴）
    App->>M: 结果消息(role=function)
    M-->>App: 最终自然语言回答
    App-->>U: "北京当前 22°C，晴"
```

模型返回的 `function_call` 是一个字典，含 `name`（函数名）和 `arguments`（JSON 字符串形式的参数），应用需要 `json.loads` 解析后再执行。执行结果要以 `role=function`（带上函数名）的消息回传，模型才能把它当作"工具已返回的事实"来生成回答。

```python
# 1) 模型返回调用请求
resp = client.chat.completions.create(model=..., messages=msgs, tools=tools)
call = resp.choices[0].message.tool_calls[0]
args = json.loads(call.function.arguments)

# 2) 应用真正执行函数
result = get_current_weather(**args)

# 3) 把结果回传模型，得到最终回答
msgs.append({"role": "assistant", "tool_calls": [...]})
msgs.append({"role": "tool", "content": str(result), "tool_call_id": call.id})
final = client.chat.completions.create(model=..., messages=msgs)
```

## 与 ReAct / Agent 的关系

Function Calling 提供的是"调用工具"这个原子能力，而 ReAct 把它们编排成推理—行动循环：

- **ReAct**：Thought（推理下一步做什么）→ Action（调用函数）→ Observation（拿到结果）→ 重复，直到得出答案。
- **Agent 循环**：本质就是"模型决策 → 执行工具 → 结果回传"的循环，Function Calling 是其中 Action 的标准化形式。
- **并行调用**：高级用法允许模型一次返回多个工具调用，应用并行执行以提升效率。

相比让模型在纯文本里自由发挥工具调用格式，Function Calling 用结构化输出避免了解析歧义，是现代 Agent 框架（LangChain、LangGraph、LlamaIndex Agents）的默认底座。

## 错误处理与循环终止

这是从 demo 走向生产的关键，面试常追问：

- **参数解析失败**：模型生成的 `arguments` 可能不是合法 JSON，必须 try-catch，失败时把错误信息回传让模型重试，而不是让程序崩溃。
- **工具执行异常**：函数内部报错要转成明确的错误文本回传，便于模型自我修正。
- **循环终止条件**：必须设置最大迭代次数（`max_steps`）防死循环——模型可能反复调用同一工具或陷入"调用→失败→再调用"。
- **防幻觉调用**：模型可能编造不存在的函数或不合理的参数，应用层要校验函数名是否在白名单、参数是否合法。
- **token 预算**：工具定义和每轮回传都消耗 token，长循环要控成本。

## 常见陷阱与面试追问链

- **第一原则**：模型不执行函数，只输出调用请求；执行和回传都在应用侧。
- **追问链**：Function Calling 是什么（结构化调用请求）→ 模型怎么知道怎么调（JSON Schema + description）→ 完整流程（请求→执行→回传→回答）→ 如何变成 Agent（ReAct 循环）→ 生产隐患（解析失败/死循环/幻觉调用）。
- **概念辨析**：`auto/none/强制` 三种模式；强制调用会编造参数；Function Calling 与 ReAct 是"原子能力 vs 编排循环"的关系。
- **schema 设计**：`description` 决定模型决策质量，写得越清晰越好；schema 也占 token。

## 推荐学习资源

- [OpenAI Function Calling 官方文档](https://platform.openai.com/docs/guides/function-calling)
- [ReAct 论文](https://arxiv.org/abs/2210.03629)
- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [LlamaIndex Agents 文档](https://docs.llamaindex.ai/en/stable/module_guides/delegating/)

## 关联技能点

→ `agent-skills`、`tool-routing`、`sandbox`、`a2a`、`struct-out`、`embedding`
