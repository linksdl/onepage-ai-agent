+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Function Calling"
skill_id = "func-call"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 6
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

<!-- course-full-migration:llm-cookbook:选修-Functions-2 -->
## 吴恩达 LLM 课程 · LangChain 的函数、工具和代理 · 第二章 OpenAI 函数调用 OpenAI Function Calling

### 第二章 OpenAI 函数调用 OpenAI Function Calling

本章主要介绍 OpenAI 的 API 提供的新功能，在最近几个月，OpenAI 对一些新的模型进行了微调，分别是`gpt-3.5-turbo-0613`和`gpt-4-0613`。

假如我们有一个工具函数，在一些特定情况下需要调用，经过微调后，这些模型能够传入新的参数，可以通过这个新的参数来自动判断是否调用工具函数，如果判断需要调用工具函数，会返回这个工具函数和对应的输入参数。

- [一、OpenAI函数新参数](#一openai函数新参数)
  - [1.1 简单例子：得到当前天气](#11-简单例子得到当前天气)  
  - [1.2 新参数：functions](#12-新参数functions) 
  - [1.3 相关提示调用结果](#13-相关提示调用结果)    
  - [1.4 无关提示调用结果](#14-无关提示调用结果)
- [二、Function Call参数模式](#二function-call参数模式)
  - [2.1 自动判断是否调用](#21-自动判断是否调用)    
  - [2.2 强制不调用](#22-强制不调用)    
  - [2.3 强制调用](#23-强制调用)  
- [三、函数调用以及执行函数](#三函数调用以及执行函数)   
- [四、英文版提示](#四英文版提示)

#### 一、OpenAI函数新参数

首先我们直接定义使用`OPENAI_API_KEY`，方便后续去调用OpenAI的API接口，并利用其函数。

```python
import os
import openai

os.environ['OPENAI_API_KEY'] = "YOUR_API_KEY"
openai.api_key = os.environ['OPENAI_API_KEY']
```

##### 1.1 简单例子：得到当前天气

首先我们使用 OpenAI 的使用的第一个例子，定义了一个`get_current_weather`的函数，正常来说，获取当前天气是语言模型本身不能完全做到的事情。因此，我们希望能够将语言模型和这样的函数结合起来，以当前的信息来增强它。

在这个函数，我们固定了返回的值，比如温度固定为 22 摄氏度，但在实际应用中，这可能涉及到调用天气   API 或一些外部知识源。

```python
import json

# 定义一个函数，用于获取给定位置的当前天气
def get_current_weather(location, unit="摄氏度"):
    """获取指定位置的当前天气"""
    # 模拟返回相同的天气情况的示例函数
    # 在实际应用环境中，这可以是天气API
    # 创建一个天气信息的字典
    weather_info = {
        "location": location,  # 天气的位置
        "temperature": "22",  # 温度
        "unit": unit,  # 温度单位，默认为摄氏度
        "forecast": ["晴", "多云"],  # 天气预报
    }
    # 将天气信息转换为JSON格式的字符串并返回
    return json.dumps(weather_info)
```

##### 1.2 新参数：functions

那我们如何将这样的函数传给语言模型呢？OpenAI引入了一个名为`functions`的新参数，通过该参数，我们可以传递一个函数定义列表。由于我们只有一个函数，所以列表中只有一个元素。这是一个JSON对象，具有几个不同的参数。

- name：函数的名称
- description：函数的描述
- parameters：参数对象，里面有一些属性设置
  - type：类型
  - properties：本身是一个对象，传入的是对应的参数的描述。在例子中我们可以看到有两个元素，`location`和`unit`。每个这些元素都有一个类型，即字符串，然后是一个描述。`unit`是一个外部参数的设置，比如这里我们希望它可以是摄氏度或华氏度，所以我们可以在这里定义他的类型和以及枚举参数值。
  - required：必填的参数，比如这里我们需要的参数就是`location`。

在函数定义中，`description`以及在`properties`中的参数非常重要，因为这些将直接传递给语言模型，语言模型将使用这些描述来判断是否使用此函数。

```python
# 定义一个函数
functions = [
    {
        "name": "get_current_weather",
        "description": "获取指定位置的当前天气情况",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "城市和省份，例如：北京，北京市",
                },
                "unit": {"type": "string", "enum": ["摄氏度", "华氏度"]},
            },
            "required": ["location"],
        },
    }
]
```

##### 1.3 相关提示调用结果

接下来我们就可以定义一个有关于天气的问题，如”北京的天气怎么样？“，然后使用 OpenAI 的函数进行调用对话的 API。首先我们得选取较新的模型，如`gpt-3.5-turbo-0613`，然后我们再将上述定义的        function 函数传入，查看最后的响应结果。

从结果上来看，返回的消息的角色是助手，内容为空，而是有一个函数调用参数`function_call`，其中包含两个对象，`name`和`arguments`。`Name`是`get_current_weather`，这与我们传递的函数的名称相同，然后`arguments`是这个 JSON 格式的字典，里面是我们需要的参数。

```python
import openai

# 定义输入消息
messages = [
    {
        "role": "user",
        "content": "北京的天气怎么样?"
    }
]

# 调用OpenAI的ChatCompletion API获取响应
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions # 传入function参数
)

# 打印响应结果
print(response)
```

我们也可以看到响应的参数，比如在这里就是两个参数，分别是`location`和`unit`。

```python
# 打印传入参数
print(response["choices"][0]["message"]["function_call"]["arguments"])
```

如果我们仔细看响应的话，我们会发现内容现在是空的，`function_call`是一个字典，`function_call`中的`arguments`参数本身也是一个 JSON 字典。因此我们可以使用`json.loads`将其加载到 Python 字典中。它返回的参数可以直接传递给我们上述定义的`get_current_weather`函数。

我们会发现，使用 OpenAI 进行函数调用并不直接调用工具函数，我们还是需要去调用工具函数，它只是告诉我们要调用哪个函数，即名称，以及该函数的参数应该是什么。以及由于他并没有去执行函数，所以说，如果我们在使用`json.loads`解码的时候遇到了一些问题，那实际上是模型的问题，所以这一部分可以考虑在写工具函数的时候做一些保护措施，后续也会讨论这一个点。

```python
# 获取response里面的message信息
response_message = response["choices"][0]["message"]

print(response_message)
```

```python
# 打印参数
print(response["choices"][0]["message"]["function_call"]["arguments"])
```

```python
# 将JSON格式的字符串转换为Python对象
args = json.loads(response_message["function_call"]["arguments"])

# 调用get_current_weather函数并传入参数args
get_current_weather(args)
```

##### 1.4 无关提示调用结果

接下来，我们也探讨一下，如果问的问题与函数无关会产生什么样的，也就是与天气无关，会返回什么样的信息呢？从结果上来看，我们可以返回的内容正常并且没有`function_call`参数，也就是在语言模型中判断不使用工具函数。

```python
# 与天气无关提示调用
messages = [
    {
        "role": "user",
        "content": "你好!",
    }
]

response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call="auto",
)

print(response)
```

由于编码问题，我们可以单独打印对应的返回的文本信息

```python
print(response["choices"][0]["message"]["content"])
```

#### 二、Function Call参数模式

`function_call`参数一共有3种模式，我们可以传递其他参数`function_call`以强制模型使用或不使用函数。

1. 默认情况下，它设置为`auto`，也就是模型自行选择。
2. 在第二种模式中，我们可以强制它调用一个函数。如果我们希望始终返回函数
3. 另一种模式是`none`。这会强制语言模型不使用提供的任何函数。

##### 2.1 自动判断是否调用

`auto`模式就是大模型自行选择是否要返回参数，这一部分也是默认的，上述所有的方式都是`auto`的模式

##### 2.2 强制不调用

`none`模式对于这个例子来说并不重要，因为内容`你好`不需要函数调用，所以我们看到它没有被使用。

```python
# 无关提示强制不调用
messages = [
    {
        "role": "user",
        "content": "你好",
    }
]
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call="none", # 传入参数强制不调用
)
print(response)
print(response["choices"][0]["message"]["content"])
```

那如果我们在需要使用工具的函数时候强制不调用（也就是使用第二种模式）会出现什么结果呢？从结果上来看，他依然有正常的`role`和`content`，但是因为我们强制不调用函数，所以他在试图返回正确的参数，但是并不正确。

```python
# 相关提示强制不调用
messages = [
    {
        "role": "user",
        "content": "北京天气怎么样?",
    }
]
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call="none", # 传入参数强制不调用
)
print(response)
print(response["choices"][0]["message"]["content"])
```

##### 2.3 强制调用

`function_call`参数的最后一个模式是强制调用函数，方法也是很简单，只要在参数里面传入这个函数的名字即可。在这一部分，我们指定`name`为`get_current_weather`，这将强制它使用`get_current_weather`函数。如果我们查看结果，我们实际上会看到返回了这个`function_call`对象，其中有`name`为`get_current_weather`的一些参数。

为了好玩，这里面传了一个于天气无关的参数，然后强制他使用`get_current_weather`函数，但我们传入的参数中绝对没有任何信息关于它应该如何调用该函数。所以在这里，他编造了北京，北京市的参数，如果我们再次运行它，它会不断地调用北京市的参数。

我们还可以尝试使用不同的模型函数来调用，不同的参数值，不同的输入消息，但是这里面要注意一个事情，首先，函数本身和描述都会计入传递给OpenAI的令牌使用限制。所以如果我们运行这个，我们可以看到返回的提示令牌是95。如果我们注释掉`functions`和`function_call`，我们可以看到提示令牌减少到15。因为OpenAI模型对令牌有限制，因此，在构造要传递给OpenAI的消息时，现在不仅需要注意消息的长度，还需要注意传递的函数的长度。

```python
# 无关提示强制调用函数
messages = [
    {
        "role": "user",
        "content": "你好!",
    }
]
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call={"name": "get_current_weather"}, # 强制调用函数get_current_weather
)
print(response)
print(response["choices"][0]["message"]["function_call"]["arguments"])
```

#### 三、函数调用以及执行函数

最后，让我们看一下如何将这些函数调用和实际执行函数调用的结果传递回语言模型。这很重要，因为通常我们希望使用语言模型确定要调用的函数，然后运行该函数，但然后将其传递回语言模型以获得最终响应。

我们会经过这样的流程，首先我们问问题得到一个带有`function call`参数的响应，然后我们将这个消息添加到我们的消息列表中。然后我们可以模拟使用语言模型提供的参数调用`get_current_weather`函数，并且保存到一个变量`observation`中。接着我们定义一个新的消息列表，表示刚刚调用函数的结果，这里面有一个重要的点就是`role`等于`function`，也就是告诉语言模型这是调用函数的响应。除此之外，还传递函数的名称`name`以及`content`变量，设为上述计算的`observation`。

如果我们然后使用这个消息列表调用语言模型，我们可以看到语言模型回答的非常好：北京的天气目前是22摄氏度，天气以晴天为主，也有多云的情况。

```python
# 与天气无关提示调用
messages = [
    {
        "role": "user",
        "content": "你好!",
    }
]

response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call="auto",
)

print(response)
```

由于编码问题，我们可以单独答应对应的返回的文本信息

```python
print(response["choices"][0]["message"]["content"])
```

#### 四、英文版提示

**1.1 简单例子：得到当前天气**

```python
import json

# Example dummy function hard coded to return the same weather
# In production, this could be your backend API or an external API
def get_current_weather(location, unit="fahrenheit"):
    """Get the current weather in a given location"""
    weather_info = {
        "location": location,
        "temperature": "72",
        "unit": unit,
        "forecast": ["sunny", "windy"],
    }
    return json.dumps(weather_info)
```

**1.2 定义function函数**

```python
# define a function
functions = [
    {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA",
                },
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    }
]
```

**1.3 相关提示调用结果**

```python
messages = [
    {
        "role": "user",
        "content": "What's the weather like in Boston?"
    }
]

response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions
)

print(response)
```

**1.4 无关提示调用结果**

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]

response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
)
```

**2.1 自动判断是否调用**

自动判断是否调用函数，判断提示是否和函数相关

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call="auto",
)
print(response)
```

**2.2 强制不调用**

无关提示强制不调用，结果正常

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call="none",
)
print(response)
```

**2.3 强制调用**

强制无关问题的调用

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call={"name": "get_current_weather"},
)
print(response)
```

强制有关问题调用，结果和`auto`一样

```python
messages = [
    {
        "role": "user",
        "content": "What's the weather like in Boston!",
    }
]
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo-0613",
    messages=messages,
    functions=functions,
    function_call={"name": "get_current_weather"},
)
print(response)
```

<!-- course-full-migration:llm-cookbook:选修-Functions-4 -->
## 吴恩达 LLM 课程 · LangChain 的函数、工具和代理 · 第四章 在 LangChain 中调用 OpenAI Function Calling

### 第四章 在 LangChain 中调用 OpenAI Function Calling

 - [一、设置OpenAI API Key](#一、设置OpenAI-API-Key)
 - [二、Pydantic语法](#二、Pydantic语法)
     - [2.1 简单创建Python类](#2.1-简单创建Python类)
     - [2.2 使用Pydantic创建类](#2.2-使用Pydantic创建类)
 - [三、 基于Pydantic的OpenAI函数定义](#三、基于Pydantic的OpenAI函数定义)
     - [3.1 构造OpenAI的function](#3.1-构造OpenAI的function)
     - [3.2 通过langchain使用function](#3.2-通过langchain使用function)
     - [3.3 强制使用function](#3.3-强制使用function)
 - [四、使用function](#四、使用function)
     - [4.1 链式使用](#3.1-链式使用)
     - [4.2 使用多个function](#4.2-使用多个function)

### 一、设置OpenAI-API-Key

详细内容见`设置OpenAI_API_KEY.ipynb`文件

### 二、Pydantic语法

Pydantic 是 python 的“数据验证库”。
- 与 python 类型注释一起工作。但是，与静态类型检查不同，它们在运行时被积极地用于数据验证和转换。
- 提供内置方法来序列化/反序列化模型到 JSON ，字典等。
- LangChain 利用 Pydantic 创建 JsONScheme 描述函数。

#### 2.1 简单创建Python类

在标准python中，可以创建一个`User`类，拥有`name`、`age`、`email`三种属性值。直接进行创建，不能对字段类型进行约束，即年龄中可能传入不合规的字符串类型。

```python
from typing import List
from pydantic import BaseModel, Field
```

```python
# 创建User类
class User:
    def __init__(self, name: str, age: int, email: str):
        self.name = name
        self.age = age
        self.email = email
```

```python
# 生成user对象
foo = User(name="Joe",age=32, email="joe@gmail.com")

# 输出foo中 name字段
print(foo.name)
```

```python
# 生成user对象
foo = User(name="Joe",age="bar", email="joe@gmail.com")

# 输出foo中 name字段
# name字段填写的是字符串类型，但能够创建成功并输出
print(foo.age)
```

#### 2.2 使用 Pydantic 创建类

使用 Pydantic 创建类，可以对类的属性值进行格式约束。在创建类的时候会进行格式验证，如果格式不符合要求会报错。

```python
# 使用 Pydantic创建pUser类别，说明age使用int类型
class pUser(BaseModel):
    name: str
    age: int
    email: str
```

```python
# 生成user对象
foo_p = pUser(name="Jane", age=32, email="jane@gmail.com")

# 输出foo中 name字段
print(foo_p.name)
```

```python
# 使用了pydantic，由于age不是int，因此会报错。输出报错内容
try:
    foo_p = pUser(name="Jane", age="bar", email="jane@gmail.com")
except Exception as e:
    print(e)
```

```python
class Class(BaseModel):
    students: List[pUser]
```

```python
obj = Class(
    students=[pUser(name="Jane", age=32, email="jane@gmail.com")]
)
obj
```

### 三、基于Pydantic的OpenAI函数定义

#### 3.1 构造 OpenAI 的 function

我们创建了一个`WeatherSearch`类，它继承自 Pydantic 的 BaseModel 子类.因此`WeatherSearch`类的所有成员都被具备了数据类型校验机制，该类有一个str类型的成员`airport_code`表示机场代码，并有一个描述信息description，用来说明 airport_code 的作用，在 airport_code 的上方也有一段文本描述信息：输入机场代码，获取该机场的天气信息。这段文本信息是对类`WeatherSearch`的说明，意思是通过机场代码可以查询天气情况。

同时，我们使用 langchain 将这个`WeatherSearch`类转换成openai的函数描述对象：

```python
# 定义WeatherSearch
# WeatherSearch的function需要写注释完成函数的description
class WeatherSearch(BaseModel):
    """输入机场代码，获取该机场的天气信息"""
    airport_code: str = Field(description="输入机场代码查询天气")
```

```python
# 导入langchain
from langchain.utils.openai_functions import convert_pydantic_to_openai_function
```

```python
# 转化为openai function calling模式
weather_function = convert_pydantic_to_openai_function(WeatherSearch)
weather_function
```

接下来，使用 langchain 的`convert_pydantic_to_openai_function`方法将 Pydantic 类转换成了 openai 的函数描述对象。需要的注意的是在定义Pydantic类时文本描述信息不可缺少，如缺少文本描述信息会导致转换时出错。

- `WeatherSearch1`，由于我们没有在`WeatherSearch1`中加入对本身的描述信息，导致在转换时报错。
- `WeatherSearch2`加入对本身的描述信息，因此不会报错。

```python
# WeatherSearch1没有写注释，会报错
class WeatherSearch1(BaseModel):
    airport_code: str = Field(description="输入机场代码查询天气")

convert_pydantic_to_openai_function(WeatherSearch1)
```

```python
# 构造WeatherSearch2，不对参数注释
class WeatherSearch2(BaseModel):
    """输入机场代码，获取该机场的天气信息"""
    airport_code: str
```

```python
convert_pydantic_to_openai_function(WeatherSearch2)
```

#### 3.2 通过langchain使用function

为了实现 LLM 对 function 的调用，有一下两种方式

- 在`invoke`中指定 functions
- 执行`invoke`之前使用`bind`方法来绑定函数描述对象

```python
# 导入ChatOpenAI
from langchain.chat_models import ChatOpenAI
```

```python
model = ChatOpenAI()
```

```python
# 在invoke中使用openai function功能
model.invoke("今天旧金山的天气怎么样？", functions=[weather_function])
```

```python
# 直接在构造模型中声明functions，对话时不需要在声明
model_with_function = model.bind(functions=[weather_function])
model_with_function.invoke("今天旧金山的天气怎么样？")
```

#### 3.3 强制使用function

如果想要强制使用 function，需要在`bind`中增加`function_call`参数。

```python
# 强制使用function，在模型构建时声明function_call
model_with_forced_function = model.bind(functions=[weather_function], function_call={"name":"WeatherSearch"})
```

```python
# 基于已经声明的function对话，能够调用function
model_with_forced_function.invoke("旧金山的天气怎么样？")
```

```python
# 输入hi，强制使用function的模型，即使prompt与函数description无关也会命中
model_with_forced_function.invoke("你好!")
```

```python
# 输入hi，未强制使用function的模型，prompt与函数description无关不会命中
model_with_function.invoke("你好!")
```

### 四、使用function

在一般情况下我们会使用 chain 来实现整个问答的流程，接下来我们通过创建 chain 来实现函数调用功能

#### 4.1 链式使用

```python
# 引入需要的环境
from langchain.prompts import ChatPromptTemplate
```

```python
# 使用预定义模版创建聊天代码
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手"),
    ("user", "{input}")
])
```

```python
# 使用prompt + model_with_function 组合
chain = prompt | model_with_function
```

```python
# 创建命中function的问答
chain.invoke({"input": "今天旧金山的天气怎么样？"})
```

```python
# 创建未命中function的问答
chain.invoke({"input": "你好!"})
```

#### 4.2 使用多个function

我们可以传递一组函数，让 LLM 根据问题上下文决定使用哪个函数。

```python
# 创建 ArtistSearch function
class ArtistSearch(BaseModel):
    """调用此命令可以获得特定艺术家的歌曲名称"""
    artist_name: str = Field(description="要查的艺术家的名字")
    n: int = Field(description="number of results")
```

```python
# 组装WeatherSearch和ArtistSearch 函数
functions = [
    convert_pydantic_to_openai_function(WeatherSearch),
    convert_pydantic_to_openai_function(ArtistSearch),
]
```

```python
# 将两个function放入模型
model_with_functions = model.bind(functions=functions)
```

```python
# 命中 WeatherSearch function
model_with_functions.invoke("旧金山的天气怎么样？")
```

```python
# 命中 ArtistSearch function
model_with_functions.invoke("找到泰勒·斯威夫特的三首歌？")
```

```python
# 命中都未命中
model_with_functions.invoke("你好!")
```

### 五、英文版提示

**3.1 构造OpenAI的function**

```python
class WeatherSearch(BaseModel):
    """Call this with an airport code to get the weather at that airport"""
    airport_code: str = Field(description="airport code to get weather for")
```

```python
class WeatherSearch1(BaseModel):
    airport_code: str = Field(description="airport code to get weather for")
```

```python
class WeatherSearch2(BaseModel):
    """Call this with an airport code to get the weather at that airport"""
    airport_code: str
```

**4.1 链式使用**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("user", "{input}")
])
```

**4.2 使用多个function**

```python
class ArtistSearch(BaseModel):
    """Call this to get the names of songs by a particular artist"""
    artist_name: str = Field(description="name of artist to look up")
    n: int = Field(description="number of results")
```

<!-- course-full-migration:llm-cookbook:选修-Functions-设置OpenAI_API_KEY -->
## 吴恩达 LLM 课程 · LangChain 的函数、工具和代理 · 一、设置OpenAI-API-Key

### 一、设置OpenAI-API-Key

登陆 [OpenAI 账户](https://platform.openai.com/account/api-keys) 获取API Key，然后将其设置为环境变量。

- 如果你想要设置为全局环境变量，可以参考[知乎文章](https://zhuanlan.zhihu.com/p/627665725)。
- 如果你想要设置为本地/项目环境变量，在本文件目录下创建`.env`文件, 打开文件输入以下内容。

    <p style="font-family:verdana; font-size:12px;color:green">
    OPENAI_API_KEY="your_api_key" 
    </p>
  
  替换"your_api_key"为你自己的 API Key

```python
# 下载需要的包python-dotenv和openai
# 如果你需要查看安装过程日志，可删除 -q
!pip install -q python-dotenv
!pip install -q openai
```

```python
import os
import openai
from dotenv import load_dotenv, find_dotenv
```

```python
"""
1.find_dotenv()寻找并定位.env文件的路径
2.load_dotenv()读取该.env文件，并将其中的环境变量加载到当前的运行环境中
3.如果你设置的是全局的环境变量，这行代码则没有任何作用
"""
_ = load_dotenv(find_dotenv()) 
openai.api_key = os.environ['OPENAI_API_KEY']
```

## 推荐学习资源

- [OpenAI Function Calling 官方文档](https://platform.openai.com/docs/guides/function-calling)
- [ReAct 论文](https://arxiv.org/abs/2210.03629)
- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [LlamaIndex Agents 文档](https://docs.llamaindex.ai/en/stable/)

## 关联技能点

→ `agent-skills`、`tool-routing`、`sandbox`、`a2a`、`struct-out`、`embedding`

<!-- merge:func-call -->

## 并入：func-call

### 技能概述

Agent 常需同时调用多个独立工具（查天气+查股票+查日历）。串行调用慢，并发调用能显著降延迟，但带来新复杂度：部分失败怎么处理、结果怎么聚合、超时怎么控制、并发度怎么限制避免打爆下游。核心是在加速与可控之间平衡。

```mermaid
flowchart TD
    A[多个独立工具调用] --> B[并发编排器]
    B --> C1[工具1]
    B --> C2[工具2]
    B --> C3[工具3]
    C1 & C2 & C3 --> D{全部成功?}
    D -->|是| E[聚合结果]
    D -->|部分失败| F[失败重试/降级/跳过]
    F --> E
    E --> G[返回 LLM 综合]
```

### 并发模式

| 模式 | 行为 | 适用 |
|---|---|---|
| Promise.all | 全部成功才返回，任一失败即失败 | 强依赖全部结果 |
| allSettled | 返回每个的成功/失败状态 | 允许部分失败 |
| Promise.race | 取最先完成的 | 超时/多源选快 |
| 信号量限流 | 控制并发数 | 保护下游服务 |

### 关键工程点

- **部分失败**：用 allSettled 保留每个状态，失败的单独重试或降级。
- **超时**：每个工具设独立超时，避免慢调用拖垮整体。
- **并发度控制**：用信号量/线程池限制并发数，防止打爆 API 配额。
- **结果聚合**：每个调用带 id，乱序返回也能正确归位。

### 代码：并发调用与部分失败处理

```python
import asyncio
async def call_tool(tool, args, timeout=5):
    try:
        return await asyncio.wait_for(tool.run(args), timeout=timeout)
    except Exception as e:
        return {'error': str(e), 'tool': tool.name}

async def parallel_calls(calls, max_concurrency=5):
    sem = asyncio.Semaphore(max_concurrency)
    async def bounded(c):
        async with sem:
            return await call_tool(c['tool'], c['args'])
    results = await asyncio.gather(*[bounded(c) for c in calls])
    ok = [r for r in results if 'error' not in r]
    failed = [r for r in results if 'error' in r]
    return ok, failed
```

### 面试追问链

- **Q：并发调用为什么难？** → 部分失败、超时不一致、结果乱序、并发度失控打爆下游，都比串行复杂。
- **Q：all 和 allSettled 区别？** → all 任一失败就 reject；allSettled 返回每个成败状态，适合允许部分失败。
- **Q：为什么要限制并发度？** → 无限并发会打爆下游 API 配额/连接数；信号量控制并发数保护系统。
- **Q：结果乱序怎么处理？** → 每个调用带唯一 id，结果按 id 归位，不依赖返回顺序。
- **Q：超时如何设计？** → 每个工具独立超时 + 整体超时，超时后降级或标记失败，避免拖垮延迟。

### 推荐学习资源

- [MDN：Promise.allSettled](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Promise/allSettled)
- [Python asyncio 文档](https://docs.python.org/3/library/asyncio.html)
- [LangChain 并行工具调用](https://python.langchain.com/docs/)

### 关联技能点

→ `tool-routing`、`func-call`、`idempotency`、`mcp`、`agent-framework`
