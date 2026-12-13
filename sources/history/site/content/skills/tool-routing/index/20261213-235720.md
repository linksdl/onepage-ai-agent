+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "工具选择与路由"
skill_id = "tool-routing"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 3
description = "工具选择与路由：语义匹配、权限校验、冲突消解、降级与失败重试。"
math = false
+++

# 工具选择与路由

> **等级**：进阶 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`tool-routing`

## 技能概述

工具路由决定 Agent 在众多能力中调用哪一个：搜索、数据库、代码执行、日历、支付、机器人接口等。它不只是"语义相似度最高"，还要考虑权限、成本、可靠性、副作用、当前状态和失败降级。工具越多，路由越容易出错；好的路由层把工具描述、选择策略、校验和 fallback 做成显式系统。

主线：**意图理解 → 候选召回 → 约束过滤 → 排序选择 → 执行校验 → 降级重试**。

```mermaid
flowchart TD
    A[用户请求/任务状态] --> B[工具语义召回]
    B --> C[权限/成本/副作用过滤]
    C --> D[路由排序]
    D --> E{多个候选冲突?}
    E -->|是| F[澄清或多工具编排]
    E -->|否| G[调用工具]
    G --> H[结果校验]
    H --> I{成功?}
    I -->|否| J[fallback / 重试 / 人工]
    I -->|是| K[返回结果]
```

## 核心机制

### 1. 工具描述

工具描述应包含：
- 功能边界与典型用例。
- 参数 schema 与示例。
- 不适用场景。
- 副作用级别：只读/写库/支付/物理执行。
- 权限要求与成本。

只写"search web"会让路由模型在搜索、数据库和内部知识库之间混淆。

### 2. 召回与排序

常用信号：
- embedding 相似度。
- 关键词与标签。
- 历史成功率。
- 当前上下文匹配度。
- 成本与延迟。
- 用户权限。

过滤必须先于排序，避免选出无权或高风险工具。

### 3. 冲突与歧义

- 多个工具都能做：按成功率、时效和副作用选择。
- 用户意图模糊：先澄清，而不是猜测高副作用操作。
- 只读工具足够时，不调用写工具。
- 涉及支付、删除、物理动作必须显式确认。

### 4. 降级

- 主工具超时 → 备用工具或缓存。
- 工具返回低置信 → 换工具交叉验证。
- 工具不可用 → 返回受限答案并说明原因。
- 高风险失败 → 停止并请求人工。

## 代码骨架

```python
def route_tool(query, ctx, registry):
    candidates = registry.recall(query, top_k=10)
    candidates = [t for t in candidates if t.allowed(ctx.user) and t.cost <= ctx.budget]
    scored = rank(candidates, query, ctx)

    if scored[0].side_effect >= SideEffect.HIGH and not ctx.confirmed:
        return AskConfirmation(scored[0])

    result = scored[0].call(build_args(query, ctx))
    if not validate(result):
        return fallback(query, ctx, candidates[1:])
    return result
```

工程要点：
- 记录选择原因与候选分数，便于审计。
- 工具 schema 变更要触发回归测试。
- 不要让模型自行拼接危险命令字符串。
- 权限检查必须在服务端执行。

## 对比表

| 路由策略 | 优点 | 局限 |
|---|---|---|
| 关键词规则 | 可控、可解释 | 覆盖有限 |
| Embedding 召回 | 语义覆盖好 | 易误匹配 |
| LLM 自选 | 灵活 | 不稳定、成本 |
| 混合路由 | 稳健 | 实现复杂 |
| 学习路由 | 可优化成功率 | 需要日志与训练 |

## 面试追问链

- **Q：为什么语义相似不能直接等于工具选择？** → 工具还涉及权限、成本、副作用和当前状态。
- **Q：如何处理多个候选工具？** → 用规则过滤、成功率排序；仍模糊则澄清或编排多工具。
- **Q：高风险工具如何保护？** → 显式用户确认、服务端权限校验和审计日志。
- **Q：工具调用失败如何降级？** → 换备用工具、查缓存、返回受限结果或转人工。
- **Q：工具描述为什么要写"不适用场景"？** → 能显著减少相似工具之间的误路由。
- **Q：路由日志有什么用？** → 分析误选、训练路由模型、回放事故和回归测试。

<!-- course-full-migration:llm-cookbook:选修-Functions-6 -->
## 吴恩达 LLM 课程 · LangChain 的函数、工具和代理 · 工具和路由 Tools and Routing

### 工具和路由 Tools and Routing

 - [一、设置OpenAI API Key](#一、设置OpenAI-API-Key)
 - [二、通过Langchain定义工具](#二、通过Langchain定义工具)
     - [2.1 通过装饰器之间定义Tool](#2.1-通过装饰器之间定义Tool)
     - [2.2 通过pydantic类定义Tool](#2.2-通过pydantic类定义Tool)
     - [2.3 天气查询应用案例](#2.3-天气查询应用案例)
     - [2.4 通过tool定义function](#2.4-通过tool定义function)
     - [2.5 通过API定义function案例](#2.5-通过API定义function案例)
 - [三、 路由](#三、路由)
     - [3.1 Tool转换为Function](#3.1-Tool转换为Function)
     - [3.2 通过route进行tools的选择](#3.2-通过route进行tools的选择)
     - [3.3 输出解析器](#3.3-输出解析器)
 - [四、总结](#四、总结)

### 一、设置OpenAI-API-Key

详细内容见`设置OpenAI_API_KEY.ipynb`文件

### 二、通过Langchain定义工具

#### 2.1-通过装饰器之间定义Tool

```python
# tool装饰器包装了search函数
@tool
def search(query: str) -> str:
    """在网络上查询天气"""
    return "42度"
```

```python
# 搜索工具的函数名
print(search.name)
#搜索工具的功能描述（即函数注释）
print(search.description)
# 搜索工具需要传递的参数
print(search.args)
```

#### 2.2-通过pydantic类定义Tool

```python
# 导入 Pydantic 库中的 BaseModel 类和 Field 函数，它们用于定义数据模型和字段。
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    """
    定义了 SearchInput 类中的一个属性 query，它是一个字符串类型。通过 Field 函数，你为这个字段提供了一些配置
    其中 description 参数用于描述这个字段的用途，即 "Thing to search for"（要搜索的内容）。
    """
    query: str = Field(description="你需要搜索的东西")
```

```python
# 搜索工具类需要传递的参数
search.args
```

```python
# args_schema参数传递SearchInput工具类
@tool(args_schema=SearchInput)
def search_zh(query: str) -> str:
    """在网上查找温度"""
    return "42度"
```

```python
search.args
```

```python
search.run("圣弗朗西斯科")
```

#### 2.3-天气查询应用案例
整体代码逻辑：
1. 使用 Pydantic 定义了输入类OpenMeteoInput，以及输入的两个参数（经度和纬度）的输入格式
2. 定义了一个函数 get_current_temperature，该函数使用 OpenMeteo API 获取给定坐标位置的当前温度。
3. get_current_temperature函数通过发送 HTTP 请求获取 API 响应，然后从响应中提取并计算出当前时间对应的温度。
4. get_current_temperature函数返回一个字符串，其中包含了当前温度的信息。

```python
# 导入所需的库
import requests
from pydantic import BaseModel, Field
import datetime

# 定义输入类（input schema）
class OpenMeteoInput(BaseModel):
    latitude: float = Field(..., description="要获取天气数据的位置的纬度") 
    longitude: float = Field(..., description="要获取天气数据的位置的经度") 

# 使用 @tool 装饰器并指定输入模型
@tool(args_schema=OpenMeteoInput)
def get_current_temperature(latitude: float, longitude: float) -> dict:
    """"获取给定坐标的温度"""
    
    # Open Meteo API 的URL
    BASE_URL = "https://api.open-meteo.com/v1/forecast"
    
    # 请求参数
    params = {
        'latitude': latitude,
        'longitude': longitude,
        'hourly': 'temperature_2m',
        'forecast_days': 1,
    }

    # 发送 API 请求
    response = requests.get(BASE_URL, params=params)
    
    # 检查响应状态码
    if response.status_code == 200:
        # 解析 JSON 响应
        results = response.json()
    else:
        # 处理请求失败的情况
        raise Exception(f"API Request failed with status code: {response.status_code}")

    # 获取当前 UTC 时间
    current_utc_time = datetime.datetime.utcnow()
    
    # 将时间字符串转换为 datetime 对象
    time_list = [datetime.datetime.fromisoformat(time_str.replace('Z', '+00:00')) for time_str in results['hourly']['time']]
    
    # 获取温度列表
    temperature_list = results['hourly']['temperature_2m']
    
    # 找到最接近当前时间的索引
    closest_time_index = min(range(len(time_list)), key=lambda i: abs(time_list[i] - current_utc_time))
    
    # 获取当前温度
    current_temperature = temperature_list[closest_time_index]
    
    # 返回当前温度的字符串形式
    return f'当前的温度是 {current_temperature}°C'
```

```python
# 工具的名字
print(get_current_temperature.name)
# 工具的功能描述
print(get_current_temperature.description)
# 工具的输入参数
print(get_current_temperature.args)
```

#### 2.4-通过tool定义function

```python
# 导入openai的模板
from langchain.tools.render import format_tool_to_openai_function
```

```python
# 将定义好的工具直接传入模板，打印tool的名字、描述和输入参数格式
format_tool_to_openai_function(get_current_temperature)
```

```python
# 调用工具
get_current_temperature({"latitude": 13, "longitude": 14})
```

```python
import wikipedia

# 定义维基百科搜索的tool
@tool
def search_wikipedia(query: str) -> str:
    """打开维基百科搜索并获得页面的摘要"""
    page_titles = wikipedia.search(query)
    summaries = []
    for page_title in page_titles[: 3]: #取前三个页面标题
        try:
            #使用 wikipedia 模块的 page 函数，获取指定标题的维基百科页面对象。
            wiki_page =  wikipedia.page(title=page_title, auto_suggest=False) 
            # 获取页面摘要
            summaries.append(f"页面: {page_title}\n摘要: {wiki_page.summary}")
        except (
            self.wiki_client.exceptions.PageError,
            self.wiki_client.exceptions.DisambiguationError,
        ):
            pass
    if not summaries:
        return "维基百科没有搜索到合适的结果"
    return "\n\n".join(summaries)
```

```python
# 工具的名字
search_wikipedia.name
```

```python
# 工具的描述
search_wikipedia.description
```

```python
# 将工具格式化为 OpenAI 函数
format_tool_to_openai_function(search_wikipedia)
```

```python
# 调用
search_wikipedia({"query": "langchain"})
```

#### 2.5-通过API定义function案例

```python
# openapi_spec_to_openai_fn可以把json格式的API定义转换成openai的function call格式
from langchain.chains.openai_functions.openapi import openapi_spec_to_openai_fn
# OpenAPISpec是标准化的API格式定义
from langchain.utilities.openapi import OpenAPISpec
```

```python
# json格式的API定义
text = """
{
  "openapi": "3.0.0",
  "info": {
    "version": "1.0.0",
    "title": "Swagger Petstore",
    "license": {
      "name": "MIT"
    }
  },
  "servers": [
    {
      "url": "http://petstore.swagger.io/v1"
    }
  ],
  "paths": {
    "/pets": {
      "get": {
        "summary": "List all pets",
        "operationId": "listPets",
        "tags": [
          "pets"
        ],
        "parameters": [
          {
            "name": "limit",
            "in": "query",
            "description": "How many items to return at one time (max 100)",
            "required": false,
            "schema": {
              "type": "integer",
              "maximum": 100,
              "format": "int32"
            }
          }
        ],
        "responses": {
          "200": {
            "description": "A paged array of pets",
            "headers": {
              "x-next": {
                "description": "A link to the next page of responses",
                "schema": {
                  "type": "string"
                }
              }
            },
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Pets"
                }
              }
            }
          },
          "default": {
            "description": "unexpected error",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Error"
                }
              }
            }
          }
        }
      },
      "post": {
        "summary": "Create a pet",
        "operationId": "createPets",
        "tags": [
          "pets"
        ],
        "responses": {
          "201": {
            "description": "Null response"
          },
          "default": {
            "description": "unexpected error",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Error"
                }
              }
            }
          }
        }
      }
    },
    "/pets/{petId}": {
      "get": {
        "summary": "Info for a specific pet",
        "operationId": "showPetById",
        "tags": [
          "pets"
        ],
        "parameters": [
          {
            "name": "petId",
            "in": "path",
            "required": true,
            "description": "The id of the pet to retrieve",
            "schema": {
              "type": "string"
            }
          }
        ],
        "responses": {
          "200": {
            "description": "Expected response to a valid request",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Pet"
                }
              }
            }
          },
          "default": {
            "description": "unexpected error",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Error"
                }
              }
            }
          }
        }
      }
    }
  },
  "components": {
    "schemas": {
      "Pet": {
        "type": "object",
        "required": [
          "id",
          "name"
        ],
        "properties": {
          "id": {
            "type": "integer",
            "format": "int64"
          },
          "name": {
            "type": "string"
          },
          "tag": {
            "type": "string"
          }
        }
      },
      "Pets": {
        "type": "array",
        "maxItems": 100,
        "items": {
          "$ref": "#/components/schemas/Pet"
        }
      },
      "Error": {
        "type": "object",
        "required": [
          "code",
          "message"
        ],
        "properties": {
          "code": {
            "type": "integer",
            "format": "int32"
          },
          "message": {
            "type": "string"
          }
        }
      }
    }
  }
}
"""
```

```python
# 从text中导入API的详细定义
spec = OpenAPISpec.from_text(text)
```

```python
# 转换成openai的fuction call格式
pet_openai_functions, pet_callables = openapi_spec_to_openai_fn(spec)
```

```python
# 查看fuction的定义
pet_openai_functions
```

```python
# 导入模型
from langchain.chat_models import ChatOpenAI
```

```python
# 设置模型温度系数并传入function
model = ChatOpenAI(temperature=0).bind(functions=pet_openai_functions)
```

```python
# 输入query，查看模型调用的function以及返回信息
model.invoke("这三只宠物的名字叫什么？")
```

```python
model.invoke("告诉我id为42的宠物的消息")
```

### 3、 路由

展示一个函数调用的例子，用于在两个候选函数之间做出决策。

#### 3.1-Tool转换为Function

鉴于我们上面提到的工具，让我们将它们格式化为 OpenAI 函数，并展示相同的行为。

```python
# 将工具格式化为 OpenAI 函数
functions = [
    format_tool_to_openai_function(f) for f in [
        search_wikipedia, get_current_temperature
    ]
]
model = ChatOpenAI(temperature=0).bind(functions=functions)
```

```python
# 模型调用
model.invoke("圣佛朗西斯科现在的温度是多少？")
```

```python
# 模型调用
model.invoke("什么是langchain？")
```

```python
# 使用template构造prompt
from langchain.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是个乐于助人的助理"),
    ("user", "{input}"),
])

# 创建处理链，将 prompt和model连接起来
chain = prompt | model
```

```python
# 输入query进行调用
chain.invoke({"input": "圣佛朗西斯科现在的温度是多少？"})
```

```python
# 导入输出解析的包
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
```

```python
# 创建处理链，将 prompt、model 和 OpenAIFunctionsAgentOutputParser 连接起来
chain = prompt | model | OpenAIFunctionsAgentOutputParser()
```

```python
# 调用
result = chain.invoke({"input": "圣佛朗西斯科现在的温度是多少？"})
```

```python
# 打印返回的类型，可以判断是否产生function的调用
type(result)
```

```python
# 查看调用的tool
result.tool
```

```python
# 查看tool的输入，result.message_log可以查看调用结果
result.tool_input
```

```python
# 调用的获取温度的工具
get_current_temperature(result.tool_input)
```

```python
# 继续调用
result = chain.invoke({"input": "你好!"})
```

```python
# 打印返回的类型，可以判断是否产生function的调用
type(result)
```

```python
# 查看返回值
result.return_values
```

#### 3.2-通过route进行tools的选择

```python
"""
route会根据result进行tools的选择：
AgentFinish：表示已经完成，可以输出
AgentActionMessageLog：表示未完成，需要继续进行route调用tools
"""
from langchain.schema.agent import AgentFinish
def route(result):
    if isinstance(result, AgentFinish):
        return result.return_values['output']
    else:
        tools = {
            "search_wikipedia": search_wikipedia, 
            "get_current_temperature": get_current_temperature,
        }
        return tools[result.tool].run(result.tool_input)
```

```python
chain = prompt | model | OpenAIFunctionsAgentOutputParser() | route
```

```python
chain.invoke({"input": "你好！"})
```

```python
result = chain.invoke({"input": "圣弗朗西斯科的天气现在怎么样？"})
result
```

```python
result = chain.invoke({"input": "什么是langchain?"})
result
```

### 四、英文版提示

我们总结一下完整的调用流程：

构造Prompt --> 调用模型 --> 解析模型返回的结果 --> 进行路由选择对应的tool

```python
@tool
def search(query: str) -> str:
    """"Search for weather online"""
    return "42f"
```

```python
# 搜索工具的函数名
print(search.name)
#搜索工具的功能描述（即函数注释）
print(search.description)
# 搜索工具需要传递的参数
print(search.args)
```

```python
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="Thing to search for")
```

```python
search.args
```

```python
search.run("sf")
```

```python
# 导入所需的库
import requests
from pydantic import BaseModel, Field
import datetime

# 定义输入类（input schema）
class OpenMeteoInput(BaseModel):
    latitude: float = Field(..., description="Latitude of the location to fetch weather data for") #要获取天气数据的位置的纬度
    longitude: float = Field(..., description="Longitude of the location to fetch weather data for") #要获取天气数据的位置的经度

# 使用 @tool 装饰器并指定输入模型
@tool(args_schema=OpenMeteoInput)
def get_current_temperature(latitude: float, longitude: float) -> dict:
    """"Fetch current temperature for given coordinates."""
    
    # Open Meteo API 的URL
    BASE_URL = "https://api.open-meteo.com/v1/forecast"
    
    # 请求参数
    params = {
        'latitude': latitude,
        'longitude': longitude,
        'hourly': 'temperature_2m',
        'forecast_days': 1,
    }

    # 发送 API 请求
    response = requests.get(BASE_URL, params=params)
    
    # 检查响应状态码
    if response.status_code == 200:
        # 解析 JSON 响应
        results = response.json()
    else:
        # 处理请求失败的情况
        raise Exception(f"API Request failed with status code: {response.status_code}")

    # 获取当前 UTC 时间
    current_utc_time = datetime.datetime.utcnow()
    
    # 将时间字符串转换为 datetime 对象
    time_list = [datetime.datetime.fromisoformat(time_str.replace('Z', '+00:00')) for time_str in results['hourly']['time']]
    
    # 获取温度列表
    temperature_list = results['hourly']['temperature_2m']
    
    # 找到最接近当前时间的索引
    closest_time_index = min(range(len(time_list)), key=lambda i: abs(time_list[i] - current_utc_time))
    
    # 获取当前温度
    current_temperature = temperature_list[closest_time_index]
    
    # 返回当前温度的字符串形式
    return f'The current temperature is {current_temperature}°C'
```

```python
# 工具的名字
print(get_current_temperature.name)
# 工具的功能描述
print(get_current_temperature.description)
# 工具的输入参数
print(get_current_temperature.args)
```

```python
# 导入openai的模板
from langchain.tools.render import format_tool_to_openai_function

format_tool_to_openai_function(get_current_temperature)
```

```python
get_current_temperature({"latitude": 13, "longitude": 14})
```

```python
import wikipedia

# 定义维基百科搜索的tool
@tool
def search_wikipedia(query: str) -> str:
    """Run Wikipedia search and get page summaries."""
    page_titles = wikipedia.search(query)
    summaries = []
    for page_title in page_titles[: 3]: #取前三个页面标题
        try:
            #使用 wikipedia 模块的 page 函数，获取指定标题的维基百科页面对象。
            wiki_page =  wikipedia.page(title=page_title, auto_suggest=False) 
            # 获取页面摘要
            summaries.append(f"Page: {page_title}\nSummary: {wiki_page.summary}")
        except (
            self.wiki_client.exceptions.PageError,
            self.wiki_client.exceptions.DisambiguationError,
        ):
            pass
    if not summaries:
        return "No good Wikipedia Search Result was found"
    return "\n\n".join(summaries)
```

```python
# 将工具格式化为 OpenAI 函数
format_tool_to_openai_function(search_wikipedia)
```

```python
from langchain.chat_models import ChatOpenAI
# 将工具格式化为 OpenAI 函数
functions = [
    format_tool_to_openai_function(f) for f in [
        search_wikipedia, get_current_temperature
    ]
]
model = ChatOpenAI(temperature=0).bind(functions=functions)
```

```python
# 使用template构造prompt
from langchain.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    ("user", "{input}"),
])

# 创建处理链，将 prompt和model连接起来
chain = prompt | model
```

```python
# 导入输出解析的包
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser

chain = prompt | model | OpenAIFunctionsAgentOutputParser() | route
```

```python
# 调用
result = chain.invoke({"input": "what is the weather in sf right now"})
```

```python
result
```

```python
# 调用并查看结果
chain.invoke({"input": "hi!"})
```

```python
# 调用
result = chain.invoke({"input": "langchain?"})
result
```

```python
# 调用
result = chain.invoke({"input": "What is the weather in san francisco right now?"})
result
```

```python
# 导入tool包
from langchain.agents import tool
```

```python
from langchain.schema.agent import AgentFinish
def route(result):
    if isinstance(result, AgentFinish):
        return result.return_values['output']
    else:
        tools = {
            "search_wikipedia": search_wikipedia, 
            "get_current_temperature": get_current_temperature,
        }
        return tools[result.tool].run(result.tool_input)
```

```python
chain = prompt | model | OpenAIFunctionsAgentOutputParser() | route
```

```python
# 调用并查看结果
chain.invoke({"input": "hi!"})
```

```python
# 调用
result = chain.invoke({"input": "What is langchain?"})
result
```

```python
# 调用
result = chain.invoke({"input": "What is the weather in san francisco right now?"})
result
```

## 推荐学习资源

- [OpenAI Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)
- [LangChain Tools 文档](https://python.langchain.com/docs/concepts/tools/)
- [Model Context Protocol 文档](https://modelcontextprotocol.io/)
- [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)

## 关联技能点

→ `agent-framework`、`agent-skills`、`a2a`、`multi-agent`、`rt-loop`、`llm`

