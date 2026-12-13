+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ReAct"
skill_id = "react"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 4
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

<!-- course-full-migration:llm-cookbook:必修三-7 -->
## 吴恩达 LLM 课程 · 使用 LangChain 开发 LLM 应用 · 第七章 代理

### 第七章 代理

 - [一、设置OpenAI API Key](#一、设置OpenAI-API-Key)
 - [二、LangChain内置工具](#二、LangChain内置工具)
     - [2.1 使用llm-math和wikipedia工具](#2.1-使用llm-math和wikipedia工具)
     - [2.2 使用PythonREPLTool工具](#2.2-使用PythonREPLTool工具)
 - [三、 定义自己的工具并在代理中使用](#三、-定义自己的工具并在代理中使用)
     - [3.1 创建和使用自定义时间工具](#3.1-创建和使用自定义时间工具)

#### 一、设置OpenAI API Key

登陆 [OpenAI 账户](https://platform.openai.com/account/api-keys) 获取API Key，然后将其设置为环境变量。

- 如果你想要设置为全局环境变量，可以参考[知乎文章](https://zhuanlan.zhihu.com/p/627665725)。
- 如果你想要设置为本地/项目环境变量，在本文件目录下创建`.env`文件, 打开文件输入以下内容。

    <p style="font-family:verdana; font-size:12px;color:green">
    OPENAI_API_KEY="your_api_key" 
    </p>
  
  替换"your_api_key"为你自己的 API Key

```python
import os
import openai
from dotenv import load_dotenv, find_dotenv

# 读取本地/项目的环境变量。

# find_dotenv()寻找并定位.env文件的路径
# load_dotenv()读取该.env文件，并将其中的环境变量加载到当前的运行环境中  
# 如果你设置的是全局的环境变量，这行代码则没有任何作用。
_ = load_dotenv(find_dotenv())

# 获取环境变量 OPENAI_API_KEY
openai.api_key = os.environ['OPENAI_API_KEY']  
```

#### 二、LangChain内置工具

```python
from langchain.agents import load_tools, initialize_agent
from langchain.agents import AgentType
from langchain.python import PythonREPL
from langchain.chat_models.openai import ChatOpenAI
```

##### 2.1 使用llm-math和wikipedia工具

###### 1️⃣ 初始化大语言模型

- 默认密钥`openai_api_key`为环境变量`OPENAI_API_KEY`。因此在运行以下代码之前，确保你已经设置环境变量`OPENAI_API_KEY`。如果还没有密钥，请[获取你的API Key](https://platform.openai.com/account/api-keys) 。
- 默认模型`model_name`为`gpt-3.5-turbo`。
- 更多关于模型默认参数请查看[这里](https://github.com/hwchase17/langchain/blob/master/langchain/chat_models/openai.py)。

```python
# 参数temperature设置为0.0，从而减少生成答案的随机性。
llm = ChatOpenAI(temperature=0)
```

###### 2️⃣ 加载工具包
- `llm-math` 工具结合语言模型和计算器用以进行数学计算
- `wikipedia`工具通过API连接到wikipedia进行搜索查询。

```python
tools = load_tools(
    ["llm-math","wikipedia"], 
    llm=llm #第一步初始化的模型
)
```

###### 3️⃣ 初始化代理

- `agent`: 代理类型。这里使用的是`AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION`。其中`CHAT`代表代理模型为针对对话优化的模型，`REACT`代表针对REACT设计的提示模版。
- `handle_parsing_errors`: 是否处理解析错误。当发生解析错误时，将错误信息返回给大模型，让其进行纠正。
- `verbose`: 是否输出中间步骤结果。

```python
agent= initialize_agent(
    tools, #第二步加载的工具
    llm, #第一步初始化的模型
    agent=AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION,  #代理类型
    handle_parsing_errors=True, #处理解析错误
    verbose = True #输出中间步骤
)
```

###### 4️⃣.1️⃣ 使用代理回答数学问题

```python
agent("计算300的25%，思考过程请使用中文。") 
```

✅ **总结**

1. 模型对于接下来需要做什么，给出思考（Thought） 
    
   <p style="font-family:verdana; font-size:12px;color:green"> <strong>思考</strong>：我们需要计算300的25%，这个过程中需要用到乘法和除法。</p>

2. 模型基于思考采取行动（Action）
    <p style="font-family:verdana; font-size:12px;color:green"> <strong>行动</strong>: 使用计算器（calculator），输入300*0.25</p>
3. 模型得到观察（Observation）
    <p style="font-family:verdana; font-size:12px;color:green"><strong>观察</strong>：答案: 75.0</p>

4. 基于观察，模型对于接下来需要做什么，给出思考（Thought）
    <p style="font-family:verdana; font-size:12px;color:green"> <strong>思考</strong>: 我们的问题有了答案 </p>

5. 给出最终答案（Final Answer）
     <p style="font-family:verdana; font-size:12px;color:green"> <strong>最终答案</strong>: 75.0 </p>
5. 以字典的形式给出最终答案。

###### 4️⃣.2️⃣ Tom M. Mitchell的书

```python
question = "Tom M. Mitchell is an American computer scientist \
and the Founders University Professor at Carnegie Mellon University (CMU)\
what book did he write?"
agent(question) 
```

✅ **总结**

1. 模型对于接下来需要做什么，给出思考（Thought） 
   <p style="font-family:verdana; font-size:12px;color:green"> <strong>思考</strong>：我应该使用维基百科去搜索。</p>

2. 模型基于思考采取行动（Action）
    <p style="font-family:verdana; font-size:12px;color:green"> <strong>行动</strong>: 使用维基百科，输入Tom M. Mitchell</p>
3. 模型得到观察（Observation）
    <p style="font-family:verdana; font-size:12px;color:green"><strong>观测</strong>: 页面: Tom M. Mitchell，页面: Tom Mitchell (澳大利亚足球运动员)</p>

4. 基于观察，模型对于接下来需要做什么，给出思考（Thought）
    <p style="font-family:verdana; font-size:12px;color:green"> <strong>思考</strong>: Tom M. Mitchell写的书是Machine Learning </p>

5. 给出最终答案（Final Answer）
     <p style="font-family:verdana; font-size:12px;color:green"> <strong>最终答案</strong>: Machine Learning </p>
5. 以字典的形式给出最终答案。

值得注意的是，模型每次运行推理的过程可能存在差异，但最终的结果一致。

##### 2.2 使用PythonREPLTool工具

###### 1️⃣ 创建pyhon代理

```python
from langchain_experimental.agents.agent_toolkits.python.base import create_python_agent
from langchain_experimental.tools.python.tool import PythonREPLTool

agent = create_python_agent(
    llm,  #使用前面一节已经加载的大语言模型
    tool=PythonREPLTool(), #使用Python交互式环境工具（REPLTool）
    verbose=True #输出中间步骤
)
```

###### 2️⃣ 使用代理对顾客名字进行排序

```python
customer_list = ["小明","小黄","小红","小蓝","小橘","小绿",]
```

```python
agent.run(f"""在这些客户名字转换为拼音\
并打印输出列表： {customer_list}\
思考过程请使用中文。""") 
```

###### 3️⃣ 使用调试模式

在调试（debug）模式下再次运行，我们可以把上面的6步分别对应到下面的具体流程
1. 模型对于接下来需要做什么，给出思考（Thought）
    - <p style="font-family:verdana; font-size:12px;color:green"> [chain/start] [1:chain:AgentExecutor] Entering Chain run with input</p>
    - <p style="font-family:verdana; font-size:12px;color:green"> [chain/start] [1:chain:AgentExecutor > 2:chain:LLMChain] Entering Chain run with input</p>
    - <p style="font-family:verdana; font-size:12px;color:green"> [llm/start] [1:chain:AgentExecutor > 2:chain:LLMChain > 3:llm:ChatOpenAI] Entering LLM run with input</p>
    - <p style="font-family:verdana; font-size:12px;color:green"> [llm/end] [1:chain:AgentExecutor > 2:chain:LLMChain > 3:llm:ChatOpenAI] [12.25s] Exiting LLM run with output</p>
    - <p style="font-family:verdana; font-size:12px;color:green">[chain/end] [1:chain:AgentExecutor > 2:chain:LLMChain] [12.25s] Exiting Chain run with output</p>
2. 模型基于思考采取行动（Action), 因为使用的工具不同，Action的输出也和之前有所不同，这里输出的为python代码
    - <p style="font-family:verdana; font-size:12px;color:green"> [tool/start] [1:chain:AgentExecutor > 4:tool:Python REPL] Entering Tool run with input</p>
    - <p style="font-family:verdana; font-size:12px;color:green"> [tool/end] [1:chain:AgentExecutor > 4:tool:Python REPL] [2.2239999999999998ms] Exiting Tool run with output</p>
3. 模型得到观察（Observation）   
    - <p style="font-family:verdana; font-size:12px;color:green"> [chain/start] [1:chain:AgentExecutor > 5:chain:LLMChain] Entering Chain run with input</p>
4. 基于观察，模型对于接下来需要做什么，给出思考（Thought）   
    - <p style="font-family:verdana; font-size:12px;color:green"> [llm/start] [1:chain:AgentExecutor > 5:chain:LLMChain > 6:llm:ChatOpenAI] Entering LLM run with input</p>
    - <p style="font-family:verdana; font-size:12px;color:green"> [llm/end] [1:chain:AgentExecutor > 5:chain:LLMChain > 6:llm:ChatOpenAI] [6.94s] Exiting LLM run with output</p>
    
5. 给出最终答案（Final Answer） 
    - <p style="font-family:verdana; font-size:12px;color:green"> [chain/end] [1:chain:AgentExecutor > 5:chain:LLMChain] [6.94s] Exiting Chain run with output</p>
6. 返回最终答案。
    - <p style="font-family:verdana; font-size:12px;color:green"> [chain/end] [1:chain:AgentExecutor] [19.20s] Exiting Chain run with output</p>

```python
import langchain
langchain.debug=True
agent.run(f"""在这些客户名字转换为拼音\
并打印输出列表： {customer_list}\
思考过程请使用中文。""") 
langchain.debug=False
```

#### 三、 定义自己的工具并在代理中使用

##### 3.1 创建和使用自定义时间工具

```python
# 导入tool函数装饰器
from langchain.agents import tool
from datetime import date
```

###### 1️⃣ 使用tool函数装饰器构建自定义工具
tool函数装饰器可以应用用于任何函数，将函数转化为LongChain工具，使其成为代理可调用的工具。

我们需要给函数加上非常详细的文档字符串, 使得代理知道在什么情况下、如何使用该函数/工具。

比如下面的函数`time`,我们加上了详细的文档字符串

```python
"""
返回今天的日期，用于任何与获取今天日期相关的问题。
输入应该始终是一个空字符串，该函数将始终返回今天的日期。
任何日期的计算应该在此函数之外进行。
"""

```

```python
@tool
def time(text: str) -> str:
    """
    返回今天的日期，用于任何需要知道今天日期的问题。\
    输入应该总是一个空字符串，\
    这个函数将总是返回今天的日期，任何日期计算应该在这个函数之外进行。
    """
    return str(date.today())
```

###### 2️⃣ 初始化代理

```python
agent= initialize_agent(
    tools=[time], #将刚刚创建的时间工具加入代理
    llm=llm, #初始化的模型
    agent=AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION,  #代理类型
    handle_parsing_errors=True, #处理解析错误
    verbose = True #输出中间步骤
)
```

###### 3️⃣ 使用代理询问今天的日期
**注**: 代理有时候可能会出错（该功能正在开发中）。如果出现错误，请尝试再次运行它。

```python
agent("今天的日期是？") 
```

✅ **总结**

1. 模型对于接下来需要做什么，给出思考（Thought） 
   <p style="font-family:verdana; font-size:12px;color:green"> <strong>思考</strong>：我需要使用 time 工具来获取今天的日期</p>

2. 模型基于思考采取行动（Action), 因为使用的工具不同，Action的输出也和之前有所不同，这里输出的为python代码
    <p style="font-family:verdana; font-size:12px;color:green"> <strong>行动</strong>: 使用time工具，输入为空字符串</p>
    
   
3. 模型得到观察（Observation）
    <p style="font-family:verdana; font-size:12px;color:green"><strong>观测</strong>: 2023-07-04</p>
    
   
    
4. 基于观察，模型对于接下来需要做什么，给出思考（Thought）
    <p style="font-family:verdana; font-size:12px;color:green"> <strong>思考</strong>: 我已成功使用 time 工具检索到了今天的日期</p>

5. 给出最终答案（Final Answer）
     <p style="font-family:verdana; font-size:12px;color:green"> <strong>最终答案</strong>: 今天的日期是2023-07-04.</p>
6. 返回最终答案。

<!-- course-full-migration:llm-cookbook:选修-Advanced Prompting-4 -->
## 吴恩达 LLM 课程 · 高级提示工程 · 第四章 协同推理和行动 ReAct

### 第四章 协同推理和行动 ReAct

<div class="toc">
 <ul class="toc-item">
     <li><span><a href="#一、引言" data-toc-modified-id="一、引言">一、引言</a></span></li>
     <li>
         <span><a href="#二、ReAct 框架的核心要点" data-toc-modified-id="二、单一文本概括实验">二、ReAct 框架的核心要点</a></span>
         <ul class="toc-item">
             <li><span><a href="##2.1 ReAct 的关键原理" data-toc-modified-id="2.1 ReAct 的关键原理">2.1 ReAct 的关键原理</a></span></li> 
             <li><span><a href="##2.2 ReAct 的提示设计" data-toc-modified-id="2.2 ReAct 的提示设计">2.2 ReAct 的提示设计</a></span></li>
             </ul>
         </li>
     <li><span><a href="#三、ReAct 应用示例" data-toc-modified-id="三、ReAct 应用示例">三、ReAct 应用示例</a></span></li>
     <li><span><a href="#四、总结与讨论" data-toc-modified-id="四、总结与讨论">四、总结与讨论</a></span></li>
     </ul>
</div>

#### 一、引言
***

大语言模型（Large Language Models, LLMs），如 GPT-3.5 Turbo/GPT-4，已在语言理解和交互式决策任务上表现出强大的能力。然而，在 ReAct 出现之前，LLMs 在推理（如思维链提示）和行动（如行动计划生成）方面的能力是被孤立地研究和应用的。（但现在，LLMs 和基于 LLM 的 Agent 的研究正在迅速发展。）

ReAct 当时首次对这个问题给出了答案：当这两种基本能力结合在一起时，会产生什么效果？

![image.png](/img/llm-cookbook/att/011.png)

上面的示意图的来源：https://react-lm.github.io/

本章将详细介绍 ReAct 框架，ReAct 是由 Reason（推理）和 Action（行动）组成的缩写，**ReAct = Reason + Action = 推理 + 行动**。我们通过深入阐述关键原理和提供实际代码示例，旨在帮助读者全面掌握 ReAct 的关键原理和实际应用。阅读本章后，读者将能够更专业、准确地理解并应用 ReAct 框架。

#### 二、ReAct 框架的核心要点
***

##### 2.1 ReAct 的关键原理

你知道我们人类在做事情的时候，会先想一想（推理），然后再去做（行动），对吧？比如说，你想要搭积木，你可能会先想一想，我要搭一个什么样的积木，需要什么颜色的积木块，然后你才会去找这些积木块，开始搭建。这就是我们人类的智能，我们可以把想和做紧密地结合在一起。

现在，有一种叫做 ReAct 的方法，它就是想在计算机里模拟我们人类这种把想和做结合在一起的智能。它会让计算机先想一想（生成推理文本），然后再去做（检索信息或者调用工具）。这样，计算机就可以更好地回答问题，也可以更好地适应复杂的环境。

就像你在玩一个新的游戏，你可能会先想一想规则，然后再去玩。如果游戏中出现了一些新的情况，你也可以根据你之前的想法，来调整你的行动。这就是 ReAct 方法的核心思想，它让计算机也能像我们人类一样，先想后做，从而更好地完成任务。

##### 2.2 ReAct 的提示设计

ReAct 提示设计的一个关键点是：few-shot task-solving 轨迹，**其本质在于充分利用上下文学习和提供好的演示（Demonstrations）**。这些轨迹由人工编写的文本推理和操作序列以及相应操作环境的观察结果构成。下面是一个 ReAct 提示的示例（摘自论文）：

```python
问题 科罗拉多造山带东部区域延伸到的区域的海拔范围是多少？

思考 1 我需要搜索科罗拉多造山带，找到科罗拉多造山带东段延伸的区域，然后找到该区域的海拔范围。
操作 1 搜索 [科罗拉多造山带]
观察 1 科罗拉多造山带是科罗拉多及其周边地区造山运动的一段。
思考 2 它没有提到东部地区。所以我需要查一下东部地区。
操作 2 查找 [东部地区]
观察 2 (结果 1 / 1) 东部区域延伸至高平原，称为中原造山带。
思考 3 科罗拉多造山运动的东部区域延伸到高平原。所以我需要搜索高平原，找到它的海拔范围。
操作 3 搜索 [高平原]
观察 3 高平原指的是两个截然不同的陆地区域之一。
思考 4 我需要搜索高平原（美国）
操作 4 搜索 [高平原（美国）]
观察 4 高平原是大平原的一个分区。从东到西，高平原的海拔从 1800 到 7000 英尺 (550 到 2130 米) 不等。[3]
思考 5 高平原海拔高度从 1800 到 7000 英尺，所以答案是 1800 到 7000 英尺。
操作 5 结束 [1800 到 7000 英尺]
...
```

在 LangChain 中，您可以找到封装好的 ReAct 模块的源码，其中包含更详细的 Prompt 模板和 Demonstrations：https://github.com/langchain-ai/langchain/tree/c4e9c9ca2959e2cf756fc499b7c6f35d8786e143/libs/langchain/langchain/agents/react

ReAct 的提示设计直观、灵活，并在各种任务中实现了最先进的少样本性能。研究论文表明，ReAct 的有效性在四个基准测试中进行了评估，包括问题解答和事实验证任务（如 HotpotQA 和 Fever），以及交互式决策任务（如 ALFWorld 和 WebShop）。在这些不同的领域中，ReAct 在多个方面都优于纯推理和纯行为基线方法，显示了集成推理-行动系统的潜力。

#### 三、ReAct 应用示例
***

注意：我使用的测试环境是 Anaconda + Python 3.8.10。Python 的版本要求 Python 3.7+。

开始实验之前，我们需要安装好本次实验所需的第三方依赖库：
- `openai`：OpenAI Python 库提供了一个便捷的途径，让任何 Python 3.7+ 应用程序可以访问 OpenAI REST API。您可以通过运行以下命令来安装：`pip install openai==1.10.0`。

- `langchain`：LangChain 是一个基于语言模型开发应用程序的框架。您可以通过运行以下命令来安装：`pip install langchain==0.1.5`。

- `numexpr`：NumExpr 是一个高效的数值表达式计算器，用于在利用 LLM 进行数学计算时提高性能。您可以通过运行以下命令来安装：`pip install numexpr==2.8.6`。

此外，我们还需要获取一个名为 `SERPAPI_API_KEY` 的 API 密钥，并用 pip 安装 `google-search-results==2.4.2` 包。您可以在官方网站上获得密钥和更多信息：https://serpapi.com/dashboard

**SerpApi** 是一个强大且可靠的工具，用于获取搜索引擎结果。SerpApi API 可用于访问 Google 搜索结果，为开发者处理代理、解决验证码，并解析所有丰富的结构化数据。功能：快速、简单、完整的 API，可从 Google 和其他搜索引擎中获取数据；支持的搜索引擎包括 Google、Bing、Yandex 等。可以集成到主流编程语言（如 Python、Java、Go、Rust、Node.js 等）或直接在 Google Sheets 中使用。

**SerpApi 特点**：

（1）实时和真实的结果：每个 API 请求立即运行，无需等待结果。此外，每个 API 请求在完整的浏览器中运行，我们甚至会解决所有验证码，完全模仿人类的操作，确保您获得用户真正看到的内容。

（2）丰富的结构化数据：提供常规的有机搜索结果，以及地图、本地信息、故事、购物、直接答案和知识图谱。每个结果都有许多结构化数据，包括链接、地址、推文、价格、缩略图、评级、评论、丰富片段等。

导入此次实验所需的依赖库

```python
import os
import warnings

from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain.agents import AgentType
from langchain.agents import load_tools
from langchain.agents import initialize_agent

warnings.filterwarnings("ignore")
os.environ["SERPAPI_API_KEY"] = "a08df44c......be59"

# 从环境变量中获取 OpenAI API Key 或者直接赋值
OPENAI_API_KEY = os.environ['OPENAI_API_KEY']
OPENAI_API_KEY = "sk-...你的 OpenAI API Key"

# 如果您使用的是官方 API，就直接用 https://api.openai.com/v1 就行。
BASE_URL = "https://api.openai.com/v1"
# 如果您使用的不是官方 API，而是通过代理进行请求，请设置您的代理 URL。
# BASE_URL = "https://api.xxx.../v1"
```

实验 1：连接搜索引擎，对比使用和不用 ReAct 的生成结果

给定任务 1："你的任务是列出 Datawhale 的开源项目南瓜书的核心作者的姓名。"

**1. 实例化一个 LLM 对象以及设置其关键参数**
   - temperature：采样温度在 0 到 2 之间，更高的值如 0.8 会使输出更随机，而更低的值如 0.2 会使其更加集中和确定性。
   
   - model_name：使用的模型标识，此次实验演示用的是 `gpt-3.5-turbo-0125`。
   
   - max_tokens：聊天完成时可以生成的**最大 tokens 数**。注意：输入 tokens 和生成 tokens 的总长度受模型上下文长度的限制。
  
   - openai_api_key：必需的 OpenAI API Key。登录 https://platform.openai.com/ 获取。
   
   - openai_api_base：非必需，如果您使用的不是官方 API，而是通过代理进行请求，请提供您的代理 URL。
   
   - max_retries：最大重试次数。
   
   - "seed=42, presence_penalty=0, frequency_penalty=0,": 这是为了促进确定性地输出。
     这几个参数的含义具体可以参考：https://platform.openai.com/docs/api-reference/chat/create

**2. 使用 load_tools 方法加载工具 "serpapi"**

**3. 传入工具和 LLM 对象，以及实例化一个基于 ReAct 的 Agent**
   - verbose 参数为 True 则会打印全部的执行详情。

   - agent 参数设置为 AgentType.ZERO_SHOT_REACT_DESCRIPTION。

```python
llm = ChatOpenAI(temperature=0.3, model_name="gpt-3.5-turbo-0125", max_tokens=1024,
                 openai_api_key=OPENAI_API_KEY,
                 openai_api_base=BASE_URL, max_retries=3,
                 seed=42, presence_penalty=0, frequency_penalty=0,
                )

tools = load_tools(["serpapi"])

agent_ReAct = initialize_agent(tools, llm, verbose=True,
                               agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION
                              )
```

```python
# 查看所用到的提示模板
print(agent_ReAct.agent.llm_chain.prompt.template)
```

```python
# 实例化 OpenAI 对象
# 传入参数：OpenAI API Key（必需）、Base URL 和最大重试次数
client = OpenAI(api_key=OPENAI_API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
def get_completions(llm_prompt, model_endpoint):

    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0.20, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024
                                             )

    return response.choices[0].message.content.strip()
```

没有使用 ReAct，直接 Prompting

```python
prompt = "你的任务是列出 Datawhale 的开源项目南瓜书的核心作者的姓名。"

result_no_ReAct = get_completions(prompt, "gpt-3.5-turbo-0125")
print(f"\n生成结果-中文：\n{result_no_ReAct}")
```

```python
prompt = "Your task is to list the names of the core authors of Datawhale's open source project Pumpkin Book."

result_no_ReAct = get_completions(prompt, "gpt-3.5-turbo-0125")
print(f"\n生成结果-英文：\n{result_no_ReAct}")
```

使用 ReAct

```python
# 使用 ReAct 来回答  中文
question_Chinese = "你的任务是列出 Datawhale 的开源项目南瓜书的核心作者的姓名。用中文输出结果。"
result_Chinese = agent_ReAct.run(question_Chinese)
print(f"\n生成结果-中文：\n{result_Chinese}")
```

```python
# 使用 ReAct 来回答  英文
question_English = "Your task is to list the names of the core authors of Datawhale's open source project Pumpkin Book."
result_English = agent_ReAct.run(question_English)
print(f"\n生成结果-英文：\n{result_English}")
```

分析实验结果：
- 传统的提示方法主要依靠 LLM 自身的参数化知识。然而，在上述实验中，无论是在中文还是英文输入提示的情况下，gpt-3.5-turbo-0125 都不能准确回答问题。事实上，Datawhale 开源项目《南瓜书》的核心作者是 "谢文睿"，尽管 LLM 输出了内容，但存在幻觉问题。

- 相比之下，ReAct 强调了 LLM 与外部工具之间的协作（例如上述实验中使用了搜索），从而实现更精确、具有情境化的响应。当输入中文提示时，gpt-3.5-turbo-0125 给出了准确的答案："谢文睿"；然而当输入英文提示时，生成结果是："The core authors of Datawhale's open source project Pumpkin Book are Michael and Lennon."，产生了幻觉。这可能是由于中文/英文关键词检索结果质量问题导致的，在中文场景下，《南瓜书》的信息更为丰富。

实验 2：连接搜索引擎和数学计算工具，对比使用和不用 ReAct 的生成结果。

给定任务 2："强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？用中文输出结果。"

```python
# 使用 load_tools 方法加载工具 "serpapi" 和 "llm-math"
tools = load_tools(["serpapi", "llm-math"], llm=llm)

agent_ReAct = initialize_agent(tools, llm, verbose=True,
                               agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION
                              )
```

```python
# 查看所用到的提示模板
print(agent_ReAct.agent.llm_chain.prompt.template)
```

没有使用 ReAct，直接 Prompting

```python
prompt = "强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？用中文输出结果。"

result_no_ReAct = get_completions(prompt, "gpt-3.5-turbo-0125")
print(f"\n生成结果-中文：\n{result_no_ReAct}")
```

```python
prompt = "What is the current price of the Reinforcement Learning Tutorial (The Mushroom Book)? How should I price it if I sell it with a 15% price reduction on top of that?"

result_no_ReAct = get_completions(prompt, "gpt-3.5-turbo-0125")
print(f"\n生成结果-英文：\n{result_no_ReAct}")
```

使用 ReAct

```python
# 使用 ReAct 的生成结果  中文
question_Chinese = "强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？用中文输出结果。"
result_Chinese = agent_ReAct.run(question_Chinese)

print(f"\n生成结果-中文：\n{result_Chinese}")
```

```python
# 使用 ReAct 的生成结果  英文
question_English = "What is the current price of the Reinforcement Learning Tutorial (The Mushroom Book, By DataWhale)? How should I price it if I sell it with a 15% price reduction on top of that?"
result_English = agent_ReAct.run(question_English)

print(f"\n生成结果-英文：\n{result_English}")
```

需要指出的是，ReAct 并不是完美的，有时多次检索和计算可能会导致报错。在我进行调试的过程中，就遇到了以下的报错：

![ReAct 报错.png](/img/llm-cookbook/att/012.png)

分析实验结果：
- 针对给定的问题："强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？"。推理思路应为：首先需要确定这本书的具体价格，然后才能准确地计算出基于此降价 15% 的价格。

- 在没有使用 ReAct，直接 Prompting 的情况下，无论输入提示是中文还是英文，gpt-3.5-turbo-0125 都无法准确回答问题。

- 当使用 ReAct 并输入中文提示时，gpt-3.5-turbo-0125 能够给出准确的答案：“我现在知道了强化学习教程（蘑菇书）的价格是 66.90 元，降价 15% 后的定价应为 56.865 元。”

- 当使用 ReAct 并输入英文提示时，gpt-3.5-turbo-0125 无法给出准确的答案，其生成的结果为：“The current price of the Reinforcement Learning Tutorial (The Mushroom Book, By DataWhale) is 45.99 dollar, and it should be priced at 6.90 dollar if sold with a 15% reduction.” （备注："$" 符号在 MarkDown 中渲染存在冲突，所以使用 dollar 替代）

- 在输入中文提示时，给出的答案都是准确的。分析表明，在实际应用中，如果是中文环境，参考 ReAct 的源代码并根据特定需求定制中文的 Prompt 模板和演示是有价值的。

- 通过观察 ReAct 的执行过程，我们发现它以交错的方式生成推理轨迹和任务特定操作，这增强了 LLM 的可解释性。

前面的实验结果表明，在某些情况下，使用英文 Prompt 的效果并不理想。因此，我们再补充一个示例，让 LLM 回答：今天的日期是什么？列出历史上在这一天发生的重大事件。（请注意：我进行测试的日期是北京时间 **2024 年 3 月 1 日**）

```python
prompt = "今天的日期是什么？列出历史上在这一天发生的重大事件。请用中文回答。"

result_no_ReAct = get_completions(prompt, "gpt-3.5-turbo-0125")
print(f"\n生成结果-中文：\n{result_no_ReAct}")
```

```python
prompt = "What's the date today? List the great events that have occurred on this day in history."

result_no_ReAct = get_completions(prompt, "gpt-3.5-turbo-0125")
print(f"\n生成结果-英文：\n{result_no_ReAct}")
```

```python
# 使用 ReAct 的生成结果  中文
question_Chinese = "今天的日期是什么？列出历史上在这一天发生的重大事件。请用中文回答。"
result_Chinese = agent_ReAct.run(question_Chinese)

print(f"\n生成结果-中文：\n{result_Chinese}")
```

《邦联条款与永久联盟》是美国 13 个州之间的协议，这些州曾经是美国的十三个殖民地，它们被视为国家的第一个政府框架。它在 1776 年 7 月至 1777 年 11 月间在费城的独立厅由第二次大陆会议进行了讨论，最终由大陆会议于 1777 年 11 月 15 日拟定。在经过所有 13 个殖民地州的批准后，于 1781 年 3 月 1 日生效。

维基百科 Articles of Confederation：https://en.wikipedia.org/wiki/Articles_of_Confederation

```python
# 使用 ReAct 的生成结果  英文
question_English = "What's the date today? List the great events that have occurred on this day in history."
result_English = agent_ReAct.run(question_English)

print(f"\n生成结果-英文：\n{result_English}")
```

在这个示例中，直接提示 GPT-3.5 Turbo 问答：今天的日期是什么？列出历史上在这一天发生的重大事件。结果是：模型一本正经地胡说八道。

GPT-3.5 Turbo 可以通过 ReAct 准确地回答这个问题。我们通过访问这个网站 https://www.onthisday.com/events/march/1 和使用搜索引擎进行事实检查。结果显示，使用英文 Prompt 的效果比使用中文 Prompt 更好。

#### 四、总结与讨论
***

你知道我们玩乐高积木时，我们会想一想，然后拿一个积木，再想一想，再拿一个积木，直到我们建造出我们想要的东西，对吧？这就是我们思考和行动交替进行的过程。ReAct 就像一个聪明的机器人，它也会这样做。它会想一想，然后做一些事情，再想一想，再做一些事情，直到它完成了它的任务。这就是为什么我们说 ReAct 通过交替使用语言推理和可执行计划，模仿了人类解决问题的思维方式。

在这个过程中，大语言模型（LLM）就像机器人的大脑，它可以控制机器人的 “手” 和 “脚”，让机器人知道下一步应该做什么。ReAct 的优点是它很灵活，就像我们可以用乐高积木建造各种各样的东西一样。它也很容易使用，就像我们很容易地拿起和放下乐高积木一样。而且，它可以从很少的例子中学习，就像我们可以从几个乐高积木中学习如何建造一个房子一样。最后，它的行为是可以解释的，就像我们可以解释我们是如何用乐高积木建造房子的一样。

此外，**ReAct 也是一种优秀的微调格式**。我们可以利用推理轨迹和正确的结果数据来构建中间过程的数据集，这是一种有效的降低标注成本的方法，可以通过这种方法以较低的成本构建高质量的 Fine-tuning 数据集。研究者已经观察到，当模型大小约为 60B 时，Fine-tuning 带来的性能提升远超过 Prompt 方法，这表明 ReAct 结合 Fine-tuning 可能是提高 LLM 性能的有效方式。

最后，值得一提的是，**ReAct 可以被视为当前人工智能领域中热门的 Agent 研究的开创性工作**。ReAct 提出了一种基于 LLM 的 Agent 范式，并在问答和决策任务上取得了良好的结果，但其性能受到 LLM 能力的限制。对于具有大动作空间的复杂任务，需要更多的演示才能进行有效的学习。然而，这很容易超出 LLM 的上下文学习的输入长度限制。

参考资料：
- ICLR 2023 - ReAct: Synergizing Reasoning and Acting in Language Models，https://openreview.net/forum?id=WE_vluYUL-X

- Lilian Weng - LLM Powered Autonomous Agents，https://lilianweng.github.io/posts/2023-06-23-agent/

## 推荐学习资源

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [LangChain ReAct Agent 文档](https://python.langchain.com/docs/modules/agents/)
- [Reflexion: 语言反馈强化 ReAct](https://arxiv.org/abs/2303.11366)

## 关联技能点

→ `planning`、`reflection`、`tot`、`func-call`、`tool-routing`、`agent-framework`

