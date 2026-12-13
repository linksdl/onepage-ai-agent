+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "记忆与上下文管理"
skill_id = "memory"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 5
description = "记忆系统：分层记忆、上下文压缩、会话状态持久化、CoALA 四类记忆（工作/情节/语义/程序）、失效治理与级联溯源清理，含架构、对比表、代码与面试追问链。"
+++

# 记忆与上下文管理

> **等级**：进阶 ｜ **子领域**：记忆与知识 ｜ **技能 ID**：`memory`

## 技能概述

Agent 的记忆不是简单地"存聊天记录"，而是按用途分层、可写入可检索、还需要治理的知识系统。CoALA 框架把记忆分成四类：**工作记忆**（当前上下文窗口）、**情节记忆**（过往交互轨迹）、**语义记忆**（事实与知识图谱）、**程序记忆**（技能与 SOP）。记忆系统的核心挑战是：写什么、何时写、怎么检索、如何失效治理（避免陈旧/幻觉污染）。

```mermaid
flowchart TD
    A[交互事件] --> B[工作记忆<br/>当前上下文窗口]
    B --> C{值得长期保留?}
    C -->|情节| D[情节记忆<br/>交互轨迹/事件]
    C -->|事实| E[语义记忆<br/>事实库/知识图谱]
    C -->|流程| F[程序记忆<br/>SOP/技能]
    D & E & F --> G[检索: 向量+关键词+图]
    G --> H[注入工作记忆]
    H --> B
    I[失效治理: 被取代/陈旧/幻觉污染] --> D & E & F
```

## CoALA 四类记忆

| 类型 | 存什么 | 生命周期 | 典型实现 |
|---|---|---|---|
| 工作记忆 | 当前对话/推理上下文 | 会话内、易失 | context window |
| 情节记忆 | "上次做了什么"的轨迹 | 跨会话、可回溯 | 事件日志 + 时间索引 |
| 语义记忆 | 世界事实、用户偏好 | 持久、可更新 | 向量库 + 知识图谱 |
| 程序记忆 | 怎么做事的流程/SOP | 持久、少变 | skill/规则库 |

## 写入与检索

- **写入策略**：不是什么都存——用重要性/新颖度/复用价值筛选；情节记忆带时间戳与来源，语义记忆做冲突消解。
- **检索策略**：三路混合（向量语义 + BM25 关键词 + 图关系），按时近度 × 重要度 × 相关度加权排序。
- **上下文压缩**：把长轨迹摘要成要点再注入，避免窗口溢出（详见 `memory`）。

## 失效治理

记忆会"变坏"：
- **被取代**：用户改了偏好，旧事实被新事实取代，需标记失效而非两者共存。
- **陈旧**：事实过时（"我住在北京"→搬走了），需时效衰减与定期核验。
- **幻觉污染**：模型生成的错误被写入记忆，之后反复被检索放大。

治理手段：每条记忆带来源与置信度、支持溯源清理（改一条能级联更新相关条目）、写入前校验、定期审计。

## 代码：记忆写入与混合检索骨架

```python
def write_memory(event, importance_threshold=0.6):
    imp = estimate_importance(event)          # 重要性打分
    if imp < importance_threshold:
        return None
    mem = {'content': event['text'],
           'type': classify(event),           # episodic/semantic/procedural
           'source': event['source'],
           'timestamp': now(),
           'confidence': event.get('conf', 1.0)}
    store.insert(mem)
    if mem['type'] == 'semantic':
        kg.upsert_fact(mem['content'])        # 冲突消解/取代旧事实
    return mem

def retrieve(query, k=5):
    vec_hits = vecdb.search(query, k=k)
    kw_hits = bm25.search(query, k=k)
    graph_hits = kg.neighbors(query)
    fused = reciprocal_rank_fusion([vec_hits, kw_hits, graph_hits])
    return rerank_by_recency_importance(fused)[:k]
```

## 面试追问链

- **Q：Agent 为什么要分层记忆？** → 不同信息的用途、生命周期、检索方式不同；分层能按需存取、避免把全部历史塞进上下文。
- **Q：情节记忆和语义记忆的区别？** → 情节记"发生过什么"（带时间/轨迹），语义记"什么是对的"（事实/知识），后者要冲突消解。
- **Q：为什么记忆需要失效治理？** → 陈旧/被取代/幻觉污染的记忆会被反复检索放大，导致 Agent 持续基于错误信息行动。
- **Q：如何防止幻觉写入记忆？** → 写入前校验、绑定来源与置信度、关键事实需外部确认、定期审计与溯源清理。
- **Q：记忆检索为什么多路混合？** → 向量擅长语义相似、关键词擅长精确匹配、图擅长关系推理，互补提升召回与准确。

<!-- course-full-migration:llm-cookbook:必修三-3 -->
## 吴恩达 LLM 课程 · 使用 LangChain 开发 LLM 应用 · 第三章 储存

### 第三章 储存

 - [一、设置OpenAI API Key](#一、设置OpenAI-API-Key)
 - [二、对话缓存储存](#二、对话缓存储存)
     - [2.1 英文版](#2.1-英文版)
         - [2.1.1 初始化对话模型](#2.1.1-初始化对话模型)
         - [2.1.2 第一轮对话](#2.1.2-第一轮对话)
         - [2.1.3 第二轮对话](#2.1.3-第二轮对话)
         - [2.1.4 第三轮对话](#2.1.4-第三轮对话)
         - [2.1.5 查看储存缓存](#2.1.5-查看储存缓存)
         - [2.1.6 直接添加内容到储存缓存](#2.1.6-直接添加内容到储存缓存)
     - [2.2 中文版](#2.2-中文版)
         - [2.1.1 初始化对话模型](#2.1.1-初始化对话模型)
         - [2.1.2 第一轮对话](#2.1.2-第一轮对话)
         - [2.1.3 第二轮对话](#2.1.3-第二轮对话)
         - [2.1.4 第三轮对话](#2.1.4-第三轮对话)
         - [2.1.5 查看储存缓存](#2.1.5-查看储存缓存)
         - [2.1.6 直接添加内容到储存缓存](#2.1.6-直接添加内容到储存缓存)
     - [2.3 总结](#2.3-总结)
 - [三、对话缓存窗口储存](#三、对话缓存窗口储存)
     - [3.1 英文版](#3.1-英文版)
         - [3.1.1 添加两轮对话到窗口储存](#3.1.1-添加两轮对话到窗口储存)
         - [3.1.2 在对话链中应用窗口储存](#3.1.2-在对话链中应用窗口储存)
     - [3.2 中文版](#3.2-中文版)
         - [3.1.1 添加两轮对话到窗口储存](#3.1.1-添加两轮对话到窗口储存)
         - [3.1.2 在对话链中应用窗口储存](#3.1.2-在对话链中应用窗口储存)
 - [四、对话token缓存储存](#四、对话token缓存储存)
     - [4.1 英文版](#4.1-英文版)
     - [4.2 中文版](#4.2-中文版)
     - [4.3 补充](#4.3-补充)
 - [五、对话摘要缓存储存](#五、对话摘要缓存储存)
     - [5.1 英文版](#5.1-英文版)
         - [5.1.1 使用对话摘要缓存储存](#5.1.1-使用对话摘要缓存储存)
         - [5.1.2 基于对话摘要缓存储存的对话链](#5.1.2-基于对话摘要缓存储存的对话链)
     - [5.2 中文版](#5.2-中文版)
         - [5.2.1 使用对话摘要缓存储存](#5.2.1-使用对话摘要缓存储存)
         - [5.1.2 基于对话摘要缓存储存的对话链](#5.1.2-基于对话摘要缓存储存的对话链)

当你与那些语言模型进行交互的时候，他们不会记得你之前和他进行的交流内容，这在我们构建一些应用程序（如聊天机器人）的时候，是一个很大的问题 -- 显得不够智能！因此，在本节中我们将介绍 LangChain 中的储存模块，即如何将先前的对话嵌入到语言模型中的，使其具有连续对话的能力。

当使用 LangChain 中的储存(Memory)模块时，它可以帮助保存和管理历史聊天消息，以及构建关于特定实体的知识。这些组件可以跨多轮对话储存信息，并允许在对话期间跟踪特定信息和上下文。

LangChain 提供了多种储存类型。其中，缓冲区储存允许保留最近的聊天消息，摘要储存则提供了对整个对话的摘要。实体储存 则允许在多轮对话中保留有关特定实体的信息。这些记忆组件都是模块化的，可与其他组件组合使用，从而增强机器人的对话管理能力。储存模块可以通过简单的API调用来访问和更新，允许开发人员更轻松地实现对话历史记录的管理和维护。

此次课程主要介绍其中四种储存模块，其他模块可查看文档学习。
- 对话缓存储存 (ConversationBufferMemory）
- 对话缓存窗口储存 (ConversationBufferWindowMemory）
- 对话令牌缓存储存 (ConversationTokenBufferMemory）
- 对话摘要缓存储存 (ConversationSummaryBufferMemory）

在LangChain中，储存 指的是大语言模型（LLM）的短期记忆。为什么是短期记忆？那是因为LLM训练好之后 (获得了一些长期记忆)，它的参数便不会因为用户的输入而发生改变。当用户与训练好的LLM进行对话时，LLM会暂时记住用户的输入和它已经生成的输出，以便预测之后的输出，而模型输出完毕后，它便会“遗忘”之前用户的输入和它的输出。因此，之前的这些信息只能称作为LLM的短期记忆。  
  
为了延长LLM短期记忆的保留时间，则需要借助一些外部储存方式来进行记忆，以便在用户与LLM对话中，LLM能够尽可能的知道用户与它所进行的历史对话信息。 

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
from dotenv import find_dotenv, load_dotenv

# 读取本地/项目的环境变量。

# find_dotenv()寻找并定位.env文件的路径
# load_dotenv()读取该.env文件，并将其中的环境变量加载到当前的运行环境中
# 如果你设置的是全局的环境变量，这行代码则没有任何作用。
_ = load_dotenv(find_dotenv())

# 获取环境变量 OPENAI_API_KEY
openai.api_key = os.environ["OPENAI_API_KEY"]
```

#### 二、对话缓存储存
  

##### 2.1 英文版

###### 2.1.1 初始化对话模型

```python
from langchain.chains.conversation.base import ConversationChain
from langchain_community.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
```

```python
# 这里我们将参数temperature设置为0.0，从而减少生成答案的随机性。
# 如果你想要每次得到不一样的有新意的答案，可以尝试增大该参数。
llm = ChatOpenAI(temperature=0.0) 

memory = ConversationBufferMemory()

# 新建一个 ConversationChain Class 实例
# verbose参数设置为True时，程序会输出更详细的信息，以提供更多的调试或运行时信息。
# 相反，当将verbose参数设置为False时，程序会以更简洁的方式运行，只输出关键的信息。
conversation = ConversationChain(llm=llm, memory = memory, verbose=True )
```

###### 2.1.2 第一轮对话

当我们运行预测(<font style="font-family:verdana; font-size:13.5px;color:#0055AA">predict</font>)时，生成了一些提示，如下所见，他说“以下是人类和AI之间友好的对话，AI健谈“等等，这实际上是LangChain生成的提示，以使系统进行希望和友好的对话，并且必须保存对话，并提示了当前已完成的模型链。

```python
conversation.predict(input="Hi, my name is Andrew")
```

###### 2.1.3 第二轮对话

当我们进行第二轮对话时，它会保留上面的提示

```python
conversation.predict(input="What is 1+1?")
```

###### 2.1.4 第三轮对话

为了验证他是否记忆了前面的对话内容，我们让他回答前面已经说过的内容（我的名字），可以看到他确实输出了正确的名字，因此这个对话链随着往下进行会越来越长

```python
conversation.predict(input="What is my name?")
```

###### 2.1.5 查看储存缓存

储存缓存(<font style="font-family:verdana; font-size:13.5px">memory.</font><font style="font-family:verdana; font-size:13.5px;color:#0055AA">buffer</font>)
储存了当前为止所有的对话信息

```python
print(memory.buffer) 
```

也可以通过<font style="font-family:verdana; font-size:13.5px">memory.</font><font style="font-family:verdana; font-size:13.5px;color:#0055AA">load_memory_variables</font><font style="font-family:verdana; font-size:13.5px">({})</font>打印缓存中的历史消息。这里的`{}`是一个空字典，有一些更高级的功能，使用户可以使用更复杂的输入，但我们不会在这个短期课程中讨论它们，所以不要担心为什么这里有一个空的花括号。

```python
print(memory.load_memory_variables({}))
```

###### 2.1.6 直接添加内容到储存缓存

```python
memory = ConversationBufferMemory()  # 新建一个空的对话缓存记忆
```

```python
memory.save_context({"input": "Hi"}, {"output": "What's up"})  # 向缓存区添加指定对话的输入输出
```

```python
print(memory.buffer)  # 查看缓存区结果
```

```python
print(memory.load_memory_variables({}))# 再次加载记忆变量
```

继续添加新的内容，对话历史都保存下来在了！

```python
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
```

```python
memory.load_memory_variables({})
```

##### 2.2 中文版

###### 2.1.1 初始化对话模型

```python
from langchain.chains.conversation.base import ConversationChain
from langchain_community.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
```

```python
llm = ChatOpenAI(temperature=0.0)  

memory = ConversationBufferMemory()

conversation = ConversationChain(llm=llm, memory = memory, verbose=True )
```

###### 2.1.2 第一轮对话

```python
conversation.predict(input="你好, 我叫皮皮鲁")
```

###### 2.1.3 第二轮对话

```python
conversation.predict(input="1+1等于多少？")
```

###### 2.1.4 第三轮对话

```python
conversation.predict(input="我叫什么名字？")
```

###### 2.1.5 查看储存缓存

```python
print(memory.buffer) 
```

```python
print(memory.buffer)  
```

```python
print(memory.load_memory_variables({}))
```

```python
memory.load_memory_variables({})
```

###### 2.1.6 直接添加内容到储存缓存

```python
memory = ConversationBufferMemory()
memory.save_context({"input": "你好，我叫皮皮鲁"}, {"output": "你好啊，我叫鲁西西"})
memory.load_memory_variables({})
```

```python
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
```

```python
memory.load_memory_variables({})
```

```python
memory.save_context({"input": "很高兴和你成为朋友！"}, {"output": "是的，让我们一起去冒险吧！"})
memory.load_memory_variables({})
```

##### 2.3 总结

当我们在使用大型语言模型进行聊天对话时，**大型语言模型本身实际上是无状态的。语言模型本身并不记得到目前为止的历史对话**。每次调用API结点都是独立的。储存(Memory)可以储存到目前为止的所有术语或对话，并将其输入或附加上下文到LLM中用于生成输出。如此看起来就好像它在进行下一轮对话的时候，记得之前说过什么。

#### 三、对话缓存窗口储存
  
随着对话变得越来越长，所需的内存量也变得非常长。将大量的tokens发送到LLM的成本，也会变得更加昂贵,这也就是为什么API的调用费用，通常是基于它需要处理的tokens数量而收费的。
  
针对以上问题，LangChain也提供了几种方便的储存方式来保存历史对话。其中，对话缓存窗口储存只保留一个窗口大小的对话。它只使用最近的n次交互。这可以用于保持最近交互的滑动窗口，以便缓冲区不会过大

##### 3.1 英文版

###### 3.1.1 添加两轮对话到窗口储存

```python
from langchain.memory import ConversationBufferWindowMemory

# k 为窗口参数，k=1表明只保留一个对话记忆
memory = ConversationBufferWindowMemory(k=1)  
```

```python
# 向memory添加两轮对话
memory.save_context({"input": "Hi"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
```

```python
# 并查看记忆变量当前的记录
memory.load_memory_variables({})
```

###### 3.1.2 在对话链中应用窗口储存

```python
llm = ChatOpenAI(temperature=0.0)
memory = ConversationBufferWindowMemory(k=1)
conversation = ConversationChain(llm=llm, memory=memory, verbose=False  )
```

注意此处！由于这里用的是一个窗口的记忆，因此只能保存一轮的历史消息，因此AI并不能知道你第一轮对话中提到的名字，他最多只能记住上一轮（第二轮）的对话信息

```python
conversation.predict(input="Hi, my name is Andrew")
```

```python
conversation.predict(input="What is 1+1?")
```

```python
conversation.predict(input="What is my name?")
```

##### 3.2 中文版

###### 3.1.1 添加两轮对话到窗口储存

```python
from langchain.memory import ConversationBufferWindowMemory

# k=1表明只保留一个对话记忆
memory = ConversationBufferWindowMemory(k=1)  
memory.save_context({"input": "你好，我叫皮皮鲁"}, {"output": "你好啊，我叫鲁西西"})
memory.save_context({"input": "很高兴和你成为朋友！"}, {"output": "是的，让我们一起去冒险吧！"})
memory.load_memory_variables({})
```

###### 3.1.2 在对话链中应用窗口储存

```python
llm = ChatOpenAI(temperature=0.0)
memory = ConversationBufferWindowMemory(k=1)
conversation = ConversationChain(llm=llm, memory=memory, verbose=False  )
print(conversation.predict(input="你好, 我叫皮皮鲁"))
print(conversation.predict(input="1+1等于多少？"))
print(conversation.predict(input="我叫什么名字？"))
```

#### 四、对话token缓存储存

使用对话token缓存记忆，内存将限制保存的token数量。如果token数量超出指定数目，它会切掉这个对话的早期部分
以保留与最近的交流相对应的token数量，但不超过token限制。

```python
from langchain.memory import ConversationTokenBufferMemory
```

##### 4.1 英文版
添加对话到Token缓存储存,限制token数量，进行测试

```python
memory = ConversationTokenBufferMemory(llm=llm, max_token_limit=30)
memory.save_context({"input": "AI is what?!"}, {"output": "Amazing!"})
memory.save_context({"input": "Backpropagation is what?"}, {"output": "Beautiful!"})
memory.save_context({"input": "Chatbots are what?"}, {"output": "Charming!"})
```

```python
memory.load_memory_variables({})
```

可以看到前面超出的的token已经被舍弃了！！！

##### 4.2 中文版

```python
memory = ConversationTokenBufferMemory(llm=llm, max_token_limit=30)
memory.save_context({"input": "朝辞白帝彩云间，"}, {"output": "千里江陵一日还。"})
memory.save_context({"input": "两岸猿声啼不住，"}, {"output": "轻舟已过万重山。"})
memory.load_memory_variables({})
```

##### 4.3 补充

ChatGPT使用一种基于字节对编码（Byte Pair Encoding，BPE）的方法来进行tokenization（将输入文本拆分为token）。BPE是一种常见的tokenization技术，它将输入文本分割成较小的子词单元。 

OpenAI在其官方GitHub上公开了一个最新的开源Python库 [tiktoken](https://github.com/openai/tiktoken)，这个库主要是用来计算tokens数量的。相比较HuggingFace的tokenizer，其速度提升了好几倍。

具体token计算方式,特别是汉字和英文单词的token区别，具体课参考[知乎文章](https://www.zhihu.com/question/594159910) 。

#### 五、对话摘要缓存储存

对话摘要缓存储存，**使用LLM编写到目前为止历史对话的摘要**，并将其保存

```python
from langchain.memory import ConversationSummaryBufferMemory
```

##### 5.1 英文版

###### 5.1.1 使用对话摘要缓存储存

创建一个长字符串，其中包含某人的日程安排

```python
# 创建一个长字符串
schedule = "There is a meeting at 8am with your product team. \
You will need your powerpoint presentation prepared. \
9am-12pm have time to work on your LangChain \
project which will go quickly because Langchain is such a powerful tool. \
At Noon, lunch at the italian resturant with a customer who is driving \
from over an hour away to meet you to understand the latest in AI. \
Be sure to bring your laptop to show the latest LLM demo."

# 使用对话摘要缓存记忆
llm = ChatOpenAI(temperature=0.0)
memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=100) 
memory.save_context({"input": "Hello"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
memory.save_context(
    {"input": "What is on the schedule today?"}, {"output": f"{schedule}"}
)
```

```python
print(memory.load_memory_variables({})['history'])
```

###### 5.1.2 基于对话摘要缓存储存的对话链
基于上面的对话摘要缓存储存，新建一个对话链

```python
conversation = ConversationChain(llm=llm, memory=memory, verbose=True)
```

```python
conversation.predict(input="What would be a good demo to show?")
```

```python
print(memory.load_memory_variables({})['history'])
```

##### 5.2 中文版

###### 5.2.1 使用对话摘要缓存储存

创建一个长字符串，其中包含某人的日程安排

```python
# 创建一个长字符串
schedule = "在八点你和你的产品团队有一个会议。 \
你需要做一个PPT。 \
上午9点到12点你需要忙于LangChain。\
Langchain是一个有用的工具，因此你的项目进展的非常快。\
中午，在意大利餐厅与一位开车来的顾客共进午餐 \
走了一个多小时的路程与你见面，只为了解最新的 AI。 \
确保你带了笔记本电脑可以展示最新的 LLM 样例."

llm = ChatOpenAI(temperature=0.0)
memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=100)
memory.save_context({"input": "你好，我叫皮皮鲁"}, {"output": "你好啊，我叫鲁西西"})
memory.save_context({"input": "很高兴和你成为朋友！"}, {"output": "是的，让我们一起去冒险吧！"})
memory.save_context({"input": "今天的日程安排是什么？"}, {"output": f"{schedule}"})
```

```python
print(memory.load_memory_variables({})['history'])
```

###### 5.1.2 基于对话摘要缓存储存的对话链
基于上面的对话摘要缓存储存，新建一个对话链

```python
conversation = ConversationChain(llm=llm, memory=memory, verbose=True)
```

```python
conversation.predict(input="展示什么样的样例最好呢？")
```

```python
memory.load_memory_variables({})  # 摘要记录更新了
```

## 推荐学习资源

- [CoALA: Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427)
- [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
- [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)

## 关联技能点

→ `memory`、`memory`、`rag`、`vecdb`、`agent-framework`、`hallucination`

<!-- merge:memory -->

## 并入：跨会话持久记忆

### 技能概述

跨会话持久记忆让 Agent 在新会话中仍能记住用户偏好、项目事实、历史决策和程序性流程。它不是“把所有对话塞进向量库”，而是一个有写入、组织、检索、遗忘和纠错生命周期的系统。好的记忆系统要在“记住有用信息”与“不被陈旧/错误记忆污染”之间平衡。

主线是：**编码 → 组织 → 检索 → 使用 → 遗忘/纠错**。

```mermaid
flowchart TD
    C[会话/工具结果] --> E[编码: 事实/偏好/事件/流程]
    E --> O[组织: 图谱/索引/分层]
    O --> R[检索: 向量+BM25+图]
    R --> W[加权: 时近度×重要度×相关度]
    W --> A[注入上下文]
    A --> F[反馈与纠错]
    F --> O
    F --> X[遗忘/归档/失效]
```

### 记忆生命周期

| 阶段 | 关键问题 | 常见做法 |
| --- | --- | --- |
| 编码 | 什么值得记 | 显式偏好、稳定事实、决策、反复出现的流程 |
| 组织 | 如何存才易查 | 主题、实体、时间、因果链、摘要层级 |
| 检索 | 何时取什么 | 向量语义 + BM25 关键词 + 图关系 |
| 使用 | 如何避免误导 | 来源标注、置信度、冲突检测 |
| 遗忘 | 何时淡化或删除 | TTL、衰减、用户删除、取代关系 |
| 纠错 | 错误如何清理 | 级联溯源、版本化、人工确认 |

### 三路混合检索

1. **向量检索**：适合语义相似，“换个说法也能找到”；
2. **BM25**：适合精确术语、ID、错误码、产品名；
3. **图检索**：适合关系遍历，“这个项目的负责人是谁”“同一决策影响了哪些任务”。

融合方式可以是 RRF（Reciprocal Rank Fusion）或加权打分。排序信号包括：

`score = relevance × importance × recency × trust`

- relevance：当前查询与记忆内容匹配度；
- importance：业务价值、重复出现次数、用户显式标记；
- recency：时间衰减；
- trust：来源可信度与是否已被确认。

### 记忆类型

| 类型 | 内容 | 示例 |
| --- | --- | --- |
| 工作记忆 | 当前任务临时状态 | 还没提交的文件列表 |
| 情节记忆 | 某时某地发生的事 | 上周讨论过迁移方案 |
| 语义记忆 | 稳定事实与概念 | 用户偏好简洁回答 |
| 程序记忆 | 可复用流程/SOP | 发布流程、排障步骤 |
| 偏好记忆 | 风格与约束 | 不要使用某种格式 |

这是 CoALA 分类在 Agent 系统中的常见落地方式。

### 时态与失效治理

记忆最大的风险不是“忘了”，而是“记住了错的还不更新”：

- **被取代**：新地址替代旧地址，旧记忆应标记为 superseded；
- **陈旧**：超过有效期的技术栈、岗位、状态需降权；
- **幻觉污染**：模型生成的未确认事实不能与真实事实同权；
- **级联清理**：删除某条错误源记忆时，基于它生成的摘要和结论也要失效；
- **冲突保留**：无法判断新旧谁正确时保留冲突并询问用户，而不是静默覆盖。

时态知识图谱可给事实加 valid_from/valid_to；海马体式索引可用事件时间和语义相似性快速定位相关片段。

### 工程要点

- 写入门槛要高：不是所有对话都进长期记忆；
- 记录来源：来自用户、工具、文档还是模型推断；
- 给每条记忆可审计 ID，支持更新、删除和回滚；
- 检索结果注入上下文时压缩成短摘要，避免占满窗口；
- 对高风险记忆（权限、身份、支付偏好）必须二次确认；
- 评测召回率、准确率、陈旧率、冲突率和用户纠正次数。

### 面试追问链

1. **Q**：为什么长期记忆不能只靠向量库？
   **A**：向量库擅长语义相似，但不擅长精确术语、关系遍历、时间有效性和冲突治理。长期记忆需要向量、关键词、图结构和生命周期策略共同工作。

2. **Q**：怎样决定一条信息是否写入记忆？
   **A**：看稳定性、复用价值、用户显式意图和风险。一次性闲聊不写；偏好、稳定事实、决策和可复用流程才写；高风险信息需确认。

3. **Q**：如何处理旧记忆和新记忆冲突？
   **A**：用时间戳、来源可信度和取代关系判断。无法判断时保留冲突并向用户澄清，避免静默覆盖导致错误积累。

4. **Q**：什么是级联失效？
   **A**：一条源记忆被证明错误后，所有由它派生出的摘要、结论和索引也要失效或重算，否则错误会以“看起来独立证据”的形式继续影响系统。

5. **Q**：记忆检索如何避免污染上下文？
   **A**：限制条数、给来源和置信度、压缩摘要、按当前任务相关性过滤，并对低可信记忆要求二次验证。

### 推荐学习资源

- [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)
- [CoALA: Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427)
- [LangMem 文档](https://langchain-ai.github.io/langmem/)
- [MemGPT 论文](https://arxiv.org/abs/2310.08560)
- [RAG 综述](https://arxiv.org/abs/2312.10997)

### 关联技能点

→ `memory`、`long-ctx`、`data-pipeline`、`hallucination`、`agent-framework`、`bench-embodied`

<!-- merge:memory -->

## 并入：上下文窗口管理

### 技能概述

LLM 的上下文窗口是**有限且昂贵的资源**：放什么、放多少、怎么组织，直接决定输出质量。上下文工程有四操作：**写入**（把信息写进上下文/外部存储）、**选择**（检索相关信息放入）、**压缩**（浓缩历史，见 `ctx-compress`）、**隔离**（把信息放到上下文外，如工具/外部记忆按需取）。同时要防三类失效：**上下文污染**（错误信息进入并被反复引用）、**上下文干扰**（无关信息稀释注意力）、**上下文混淆**（多来源信息冲突/角色错乱）。窗口管理要处理预算分配、分段策略与溢出。

主线：**上下文的价值与成本 → 四操作 → 三类失效 → 预算/分段/溢出 → 评测**。

```mermaid
flowchart TD
    A[上下文窗口] --> B[四操作]
    B --> B1[写入 Write]
    B --> B2[选择 Select]
    B --> B3[压缩 Compress]
    B --> B4[隔离 Isolate]
    A --> C[三类失效]
    C --> C1[污染 Poisoning]
    C --> C2[干扰 Distraction]
    C --> C3[混淆 Confusion]
    A --> D[预算分配/分段/溢出]
    D --> E[高质量上下文]
```

### 上下文工程四操作

| 操作 | 含义 | 例子 |
| --- | --- | --- |
| 写入 | 把信息放进上下文或外部 | 写系统提示、记录状态到 memory |
| 选择 | 从外部检索相关信息放入 | RAG 检索、选相关文件（见 `mcp`） |
| 压缩 | 浓缩历史腾空间 | 摘要旧对话（见 `ctx-compress`） |
| 隔离 | 放到上下文外按需取 | 工具/数据库/子 Agent 独立上下文（见 `agent-skills` 渐进披露） |

核心思想：**上下文是稀缺注意力资源**，只放"当前任务必需、高质量"的信息，其余按需获取。

### 三类失效

- **上下文污染（poisoning）**：错误/恶意信息进入上下文后被模型当真相反复使用（如提示注入、错误中间结论，见 `agent-safety`）；
- **上下文干扰（distraction）**：无关信息太多稀释注意力，模型"迷失在中间"（lost in the middle），重要信息被忽略；
- **上下文混淆（confusion）**：多来源/多角色信息冲突或错位（如把工具返回当指令、把旧状态当当前）——与信任边界（见 `agent-safety`）、版本失效（见 `agent-handoff`）相关。

对策：信息分层与标记来源、关键约束置顶/置尾、信任边界清晰、版本/时间戳校验、及时清理错误。

### 预算分配与分段

- **预算分配**：系统提示（固定）、任务说明、检索内容、历史、输出预留，各占多少 token。输出要预留空间避免被截断；
- **分段策略**：长文档分块检索（RAG）、长任务拆阶段（每阶段独立上下文 + 摘要传递，见 `agent-framework`）；
- **优先级**：重要信息放开头/结尾（模型对中间注意力弱），关键约束可重复强调；
- **溢出处理**：超限触发压缩/丢弃低价值内容/检索式续接（见 `ctx-compress`）。

### 长上下文的正确认知

- 长上下文模型（128K+）能塞更多，但**不等于都有效**——注意力稀释、成本随长度升、"大海捞针"在中间位置表现差；
- 长上下文 vs RAG：前者简单但贵且未必准，后者精准需检索质量，二者结合（近期上下文 + 远期检索）；
- 位置外推（RoPE 插值等）扩展长度但可能影响精度（见 `ctx-compress` 的资源）。

### 面试追问链

1. **Q**：上下文工程四操作是什么？
   **A**：写入（把信息放进上下文/外部）、选择（检索相关信息放入）、压缩（浓缩历史腾空间）、隔离（放外部按需取）。核心是把上下文当稀缺注意力资源，只放必需的高质量信息。
2. **Q**：什么是上下文污染、干扰、混淆？
   **A**：污染是错误/恶意信息进入后被反复当真相；干扰是无关信息稀释注意力（lost in the middle）；混淆是多来源冲突/角色错位（如把工具返回当指令）。对策分别是校验来源、精简信息、明确信任边界与版本。
3. **Q**：长上下文模型是不是就不需要 RAG 了？
   **A**：不是。长上下文能塞更多但成本高、注意力稀释、中间位置检索差；RAG 精准但需要检索质量。实践中常结合：近期信息放上下文、远期海量信息用 RAG 按需检索。
4. **Q**：为什么要给输出预留上下文空间？
   **A**：上下文窗口含输入+输出。若输入占满，模型没有空间生成完整回答会被截断。预算分配时必须预留输出 token。

### 推荐学习资源

- [Effective Context Engineering for AI Agents (Anthropic)](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [Lost in the Middle 论文 (arXiv:2307.03172)](https://arxiv.org/abs/2307.03172)
- [Longformer 论文 (arXiv:2004.05150)](https://arxiv.org/abs/2004.05150)
- [RoPE 外推论文 (arXiv:2306.15595)](https://arxiv.org/abs/2306.15595)

### 关联技能点

→ `ctx-compress`、`prompt-eng`、`agent-handoff`、`agent-safety`、`agent-skills`、`llm-system`
