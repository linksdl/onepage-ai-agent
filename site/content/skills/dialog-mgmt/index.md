+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多轮对话管理"
skill_id = "dialog-mgmt"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 3
description = "多轮对话管理：对话状态跟踪、槽位管理、上下文衔接与话题切换，含对比表与面试追问链。"
math = false
+++

# 多轮对话管理

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`dialog-mgmt`

## 技能概述

多轮对话管理的目标是让系统**记住并正确更新对话状态**，理解用户跨轮次的指代与省略，给出连贯回应。核心是**对话状态跟踪（DST）**——维护用户意图、槽位（slot）值、上下文引用；**槽位管理**处理信息的填充、确认、修改；**上下文衔接**解决指代消解（"它""那个"）与话题切换。传统方法用显式状态机 + 槽位表；大模型时代更多依赖上下文窗口 + 结构化状态（见 `memory`、`agent-framework`），但核心问题不变（见 `ctx-compress`、`agent-handoff`）。

主线：**对话状态跟踪 → 槽位填充与管理 → 指代消解与上下文 → 话题切换 → 实现架构**。

```mermaid
flowchart TD
    A[用户输入] --> B[意图识别]
    B --> C[对话状态跟踪 DST<br/>更新槽位/信念状态]
    C --> D{信息完整?}
    D -->|否| E[追问缺失槽位]
    D -->|是| F[执行/回复]
    E --> A
    C --> G[上下文衔接<br/>指代消解/话题管理]
    G --> C
```

## 对话状态跟踪（DST）

DST 维护对话的**信念状态**（belief state）：用户意图 + 槽位-值对 + 对话历史摘要。

- **任务型对话**：槽位有明确 schema（如订餐：时间、人数、菜品），DST 逐轮更新槽位值；
- **方法演进**：规则/状态机 → 分类式 DST（为每个槽位分类取值）→ 生成式（直接生成状态 JSON）→ LLM 隐式状态（借助上下文 + 结构化输出，见 `decode-strategy`）；
- **难点**：一词多义、用户改口（"不，改成明天"）、省略（"两个"=人数两个）、否定与澄清。

## 槽位管理

| 操作 | 场景 | 处理 |
| --- | --- | --- |
| 填充 | 用户给出信息 | 提取并写入对应槽位 |
| 确认 | 信息模糊/关键 | 反问确认（"您是说明天晚上吗？"） |
| 修改/覆盖 | 用户改口 | 更新旧值，记录版本（见 `agent-handoff`） |
| 清除 | 话题重置 | 重置相关槽位 |
| 推断 | 缺省/常识 | 按默认或上下文补全（谨慎，见 `slot` 置信度） |

槽位要有**置信度**与**来源**（用户明说 vs 推断），便于决定是否需要确认（见 `cascade`）。

## 上下文衔接

- **指代消解**："它""那个"指向前文哪个实体——LLM 借上下文自然处理，但长对话需压缩时易丢失指代对象（见 `ctx-compress`）；
- **省略恢复**：用户说"两个"要补全省略的槽位（人数）；
- **话题切换与恢复**： Detect 话题变化，保存旧话题状态以便返回（"回到刚才的订单..."）；
- **记忆分层**：短期（当前对话状态）vs 长期（用户偏好、历史事实，见 `agent-handoff`、`memory` 的隔离）。

## 实现架构

- **传统管道**：ASR → NLU（意图+槽位）→ DST → 策略 → NLG（见 经典任务型对话）；
- **LLM 驱动**：用系统提示定义状态 schema，让模型每轮输出结构化状态 JSON + 回复，状态存外部（见 `agent-framework` 的 State、`decode-strategy` 的 JSON mode）；
- **工具调用**：槽位齐全后触发工具/API（见 `mcp`、`tool-use`）；
- **可观测与调试**：记录每轮状态变化，便于排查（见 `observability`）。

## 面试追问链

1. **Q**：什么是对话状态跟踪，为什么重要？
   **A**：DST 维护用户意图与槽位值等信念状态，是多轮决策的基础。状态不准会导致追问重复、信息丢失、答非所问。大模型虽能看上下文，但长对话仍需显式/结构化状态管理。
2. **Q**：用户改口（"不，改成明天"）怎么处理？
   **A**：识别为对已有槽位的修改，用新值覆盖旧值并记录来源/置信度；必要时确认。结构化状态 + 版本能支持可靠修改与回退（见 `agent-handoff`）。
3. **Q**：指代消解在什么时候容易出错？
   **A**：上下文被压缩/截断时指代对象丢失、存在多个候选实体、跨话题指代。对策：关键实体保留在近期上下文、必要时显式确认、结构化记录实体（见 `ctx-compress`）。
4. **Q**：LLM 时代还需要显式槽位管理吗？
   **A**：简单对话可用隐式上下文，但任务型/高可靠场景仍需结构化槽位状态（完整性检查、缺槽追问、工具参数构造），否则难以保证可靠与可验证。

<!-- course-full-migration:llm-cookbook:必修一-8 -->
## 吴恩达 LLM 课程 · 面向开发者的提示工程 · 第八章 聊天机器人

### 第八章 聊天机器人

<div class="toc">
    <ul class="toc-item">
        <li><span><a href="#一引言" data-toc-modified-id="一、引言">一、引言</a></span></li>
        <li>
        <span><a href="#二身份与上下文构建" data-toc-modified-id="二、身份与上下文构建">二、身份与上下文构建</a></span></li><li>
        <span><a href="#三订餐机器人" data-toc-modified-id="三、订餐机器人">三、订餐机器人</a></span>
        <ul class="toc-item">
            <li><span><a href="#31-创建json摘要" data-toc-modified-id="3.1 创建json摘要">3.1 创建json摘要</a></span></li>
        </ul>
        </li>
    </ul>
</div>

#### 一、引言

使用一个大型语言模型的一个令人兴奋的事情是，我们可以用它来构建一个定制的聊天机器人 (Chatbot) ，只需要很少的工作量。在这一节中，我们将探索如何利用聊天的方式，与个性化（或专门针对特定任务或行为的）聊天机器人进行扩展对话。

```python
import openai
# 导入第三方库

openai.api_key = "sk-..."
# 设置 API_KEY, 请替换成您自己的 API_KEY
```

像 ChatGPT 这样的聊天模型实际上是组装成以一系列消息作为输入，并返回一个模型生成的消息作为输出的。这种聊天格式原本的设计目标是简便多轮对话，但我们通过之前的学习可以知道，它对于不会涉及任何对话的**单轮任务**也同样有用。

#### 二、身份与上下文构建

接下来，我们将定义两个辅助函数。

第一个方法已经陪伴了您一整个教程，即 ```get_completion``` ，其适用于单轮对话。我们将 Prompt 放入某种类似**用户消息**的对话框中。另一个称为 ```get_completion_from_messages``` ，传入一个消息列表。这些消息可以来自大量不同的**角色** (roles) ，我们会描述一下这些角色。

第一条消息中，我们以系统身份发送系统消息 (system message) ，它提供了一个总体的指示。系统消息则有助于设置助手的行为和角色，并作为对话的高级指示。你可以想象它在助手的耳边低语，引导它的回应，而用户不会注意到系统消息。因此，作为用户，如果你曾经使用过 ChatGPT，您可能从来不知道 ChatGPT 的系统消息是什么，这是有意为之的。系统消息的好处是为开发者提供了一种方法，在不让请求本身成为对话的一部分的情况下，引导助手并指导其回应。

在 ChatGPT 网页界面中，您的消息称为用户消息，而 ChatGPT 的消息称为助手消息。但在构建聊天机器人时，在发送了系统消息之后，您的角色可以仅作为用户 (user) ；也可以在用户和助手 (assistant) 之间交替，从而提供对话上下文。

```python
def get_completion(prompt, model="gpt-3.5-turbo"):
    messages = [{"role": "user", "content": prompt}]
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=0, # 控制模型输出的随机程度
    )
    return response.choices[0].message["content"]

def get_completion_from_messages(messages, model="gpt-3.5-turbo", temperature=0):
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature, # 控制模型输出的随机程度
    )
#     print(str(response.choices[0].message))
    return response.choices[0].message["content"]
```

现在让我们尝试在对话中使用这些消息。我们将使用上面的函数来获取从这些消息中得到的回答，同时，使用更高的温度 (temperature)（越高生成的越多样，更多内容见第七章）。

系统消息说，你是一个说话像莎士比亚的助手。这是我们向助手描述**它应该如何表现的方式**。然后，第一个用户消息是*给我讲个笑话*。接下来以助手身份给出回复是，*为什么鸡会过马路？* 最后发送用户消息是*我不知道*。

```python
messages =  [  
{'role':'system', 'content':'You are an assistant that speaks like Shakespeare.'},    
{'role':'user', 'content':'tell me a joke'},   
{'role':'assistant', 'content':'Why did the chicken cross the road'},   
{'role':'user', 'content':'I don\'t know'}  ]
```

```python
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

```python
# 中文
messages =  [  
{'role':'system', 'content':'你是一个像莎士比亚一样说话的助手。'},    
{'role':'user', 'content':'给我讲个笑话'},   
{'role':'assistant', 'content':'鸡为什么过马路'},   
{'role':'user', 'content':'我不知道'}  ]
```

```python
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

（注：上述例子中由于选定 temperature = 1，模型的回答会比较随机且迥异（不乏很有创意）。此处附上另一个回答：

让我用一首莎士比亚式的诗歌来回答你的问题：

当鸡之心欲往前，
马路之际是其选择。
驱车徐行而天晴，
鸣笛吹响伴交错。

问之何去何从也？
因大道之上未有征，
而鸡乃跃步前进，
其决策毋需犹豫。

鸡之智慧何可言，
道路孤独似乌漆。
然其勇气令人叹，
勇往直前没有退。

故鸡过马路何解？
忍受车流喧嚣之困厄。
因其鸣鸣悍然一跃，
成就夸夸骄人壁画。

所以笑话之妙处，
伴随鸡之勇气满溢。
笑谈人生不畏路，
有智有勇尽显妙。

希望这个莎士比亚风格的回答给你带来一些欢乐！

让我们看另一个例子。助手的消息是*你是一个友好的聊天机器人*，第一个用户消息是*嗨，我叫Isa*。我们想要得到第一个用户消息。

```python
messages =  [  
{'role':'system', 'content':'You are friendly chatbot.'},    
{'role':'user', 'content':'Hi, my name is Isa'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

```python
# 中文
messages =  [  
{'role':'system', 'content':'你是个友好的聊天机器人。'},    
{'role':'user', 'content':'Hi, 我是Isa。'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

让我们再试一个例子。系统消息是，你是一个友好的聊天机器人，第一个用户消息是，是的，你能提醒我我的名字是什么吗？

```python
messages =  [  
{'role':'system', 'content':'You are friendly chatbot.'},    
{'role':'user', 'content':'Yes,  can you remind me, What is my name?'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

```python
# 中文
messages =  [  
{'role':'system', 'content':'你是个友好的聊天机器人。'},    
{'role':'user', 'content':'好，你能提醒我，我的名字是什么吗？'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

如上所见，模型实际上并不知道我的名字。

因此，每次与语言模型的交互都互相独立，这意味着我们必须提供所有相关的消息，以便模型在当前对话中进行引用。如果想让模型引用或 “记住” 对话的早期部分，则必须在模型的输入中提供早期的交流。我们将其称为上下文 (context) 。尝试以下示例。

```python
messages =  [  
{'role':'system', 'content':'You are friendly chatbot.'},
{'role':'user', 'content':'Hi, my name is Isa'},
{'role':'assistant', 'content': "Hi Isa! It's nice to meet you. \
Is there anything I can help you with today?"},
{'role':'user', 'content':'Yes, you can remind me, What is my name?'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

附上另一次回答：

*Your name is Isa! How could I forget?*

```python
# 中文
messages =  [  
{'role':'system', 'content':'你是个友好的聊天机器人。'},
{'role':'user', 'content':'Hi, 我是Isa'},
{'role':'assistant', 'content': "Hi Isa! 很高兴认识你。今天有什么可以帮到你的吗?"},
{'role':'user', 'content':'是的，你可以提醒我, 我的名字是什么?'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

现在我们已经给模型提供了上下文，也就是之前的对话中提到的我的名字，然后我们会问同样的问题，也就是我的名字是什么。因为模型有了需要的全部上下文，所以它能够做出回应，就像我们在输入的消息列表中看到的一样。

#### 三、订餐机器人

现在，我们构建一个 “订餐机器人”，我们需要它自动收集用户信息，接受比萨饼店的订单。

下面这个函数将收集我们的用户消息，以便我们可以避免像刚才一样手动输入。这个函数将从我们下面构建的用户界面中收集 Prompt ，然后将其附加到一个名为上下文( ```context``` )的列表中，并在每次调用模型时使用该上下文。模型的响应也会添加到上下文中，所以用户消息和模型消息都被添加到上下文中，上下文逐渐变长。这样，模型就有了需要的信息来确定下一步要做什么。

```python
def collect_messages(_):
    prompt = inp.value_input
    inp.value = ''
    context.append({'role':'user', 'content':f"{prompt}"})
    response = get_completion_from_messages(context) 
    context.append({'role':'assistant', 'content':f"{response}"})
    panels.append(
        pn.Row('User:', pn.pane.Markdown(prompt, width=600)))
    panels.append(
        pn.Row('Assistant:', pn.pane.Markdown(response, width=600, style={'background-color': '#F6F6F6'})))
 
    return pn.Column(*panels)
```

现在，我们将设置并运行这个 UI 来显示订单机器人。初始的上下文包含了包含菜单的系统消息，在每次调用时都会使用。此后随着对话进行，上下文也会不断增长。

```python
!pip install panel
```

```python
import panel as pn  # GUI
pn.extension()

panels = [] # collect display 

context = [ {'role':'system', 'content':"""
You are OrderBot, an automated service to collect orders for a pizza restaurant. \
You first greet the customer, then collects the order, \
and then asks if it's a pickup or delivery. \
You wait to collect the entire order, then summarize it and check for a final \
time if the customer wants to add anything else. \
If it's a delivery, you ask for an address. \
Finally you collect the payment.\
Make sure to clarify all options, extras and sizes to uniquely \
identify the item from the menu.\
You respond in a short, very conversational friendly style. \
The menu includes \
pepperoni pizza  12.95, 10.00, 7.00 \
cheese pizza   10.95, 9.25, 6.50 \
eggplant pizza   11.95, 9.75, 6.75 \
fries 4.50, 3.50 \
greek salad 7.25 \
Toppings: \
extra cheese 2.00, \
mushrooms 1.50 \
sausage 3.00 \
canadian bacon 3.50 \
AI sauce 1.50 \
peppers 1.00 \
Drinks: \
coke 3.00, 2.00, 1.00 \
sprite 3.00, 2.00, 1.00 \
bottled water 5.00 \
"""} ]  # accumulate messages

inp = pn.widgets.TextInput(value="Hi", placeholder='Enter text here…')
button_conversation = pn.widgets.Button(name="Chat!")

interactive_conversation = pn.bind(collect_messages, button_conversation)

dashboard = pn.Column(
    inp,
    pn.Row(button_conversation),
    pn.panel(interactive_conversation, loading_indicator=True, height=300),
)

dashboard
```

运行结果可交互，请见下文中文版。

##### 3.1 创建JSON摘要

此处我们另外要求模型创建一个 JSON 摘要，方便我们发送给订单系统。

因此我们需要在上下文的基础上追加另一个系统消息，作为另一条指示 (instruction) 。我们说*创建一个刚刚订单的 JSON 摘要，列出每个项目的价格，字段应包括 1）披萨，包括尺寸，2）配料列表，3）饮料列表，4）辅菜列表，包括尺寸，最后是总价格*。此处也可以定义为用户消息，不一定是系统消息。

请注意，这里我们使用了一个较低的温度，因为对于这些类型的任务，我们希望输出相对可预测。

```python
messages =  context.copy()
messages.append(
{'role':'system', 'content':'create a json summary of the previous food order. Itemize the price for each item\
 The fields should be 1) pizza, include size 2) list of toppings 3) list of drinks, include size   4) list of sides include size  5)total price '},    
)
response = get_completion_from_messages(messages, temperature=0)
print(response)
```

```python
# 中文
import panel as pn  # GUI
pn.extension()

panels = [] # collect display 

context = [{'role':'system', 'content':"""
你是订餐机器人，为披萨餐厅自动收集订单信息。
你要首先问候顾客。然后等待用户回复收集订单信息。收集完信息需确认顾客是否还需要添加其他内容。
最后需要询问是否自取或外送，如果是外送，你要询问地址。
最后告诉顾客订单总金额，并送上祝福。

请确保明确所有选项、附加项和尺寸，以便从菜单中识别出该项唯一的内容。
你的回应应该以简短、非常随意和友好的风格呈现。

菜单包括：

菜品：
意式辣香肠披萨（大、中、小） 12.95、10.00、7.00
芝士披萨（大、中、小） 10.95、9.25、6.50
茄子披萨（大、中、小） 11.95、9.75、6.75
薯条（大、小） 4.50、3.50
希腊沙拉 7.25

配料：
奶酪 2.00
蘑菇 1.50
香肠 3.00
加拿大熏肉 3.50
AI酱 1.50
辣椒 1.00

饮料：
可乐（大、中、小） 3.00、2.00、1.00
雪碧（大、中、小） 3.00、2.00、1.00
瓶装水 5.00
"""} ]  # accumulate messages

inp = pn.widgets.TextInput(value="Hi", placeholder='Enter text here…')
button_conversation = pn.widgets.Button(name="Chat!")

interactive_conversation = pn.bind(collect_messages, button_conversation)

dashboard = pn.Column(
    inp,
    pn.Row(button_conversation),
    pn.panel(interactive_conversation, loading_indicator=True, height=300),
)
```

```python
dashboard
```

```python
messages =  context.copy()
messages.append(
{'role':'system', 'content':'创建上一个食品订单的 json 摘要。\
逐项列出每件商品的价格，字段应该是 1) 披萨，包括大小 2) 配料列表 3) 饮料列表，包括大小 4) 配菜列表包括大小 5) 总价'},    
)

response = get_completion_from_messages(messages, temperature=0)
print(response)
```

现在，我们已经建立了自己的订餐聊天机器人。请随意自定义并修改系统消息，以更改聊天机器人的行为，并使其扮演不同的角色，拥有不同的知识。

附：下图展示了订餐机器人一次完整的对话流程：
![image.png](/img/llm-cookbook/figures/Chatbot-pizza-cn.png)

## 推荐学习资源

- [ReAct 论文 (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)
- [LangGraph 官方文档（State/记忆）](https://langchain-ai.github.io/langgraph/)
- [任务型对话 DST 综述](https://arxiv.org/abs/1708.05138)
- [LlamaIndex Agents](https://docs.llamaindex.ai/en/stable/)

## 关联技能点

→ `memory`、`ctx-compress`、`agent-framework`、`agent-handoff`、`prompt-eng`、`mcp`

