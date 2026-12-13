+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "低代码 Agent 平台"
skill_id = "agent-lowcode"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 7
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

<!-- course-full-migration:llm-cookbook:选修-Building Generative-6 -->
## 吴恩达 LLM 课程 · 使用 Gradio 构建生成式 AI 应用 · 第六章 与任何大语言模型聊天! 💬

### 第六章 与任何大语言模型聊天! 💬

在最后这一课中，我们将构建一个与开源 LLM 聊天的应用程序。我们将使用最好的开源模型之一，Falcon 40B。

我们将使用开源 LLM 构建一个聊天机器人应用程序。你可能已经用 ChatGPT 聊过天了，但运行它不仅成本高昂，交互的模式还较为死板。自定义 LLM 可以在本地运行，在自己的数据中进行微调，或者在云上运行，成本更低。在本课中，我们将使用运行 "falcon-40B-Instruct "的推理端点。

使用文本生成推理库在本地运行很方便。当然，也可以使用 Gradio 创建接口。Gradio 是基于 API 的 LLM，因此不仅支持开源的当然，你也可以使用 Gradio 为基于 API 的 LLM 创建接口，所以不仅仅是开源 LLM。但在本课程中，我们将重点介绍开源 LLM Falcon 40B。

加载 HF API 密钥和相关 Python 库

```python
# 导入必要的库
import os                # 用于操作系统相关的操作，例如读取环境变量
import io                # 用于处理流式数据（例如文件流）
import IPython.display   # 用于在IPython环境中显示数据，例如图片
from PIL import Image    # 用于处理图像数据
import base64            # 用于处理base64编码，通常用于编码图像数据
import requests          # 用于进行HTTP请求，例如GET和POST请求

# 设置请求的默认超时时间为60秒
requests.adapters.DEFAULT_TIMEOUT = 60

# 导入dotenv库的函数
# dotenv允许您从.env文件中读取环境变量
# 这在开发时特别有用，可以避免将敏感信息（如API密钥）硬编码到代码中
from dotenv import load_dotenv, find_dotenv

# 寻找.env文件并加载它的内容
# 这允许您使用os.environ来读取在.env文件中设置的环境变量
_ = load_dotenv(find_dotenv())

# 从环境变量中读取'HF_API_KEY'并将其存储在hf_api_key变量中
hf_api_key = os.environ['HF_API_KEY']
```

我们在这里设置token和辅助函数。你可以看到，在这里我们使用了不同的库。我们使用的是文本生成库，这是一个用于处理开源 LLM 的精简库，可以让你同时加载 API（就像我们在这里做的一样），也可以在本地运行你自己的 LLM。

```python
# 助手函数

# 导入必要的库
import requests        # 用于进行HTTP请求
import json            # 用于处理JSON数据

# 导入自定义模块中的Client类
# 假设这个类是用于与FalcomLM-instruct端点通信的
from text_generation import Client

# 使用os.environ从环境变量中获取'HF_API_FALCOM_BASE'的值，这应该是FalcomLM的基础URL
# 使用hf_api_key作为身份验证的一部分创建一个客户端实例
# 设置请求超时时间为120秒
client = Client(os.environ['HF_API_FALCOM_BASE'], 
                headers={"Authorization": f"Basic {hf_api_key}"}, 
                timeout=120)
```

#### 建立一个应用程序，与任何LLM聊天！

这里我们将使用一个 [推理端点](https://huggingface.co/inference-endpoints) 来调用 `falcon-40b-instruct` ,  其在[🤗 开源LLM榜单](https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard)上名列前茅。

如果要本地调用它, 可以使用 [Transformers 库](https://huggingface.co/docs/transformers/index) 或者 [文本生成推理库](https://github.com/huggingface/text-generation-inference) 

```python
# 设置一个中文提示，该提示将被送到模型中用于生成文本
prompt_chinese = "数学是被发明还是被发现的？"

# 调用client的generate方法
# 使用先前设置的中文提示 prompt_chinese 
# max_new_tokens 参数用于限制生成的文本长度
# 然后从返回的结果中获取生成的文本
client.generate(prompt_chinese, max_new_tokens=256).generated_text
```

```python
prompt = "Has math been invented or discovered?"
client.generate(prompt, max_new_tokens=256).generated_text
```

在第 2 课中，我们使用了一个非常简单的 Gradio 界面，它有一个文本框输入和一个输出。在这里，我们也可以用类似的方式与 LLM 聊天。再次复制我们的prompt。在这里，我们可以决定需要多少token。这就是非常简单地向 LLM 提问的方法。但我们还是不能聊天，因为如果你再问一个后续问题，它就无法理解或保留上下文。

```python
# 回到第 2 课，时间过得真快！
# 导入所需的库
import gradio as gr  # 用于创建Web界面
import os  # 用于与操作系统交互，如读取环境变量

# 定义一个函数来根据输入生成文本
def generate(input, slider):
    # 使用预定义的client对象的generate方法，从输入生成文本
    # slider的值限制生成的token的数量
    output = client.generate(input, max_new_tokens=slider).generated_text
    return output  # 返回生成的文本

# 创建一个Web界面
# 输入：一个文本框和一个滑块
# 输出：一个文本框显示生成的文本
demo = gr.Interface(
    fn=generate, 
    inputs=[
        gr.Textbox(label="Prompt"),  # 文本输入框
        gr.Slider(label="Max new tokens", value=20,  maximum=1024, minimum=1)  # 滑块用于选择生成的token的最大数量
    ], 
    outputs=[gr.Textbox(label="Completion")]  # 显示生成文本的文本框
)

# 关闭可能已经启动的任何先前的gradio实例
gr.close_all()

# 启动Web界面
# 使用环境变量PORT1作为服务器的端口号
demo.launch(share=True, server_port=int(os.environ['PORT1']))
```

因此，基本上我们要做的是，向模型发送我们之前的问题、它自己的回答以及后续问题。但建立所有这些都有点麻烦。这就是 Gradio 聊天机器人组件的作用所在，因为它允许我们简化向模型发送对话历史记录的过程。

因此，我们要解决这个问题。为此，我们将引入一个新的 Gradio 组件--Gradio Chatbot。

![math](/img/llm-cookbook/images/选修-Building%20Generative%20AI%20Applications%20with%20Gradio/ch06_math.png)

#### 使用 `gr.Chatbot()` 来助力!

让我们开始使用 Gradio Chatbot 组件。这里实例化了一个带有文本框提示和提交按钮的 Gradle ChatBot 组件，是一个非常简单的用户界面。但我们现在还不是在和 LLM 聊天。

只需随机选择三个预设回复，然后将我的信息和机器人的信息添加到聊天记录中。所以在这里，你可以看到我可以说任何话，它基本上会随机查看这三个回复。

```python
# 导入random库，用于随机选择消息
import random
import gradio as gr  # 用于创建Web界面
import os  # 用于与操作系统交互，如读取环境变量

# 定义机器人的响应函数
def respond(message, chat_history):
    # 随机选择一个中文回复
    bot_message_chinese = random.choice(["告诉我更多信息", 
                                         "酷，但我不感兴趣", 
                                         "嗯，那好吧"])
    
    # 随机选择一个英文回复 (此回复未在界面中使用)
    bot_message = random.choice(["Tell me more about it", 
                                 "Cool, but I'm not interested", 
                                 "Hmmmm, ok then"]) 
    
    # 将用户的消息和机器人的中文回复添加到聊天历史记录中
    chat_history.append((message, bot_message_chinese))
    
    # 返回一个空字符串和更新后的聊天历史记录
    return "", chat_history

# 使用gr.Blocks()上下文管理器来定义用户界面
with gr.Blocks() as demo:
    # 定义一个聊天机器人窗口，高度为240
    chatbot = gr.Chatbot(height=240) 
    # 定义一个用户输入消息的文本框
    msg = gr.Textbox(label="Prompt")
    # 定义一个提交按钮
    btn = gr.Button("Submit")
    # 定义一个清除文本框和聊天窗口内容的按钮
    clear = gr.ClearButton(components=[msg, chatbot], value="Clear console")

    # 当用户点击提交按钮时，调用响应函数
    btn.click(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    # 当用户在文本框中按下Enter键时，也调用响应函数
    msg.submit(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])

# 关闭可能已经启动的任何先前的gradio实例
gr.close_all()

# 启动Web界面
# 使用环境变量PORT2作为服务器的端口号
demo.launch(share=True, server_port=int(os.environ['PORT2']))
```

![math_with_template](/img/llm-cookbook/images/选修-Building%20Generative%20AI%20Applications%20with%20Gradio/ch06_math_with_template.png)

我们必须格式化聊天prompt。此处正在定义这个格式化聊天prompt函数。
在这里，我们要做的就是使其包含聊天历史记录，这样 LLM 就能知道上下文。
但这还不够。我们还需要告诉它，哪些信息来自用户，哪些信息来自 LLM 本身，也就是我们正在调用的助手。
因此，我们设置了格式聊天prompt功能，在聊天记录的每一轮中，都包含一条用户信息和一条助手信息，以便我们的模型能准确回答后续问题。
现在，我们要将格式化的prompt传递给我们的 API。

```python
# 定义一个函数，用于格式化聊天提示。
def format_chat_prompt(message, chat_history):
    # 初始化一个空字符串，用于存放格式化后的聊天提示。
    prompt = ""
    # 遍历聊天历史记录。
    for turn in chat_history:
        # 从聊天记录中提取用户和机器人的消息。
        user_message, bot_message = turn
        # 更新提示，加入用户和机器人的消息。
        prompt = f"{prompt}\nUser: {user_message}\nAssistant: {bot_message}"
    # 将当前的用户消息也加入到提示中，并预留一个位置给机器人的回复。
    prompt = f"{prompt}\nUser: {message}\nAssistant:"
    # 返回格式化后的提示。
    return prompt

# 定义一个函数，用于生成机器人的回复。
def respond(message, chat_history):
    # 调用上面的函数，将用户的消息和聊天历史记录格式化为一个提示。
    formatted_prompt = format_chat_prompt(message, chat_history)
    # 使用client对象的generate方法生成机器人的回复（注意：client对象在此代码中并未定义）。
    bot_message = client.generate(formatted_prompt,
                                  max_new_tokens=1024,
                                  stop_sequences=["\nUser:", ""]).generated_text
    # 将用户的消息和机器人的回复加入到聊天历史记录中。
    chat_history.append((message, bot_message))
    # 返回一个空字符串和更新后的聊天历史记录（这里的空字符串可以替换为真正的机器人回复，如果需要显示在界面上）。
    return "", chat_history

# 下面的代码是设置Gradio界面的部分。

# 使用Gradio的Blocks功能定义一个代码块。
with gr.Blocks() as demo:
    # 创建一个Gradio聊天机器人组件，设置其高度为240。
    chatbot = gr.Chatbot(height=240) 
    # 创建一个文本框组件，用于输入提示。
    msg = gr.Textbox(label="Prompt")
    # 创建一个提交按钮。
    btn = gr.Button("Submit")
    # 创建一个清除按钮，用于清除文本框和聊天机器人组件的内容。
    clear = gr.ClearButton(components=[msg, chatbot], value="Clear console")

    # 设置按钮的点击事件。当点击时，调用上面定义的respond函数，并传入用户的消息和聊天历史记录，然后更新文本框和聊天机器人组件。
    btn.click(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    # 设置文本框的提交事件（即按下Enter键时）。功能与上面的按钮点击事件相同。
    msg.submit(respond, inputs=[msg, chatbot], outputs=[msg, chatbot]) 

# 关闭所有已经存在的Gradio实例。
gr.close_all()
# 启动新的Gradio应用，设置分享功能为True，并使用环境变量PORT3指定服务器端口。
demo.launch(share=True, server_port=int(os.environ['PORT3']))
```

![animal](/img/llm-cookbook/images/选修-Building%20Generative%20AI%20Applications%20with%20Gradio/ch06_animal.png)

![animal_in_context](/img/llm-cookbook/images/选修-Building%20Generative%20AI%20Applications%20with%20Gradio/ch06_animal_in_context.png)

现在，我们的聊天机器人应该可以回答后续问题了。
我们可以看到，我们向它发送了上下文。我们向它发送了信息，然后要求它完成。一旦我们进入另一个迭代循环，我们就会向它发送我们的整个上下文，然后要求它完成。这很酷。但是，如果我们一直这样迭代下去，那么模型在一次对话中所能接受的信息量就会达到极限，因为我们总是给它越来越多的之前对话的内容。

为了让模型发挥最大作用，我们可以在这里将最大token数`max_new_tokens`设置为 1024、 这是我们在 API 中运行的硬件条件下，该模型所能接受的最大值。

可以尝试以下prompt：
1. 哪些动物生活在热带草原？
2. 这之中哪种动物最强壮？

这里，我们创建了一个简单但功能强大的用户界面，用于与LLM聊天。如果需要进一步Gradio 所能提供的最佳功能，我们可以创建一个包含更多功能的用户界面。

##### 添加其他高级功能

```python
# 定义一个函数，用于格式化聊天提示。
def format_chat_prompt(message, chat_history, instruction):
    # 初始化提示，加入系统指令。
    prompt = f"System:{instruction}"
    # 遍历聊天历史记录。
    for turn in chat_history:
        # 从聊天记录中提取用户和机器人的消息。
        user_message, bot_message = turn
        # 更新提示，加入用户和机器人的消息。
        prompt = f"{prompt}\nUser: {user_message}\nAssistant: {bot_message}"
    # 将当前的用户消息也加入到提示中，并预留一个位置给机器人的回复。
    prompt = f"{prompt}\nUser: {message}\nAssistant:"
    # 返回格式化后的提示。
    return prompt

# 定义一个函数，用于生成机器人的回复。
def respond(message, chat_history, instruction, temperature=0.7):
    # 调用上面的函数，将用户的消息、聊天历史记录和系统指令格式化为一个提示。
    prompt = format_chat_prompt(message, chat_history, instruction)
    # 更新聊天历史记录，先加入用户的消息（机器人的回复部分先为空）。
    chat_history = chat_history + [[message, ""]]
    # 使用client对象的generate_stream方法生成机器人的回复（注意：client对象在此代码中并未定义）。
    stream = client.generate_stream(prompt,
                                    max_new_tokens=1024,
                                    stop_sequences=["\nUser:", ""], 
                                    temperature=temperature)  # 设置生成回复的温度，决定回复的随机性。
    acc_text = ""
    # 使用流式处理获取机器人的回复。
    for idx, response in enumerate(stream):
        text_token = response.token.text

        # 如果有任何详情信息，直接返回。
        if response.details:
            return

        # 如果是第一个令牌并且它以空格开始，则去除该空格。
        if idx == 0 and text_token.startswith(" "):
            text_token = text_token[1:]

        # 累积生成的文本。
        acc_text += text_token
        # 更新最后一轮的聊天记录。
        last_turn = list(chat_history.pop(-1))
        last_turn[-1] += acc_text
        chat_history = chat_history + [last_turn]
        yield "", chat_history
        acc_text = ""

# 设置Gradio界面部分。
with gr.Blocks() as demo:
    # 创建一个Gradio聊天机器人组件，并设置其高度。
    chatbot = gr.Chatbot(height=240)
    # 创建一个文本框组件，用于输入提示。
    msg = gr.Textbox(label="Prompt")
    # 创建一个可折叠组件，用于显示高级选项。
    with gr.Accordion(label="Advanced options", open=False):
        # 在可折叠组件内创建一个文本框，用于输入系统消息。
        system = gr.Textbox(label="System message", lines=2, value="一段用户和基于大语言模型的法律助手的对话. 助手会给出真实且有帮助的回答.")
        # 创建一个滑块，用于调整回复的温度。
        temperature = gr.Slider(label="temperature", minimum=0.1, maximum=1, value=0.7, step=0.1)
    # 创建一个提交按钮。
    btn = gr.Button("Submit")
    # 创建一个清除按钮，用于清除文本框和聊天机器人组件的内容。
    clear = gr.ClearButton(components=[msg, chatbot], value="Clear console")

    # 设置按钮的点击事件。当点击时，调用上面定义的respond函数，并传入用户的消息、聊天历史记录和系统消息，然后更新文本框和聊天机器人组件。
    btn.click(respond, inputs=[msg, chatbot, system], outputs=[msg, chatbot])
    # 设置文本框的提交事件（即按下Enter键时）。功能与上面的按钮点击事件相同。
    msg.submit(respond, inputs=[msg, chatbot, system], outputs=[msg, chatbot])
```

![law_1](/img/llm-cookbook/images/选修-Building%20Generative%20AI%20Applications%20with%20Gradio/ch06_law_1.png)

![law_2](/img/llm-cookbook/images/选修-Building%20Generative%20AI%20Applications%20with%20Gradio/ch06_law_2.png)

![law_3](/img/llm-cookbook/images/选修-Building%20Generative%20AI%20Applications%20with%20Gradio/ch06_law_3.png)

在这里，我们有高级选项，包括系统消息，它可以设置 LLM 与你聊天的模式。
因此，在系统消息中，你可以说，例如，你是一个乐于助人的助手，或者你可以给它一个特定的语气，一个特定的语调，
你希望它更有趣一点，更严肃一点，你真的可以反复调试系统消息提示，看看它对你的消息有什么影响。

有些人甚至会想给 LLM 一个角色，比如你是一个提供法律建议的律师，或者你是一个提供医疗建议的医生，
但要注意的是，众所周知，LLM 会以一种听起来很真实的方式提供虚假信息。
因此，尽管使用Falcon 40B 进行实验和探索会很有趣，但在现实世界的应用场景中，必须为此类使用案例制定进一步的保障措施。

还有其他高级参数，比如这里的温度。
温度基本上就是你希望模型的变化程度。因此，如果将温度设为零，模型就会倾向于始终对相同的输入做出相同的反应。
所以同样的问题，同样的答案。温度越高，信息的变化就越多。但如果温度过高，它就会开始给出无意义的答案。
因此，0.7 是一个不错的默认参数，但我们鼓励你多做尝试。

除此之外，这个用户界面还能让我们进行流式传输回复。
它逐个token发送，我们可以看到它实时完成。因此，我们不需要等到整个答案都准备好了。在这里，我们可以看到它是如何完成的。如果你不理解这里的所有内容，也不用担心，因为我们的目的是用一个非常完整的用户界面来结束课程，并提供LLM方面的所有功能。

在格式聊天提示中，也就是我们之前使用的功能中，我们添加了一个新元素，那就是系统指令。因此，在开始用户助手对话之前，我们在系统顶部添加了一个指令。因此，基本上在发送给模型的每条信息的开头，都会有我们设置的系统信息。在这里，我们调用文本生成库的`generate_stream`函数。而 `generate_stream`函数的作用就是逐个生成响应标记。因此，在这个循环中，发生的事情就是按标记生成响应标记，将其添加到聊天记录中，然后将其返回给函数。

```python
# 关闭可能已经启动的任何先前的gradio实例
gr.close_all()
```

<!-- course-full-migration:llm-cookbook:选修-Building Generative-2 -->
## 吴恩达 LLM 课程 · 使用 Gradio 构建生成式 AI 应用 · 第二章 图片总结应用 🖼️📝

### 第二章 图片总结应用 🖼️📝

加载HF API密钥和相关Python库

```python
import os
import io
import IPython.display
from PIL import Image
import base64 
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
```

```python
# Helper functions
import requests, json

#Image-to-text endpoint
def get_completion(inputs, parameters=None, ENDPOINT_URL=os.environ['HF_API_ITT_BASE']): 
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST",
                                ENDPOINT_URL,
                                headers=headers,
                                data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))
```

#### 一、构建一个图片标题App 

在这里，我们使用一个[Inference Endpoint](https://huggingface.co/inference-endpoints)用于“Salesforce/blip-image-caption-base”一个14M参数的图面总结模型。

如果在本地运行而不是从API，代码需要稍作修改。同学们可以查看[Pipelines](https://huggingface.co/docs/transformers/main_classes/pipelines)文档页面。

此处笔者选择使用本地模型，模型下载地址：https://huggingface.co/Salesforce/blip-image-captioning-base

```python
# 导入所需的库
from transformers import pipeline

# 创建一个图像描述生成的pipeline，使用预训练模型"Salesforceblip-image-captioning-base"
get_completion = pipeline("image-to-text", model="Salesforceblip-image-captioning-base")

# 定义一个函数用于生成图像描述
def generate_image_caption(input):
    # 使用pipeline生成图像描述
    output = get_completion(input)
    # 返回生成的图像描述
    return output[0]['generated_text']
```

这是一个免费的图片网站（需要一点点magic~）: https://free-images.com/

```python
# # 图像URL
image_url = "https://free-images.com/sm/9596/dog_animal_greyhound_983023.jpg"
# # 显示图像
display(IPython.display.Image(url=image_url))
# 创建图像描述生成的pipeline，使用预训练模型"Salesforceblip-image-captioning-base"
get_completion(image_url)
```

#### 二、图片标题APP `gr.Interface()`

##### 2.1 参数解析

- fn=captioner: 这是用于处理输入的函数，即图像描述生成函数 captioner。
- inputs=[gr.Image(label="Upload image", type="pil")]: 这定义了输入部分。使用 gr.Image 部件来允许用户上传图像，label 参数设置了输入部件的标签，type 参数指定输入类型为PIL图像。
- outputs=[gr.Textbox(label="Caption")]: 这定义了输出部分。使用 gr.Textbox 部件来显示生成的图像描述，label 参数设置了输出部件的标签。
- title="Image Captioning with BLIP": 这是界面的标题，将显示在界面的顶部。
- description="Caption any image using the BLIP model": 这是界面的描述，提供有关界面功能的更多信息。
- allow_flagging="never": 这设置了不允许标记内容，确保不会显示标记不恰当内容的选项。
- examples=[...]: 这提供了一组示例图像文件名，用于展示界面功能。用户可以从这些示例中选择图像来查看生成的描述。

```python
# 导入所需的库
import gradio as gr
import io
import base64

# 将PIL图像转换为base64编码的字符串
def image_to_base64_str(pil_image):
    byte_arr = io.BytesIO()
    pil_image.save(byte_arr, format='PNG')
    byte_arr = byte_arr.getvalue()
    return str(base64.b64encode(byte_arr).decode('utf-8'))

# 图像描述生成函数，类似于之前定义的函数
def captioner(image):
    # 将上传的图像转换为base64字符串
    base64_image = image_to_base64_str(image)
    # 使用图像描述生成的pipeline生成图像描述
    result = get_completion(base64_image)
    return result[0]['generated_text']

# 关闭之前的Gradio界面（如果有的话）
gr.close_all()

# 创建Gradio界面，接受上传的图像并显示描述
demo = gr.Interface(
    fn=captioner,  # 指定用于处理输入的函数
    inputs=[gr.Image(label="Upload image", type="pil")],  # 输入部分的设置，允许上传图像
    outputs=[gr.Textbox(label="Caption")],  # 输出部分的设置，显示生成的图像描述
    title="Image Captioning with BLIP",  # 界面标题
    description="Caption any image using the BLIP model",  # 界面描述
    allow_flagging="never",  # 设置不允许标记内容
)

# 启动共享模式的界面，允许其他用户访问
demo.launch(share=True)
```

![image.png](/img/llm-cookbook/att/025.png)

```python
gr.close_all()
```

<!-- course-full-migration:llm-cookbook:选修-Building Generative-3 -->
## 吴恩达 LLM 课程 · 使用 Gradio 构建生成式 AI 应用 · 第三章 用一个简单的界面完成NLP任务 🗞️

### 第三章 用一个简单的界面完成NLP任务 🗞️

加载HF API密钥和相关Python库

```python
import os
import io
from IPython.display import Image, display, HTML
from PIL import Image
import base64 
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
```

#### 一、选择使用api在线服务
您可以选择在线调用api的方式，所以首先，我们要设置我们的API密钥，然后我们将设置我们的带摘要功能的助手函数。在这里，我们有一个用于推理端点API的端点，它将使用课程上设置的API密钥工作，该API基本上调用一个函数，如下所示。

```python
# 导入一些必要的包
import requests, json

#总结函数
def get_completion(inputs, parameters=None,ENDPOINT_URL=os.environ['HF_API_SUMMARY_BASE']): 
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST",
                                ENDPOINT_URL, headers=headers,
                                data=json.dumps(data)
                               )
    return json.loads(response.content.decode("utf-8"))
```

#### 二、构建一个文本摘要应用程序

同学们也可以选择本地部署模型，模型下载地址：https://huggingface.co/sshleifer/distilbart-cnn-12-6

```python
# 导入所需的库
from transformers import pipeline

# 创建一个文本摘要生成的pipeline，使用预训练模型"sshleiferdistilbart-cnn-12-6"
get_completion = pipeline("summarization", model="sshleiferdistilbart-cnn-12-6")

# 定义一个函数用于生成文本摘要
def summarize(input):
    # 使用pipeline生成文本摘要
    output = get_completion(input)
    # 提取摘要文本并返回
    return output[0]['summary_text']
```

```python
# pprint包可以更好的展示json格式的内容
import pprint

text_en = '''The tower is 324 metres (1,063 ft) tall, about the same height
        as an 81-storey building, and the tallest structure in Paris. 
        Its base is square, measuring 125 metres (410 ft) on each side. 
        During its construction, the Eiffel Tower surpassed the Washington 
        Monument to become the tallest man-made structure in the world,
        a title it held for 41 years until the Chrysler Building
        in New York City was finished in 1930. It was the first structure 
        to reach a height of 300 metres. Due to the addition of a broadcasting 
        aerial at the top of the tower in 1957, it is now taller than the 
        Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the 
        Eiffel Tower is the second tallest free-standing structure in France 
        after the Millau Viaduct.'''

pprint.pprint(get_completion(text_en))
```

```python
# pprint包可以更好的展示json格式的内容
import pprint

# 这个模型对中文的支持并没有英文好，所以大家知道这个函数的作用是总结就好。
text_zh = '''这座塔高324米（1,063英尺），与一座81层楼高的建筑物大致相同高度，
            是巴黎最高的建筑物。其底座呈正方形，每边长125米（410英尺）。
            在建造过程中，埃菲尔铁塔超越了华盛顿纪念碑，成为世界上最高的人造结构，
            这个称号保持了41年，直到纽约市的克莱斯勒大厦于1930年完工。
            它是第一个达到300米高度的建筑物。由于在塔顶增加了一个广播天线，
            它比克莱斯勒大厦高出5.2米（17英尺）。不包括发射器在内，
            埃菲尔铁塔是法国第二高的独立结构，仅次于米洛高架桥。'''

pprint.pprint(get_completion(text_zh))
```

##### 2.1 开始学习 Gradio `gr.Interface` 

###### 2.1.1 如何让grido在本地运行?
如果你想在本地运行代码，代码将非常类似。只需在launch方法中删除所有参数即可。

```py
demo.launch()
```

```python
# 导入所需的库
import gradio as gr

# 定义生成文本摘要的函数
def summarize(input):
    output = get_completion(input)  # 使用之前定义的文本摘要生成函数
    return output[0]['summary_text']

# 关闭所有之前的Gradio界面（如果有的话）
gr.close_all()

# 创建Gradio界面
demo = gr.Interface(fn=summarize, inputs="text", outputs="text")

# 启动界面
demo.launch()
```

![image.png](/img/llm-cookbook/att/026.png)

也可以添加' demo.launch(share=True) '来创建一个公共链接，以便与朋友分享。

- fn=summarize: 这是要应用于用户输入的函数，即生成文本摘要的函数。
- inputs=[gr.Textbox(label="Text to summarize", lines=6)]: 这定义了用户输入的部分。gr.Textbox 创建一个文本框，label 参数用于显示文本框前面的标签，lines 参数定义文本框的行数。
- outputs=[gr.Textbox(label="Result", lines=3)]: 这定义了输出部分。与输入类似，这里使用文本框来显示摘要的结果。
- title="Text summarization with distilbart-cnn": 这是界面的标题，将显示在界面的顶部。
- description="Summarize any text using the shleifer/distilbart-cnn-12-6 model under the hood!": 这是界面的描述，提供有关界面功能的更多信息。
- demo.launch(share=True): 启动 Gradio 界面，并通过共享模式使其他用户能够访问该界面。

```python
# 导入所需的库
import gradio as gr

# 定义生成文本摘要的函数
def summarize(input):
    output = get_completion(input)  # 使用之前定义的文本摘要生成函数
    return output[0]['summary_text']

# 关闭所有之前的Gradio界面（如果有的话）
gr.close_all()

# 创建Gradio界面
demo = gr.Interface(
    fn=summarize,  # 指定要用于处理输入的函数
    inputs=[gr.Textbox(label="Text to summarize", lines=6)],  # 输入部分的设置
    outputs=[gr.Textbox(label="Result", lines=3)],  # 输出部分的设置
    title="Text summarization with distilbart-cnn",  # 界面标题
    description="Summarize any text using the `shleifer/distilbart-cnn-12-6` model under the hood!"  # 界面描述
)

# 启动共享模式的界面，允许其他用户访问
demo.launch(share=True)
```

![image.png](/img/llm-cookbook/att/027.png)

#### 三、构建一个命名实体识别应用程序

使用这个[推理端点](https://huggingface.co/inference-endpoints)用于`dslim/bert-base-NER`，这是一个在命名实体识别任务上进行了微调的拥有108M参数的BART模型。

##### 3.1 如何让它在本地运行?

这里笔者继续选择在本地加载模型，模型下载地址：https://huggingface.co/dslim/bert-base-NER

```python
# 导入所需的库
from transformers import pipeline

# 创建一个命名实体识别（NER）的pipeline，使用预训练模型"dslimbert-base-NER"
get_completion = pipeline("ner", model="dslimbert-base-NER")

# 定义一个函数用于进行命名实体识别
def ner(input):
    # 使用pipeline进行命名实体识别
    output = get_completion(input)
    # 返回一个字典，包含原始输入文本和识别到的命名实体
    return {"text": input, "entities": output}
```

如果你想使用在线api，那请使用以下代码
```python
    API_URL = os.environ['HF_API_NER_BASE'] #NER endpoint
    text = "My name is Andrew, I'm building DeepLearningAI and I live in California"
    get_completion(text, parameters=None, ENDPOINT_URL= API_URL)
    def ner(input):
        output = get_completion(input, parameters=None, ENDPOINT_URL=API_URL)
        return {"text": input, "entities": output}
```

这里相对上面的gr.Interface有几个参数不同，稍微解释一下：

- allow_flagging="never": 这将禁止用户标记内容，不允许标记不良或不恰当的内容。
- examples=["My name is Andrew and I live in California", "My name is Poli and work at HuggingFace"]: 这里提供了两个示例输入，用于展示界面功能。用户可以在文本框中直接加载这些示例文本，以查看命名实体识别的效果。
- gr.HighlightedText 是 Gradio 中的一个部件（widget），用于在文本中高亮显示特定文本片段。在这个场景中，它被用来显示带有标记实体的文本。

```python
# 导入所需的库
import gradio as gr

# 定义命名实体识别（NER）函数，与之前定义的ner函数相同
def ner(input):
    output = get_completion(input)
    return {"text": input, "entities": output}

# 关闭所有之前的Gradio界面（如果有的话）
gr.close_all()

# 创建Gradio界面
demo = gr.Interface(
    fn=ner,  # 指定用于处理输入的函数
    inputs=[gr.Textbox(label="Text to find entities", lines=2)],  # 输入部分的设置
    outputs=[gr.HighlightedText(label="Text with entities")],  # 输出部分的设置
    title="NER with dslim/bert-base-NER",  # 界面标题
    description="Find entities using the `dslim/bert-base-NER` model under the hood!",  # 界面描述
    allow_flagging="never",  # 设置不允许标记内容
    examples=[  # 提供易于使用的示例输入，用于展示界面功能
        "My name is Andrew and I live in California",
        "My name is Poli and work at HuggingFace"
    ]
)

# 启动共享模式的界面，允许其他用户访问
demo.launch(share=True)
```

![image.png](/img/llm-cookbook/att/028.png)

##### 3.2 添加一个辅助函数来合并tokens

```python
# 定义一个函数，用于将相同实体的多个分词合并为一个实体
def merge_tokens(tokens):
    merged_tokens = []
    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            # 如果当前分词延续了上一个实体，将它们合并
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            # 否则，将分词添加到合并后的实体列表中
            merged_tokens.append(token)

    return merged_tokens

# NER函数，与之前类似，但在输出前使用merge_tokens函数合并实体分词
def ner(input):
    output = get_completion(input)
    return {"text": input, "entities": output}

# 关闭之前的Gradio界面（如果有的话）
gr.close_all()

# 创建Gradio界面，与之前类似，但在NER函数中使用了合并后的实体分词
demo = gr.Interface(
    fn=ner,
    inputs=[gr.Textbox(label="Text to find entities", lines=2)],
    outputs=[gr.HighlightedText(label="Text with entities")],
    title="NER with dslim/bert-base-NER",
    description="Find entities using the `dslim/bert-base-NER` model under the hood!",
    allow_flagging="never",
    examples=[
        "My name is Andrew, I'm building DeeplearningAI and I live in California",
        "My name is Poli, I live in Vienna and work at HuggingFace"
    ]
)

# 启动共享模式的界面，允许其他用户访问
demo.launch(share=True)
```

![image.png](/img/llm-cookbook/att/029.png)

```python
gr.close_all()
```

<!-- course-full-migration:llm-cookbook:选修-Building Generative-4 -->
## 吴恩达 LLM 课程 · 使用 Gradio 构建生成式 AI 应用 · 第四章 图像生成应用程序

### 第四章 图像生成应用程序

#### 一、背景知识

本章我们将学习如何利用 Gradio 制作一个简单的图像生成应用程序。如下图所示，我们将使用 `diffusers` 库中的 Stable Diffusion 模型（`runwayml\stable-diffusion-v1-5`）。比如，输入“一只站在太空针（美国西雅图一建筑）上的红色的鸟”，我们将会得到右侧的输出图片。

![ch06_4_1_Diffusion_Model.PNG](/img/llm-cookbook/att/030.png)

与之前图片描述任务不同的是，这里我们将输入输出颠倒过来。如下图所示，我们先输入右侧的文字，然后得到左侧的图片。

![ch06_4_2_Text2Image.PNG](/img/llm-cookbook/att/031.png)

#### 二、 环境配置

加载 HF API 密钥和相关 Python 库

```python
import os
import io
import IPython.display
from PIL import Image
import base64 
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
```

#### 三、使用文本图像生成模型

在这里，我们将使用 `🧨 diffusers` 库运行 `runwayml/stable-diffusion-v1-5` 。

##### 3.1 通过 HuggingFace API 调用
Stable Diffusion 模型相对较大，比较占用硬件资源。如果本地没有足够大的显卡，我们可以通过 HuggingFace 的 API 进行调用。

```python
import requests, json

#加载文本图像生成模型
def get_completion(inputs, parameters=None, ENDPOINT_URL=os.environ['HF_API_TTI_BASE']):
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }   
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
        # 模型的调用函数
        response = requests.request("POST",
                                    ENDPOINT_URL,
                                    headers=headers,
                                    data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))
```

##### 3.2 本地使用
如果本地的显卡能够支持 Stable Diffusion 的运行，可以使用 `diffusers` 库进行调用和运行。

```python
from diffusers import DiffusionPipeline

pipeline = DiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5") # 加载 stable-diffusion-v1-5 模型

def get_completion(prompt):
    return pipeline(prompt).images[0]    
```

##### 3.3 测试调用
下面我们对 API 的调用进行一下测试。输入“a dog in a park”，如果我们成功看到返回的图片，就证明 API 的调用成功了。
注意这个模型并不支持中文文本输入。

```python
prompt = "a dog in a park" # 一直在公园里的狗 

result = get_completion(prompt)
IPython.display.HTML(f'<img src="data:image/png;base64,{result}" />')
```

#### 四、通过`gr.Interface()`构建图片生成应用程序

##### 4.1 构建一个基本的图像生成应用程序
当我们想要把上面的文本图像生成算法做成一个 demo 给其他人使用的时候，需要为用户制作一个简单好用的 GUI 界面。Gradio的出现大大简化了这个步骤。下面，我们将演示构建一个非常基本的图像生成应用程序，它有文本输入框、图像输出框等。

```python
import gradio as gr 

# 将 base64的字符串转换为 PIL 图片用于显示
def base64_to_pil(img_base64):
    base64_decoded = base64.b64decode(img_base64)
    byte_stream = io.BytesIO(base64_decoded)
    pil_image = Image.open(byte_stream)
    return pil_image

def generate(prompt):
    output = get_completion(prompt)
    result_image = base64_to_pil(output)
    return result_image

gr.close_all()
demo = gr.Interface(fn=generate,
                    inputs=[gr.Textbox(label="你的提示")],
                    outputs=[gr.Image(label="结果")],
                    title="基于 Stable Diffusion 的图片生成",
                    description="基于 Stable Diffusion 生成任意图片",
                    allow_flagging="never",
                    examples=["the spirit of a tamagotchi wandering in the city of Vienna","a mecha robot in a favela"])
# 例子解释：the spirit of a tamagotchi wandering in the city of Vienna 游荡在维也纳城的塔马戈蒂之魂
# 例子解释：a mecha robot in a favela 贫民窟里的机械机器人

demo.launch(share=True, server_port=int(os.environ['PORT1']))
```

运行上面的代码我们可以得到如下 GUI 界面。这里需要注意的是，我们使用的 Stable Diffusion 模型并不支持中文的 Prompt 输入。请使用英文输入 Prommpt，否则不会得到想要的图片。

![ch06_4_3_Image_Generation_with_Stable_Diffusion_CN.png](/img/llm-cookbook/att/032.png)

```python
demo.close()
```

##### 4.2 构建一个高级的图片生成程序
通过添加 “负面提示”，“推理步长”，“文字的引导程度”，“宽”，“高” 等，我们可以构建一个具备高级功能和更多交互功能的 GUI。

```python
import gradio as gr 

#A helper function to convert the PIL image to base64 
# so you can send it to the API
def base64_to_pil(img_base64):
    base64_decoded = base64.b64decode(img_base64)
    byte_stream = io.BytesIO(base64_decoded)
    pil_image = Image.open(byte_stream)
    return pil_image

def generate(prompt, negative_prompt, steps, guidance, width, height):
    params = {
        "negative_prompt": negative_prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "width": width,
        "height": height
    }
    
    output = get_completion(prompt, params)
    pil_image = base64_to_pil(output)
    return pil_image

gr.close_all()
demo = gr.Interface(fn=generate,
                    inputs=[
                        gr.Textbox(label="你的提示"),
                        gr.Textbox(label="负面提示"), # 你想要避免的内容
                        gr.Slider(label="推理步长（Inference Steps）", minimum=1, maximum=100, value=25,
                                 info="去噪器将分几步对图像进行去噪？"),
                        gr.Slider(label="文字的引导程度", minimum=1, maximum=20, value=7, 
                                  info="控制文字提示对结果的影响程度"),
                        gr.Slider(label="宽", minimum=64, maximum=512, step=64, value=512),
                        gr.Slider(label="高", minimum=64, maximum=512, step=64, value=512),
                    ],
                    outputs=[gr.Image(label="Result")],
                    title="基于 Stable Diffusion 的图片生成",
                    description="基于 Stable Diffusion 生成任意图片",
                    allow_flagging="never"
                    )

demo.launch(share=True, server_port=int(os.environ['PORT2']))
```

![ch06_4_4_Advance.png](/img/llm-cookbook/att/033.png)

```python
demo.close()
```

##### 4.3 使用 `gr.Blocks()` 构建更高级的应用程序

###### 4.3.1 使用行列控制让排版更好看
使用 `gr.Blocks()` 我们可以通过 `gr.Row()` 和 `gr.Column()` 指定 GUI 中组件所在的具体位置。比如下面，我们将提示的输入放在了最上面的一排，然后将其他功能放在下排的左侧，将输出的结果放在右侧。

```python
gr.close_all()
with gr.Blocks() as demo:
    gr.Markdown("# 基于 Stable Diffusion 的图像生成")
    prompt = gr.Textbox(label="你的提示")
    with gr.Row(): # 行
        with gr.Column(): # 列
            negative_prompt = gr.Textbox(label="负面提示")
            steps = gr.Slider(label="推理步长（Inference Steps）", minimum=1, maximum=100, value=25,
                      info="去噪器将分几步对图像进行去噪？")
            guidance = gr.Slider(label="文字的引导程度", minimum=1, maximum=20, value=7,
                      info="控制文字提示对结果的影响程度")
            width = gr.Slider(label="宽", minimum=64, maximum=512, step=64, value=512)
            height = gr.Slider(label="高", minimum=64, maximum=512, step=64, value=512)
            btn = gr.Button("Submit")
        with gr.Column():
            output = gr.Image(label="Result")

    btn.click(fn=generate, inputs=[prompt,negative_prompt,steps,guidance,width,height], outputs=[output])
gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT3']))
```

![ch06_4_4_Advance_2.png](/img/llm-cookbook/att/034.png)

```python
demo.close()
```

###### 4.3.2 添加可以隐藏的高级选项
因为有的时候我们并不需要使用某些功能，所以我们可以先将它们隐藏起来，在需要的时候再展开它们。这样会使得我们的 GUI 更加简洁。

```python
with gr.Blocks() as demo:
    gr.Markdown("# 基于 Stable Diffusion 的图像生成")
    with gr.Row():
        with gr.Column(scale=4):
            prompt = gr.Textbox(label="你的提示") 
        with gr.Column(scale=1, min_width=50):
            btn = gr.Button("提交") # 提交按钮在另外一侧
    with gr.Accordion("高级选项", open=False): # 设置为False即默认隐藏高级选项，设置为True即默认显示高级选项
            negative_prompt = gr.Textbox(label="负面提示")
            with gr.Row():
                with gr.Column():
                    steps = gr.Slider(label="推理步长（Inference Steps）", minimum=1, maximum=100, value=25,
                              info="去噪器将分几步对图像进行去噪？")
                    guidance = gr.Slider(label="文字的引导程度", minimum=1, maximum=20, value=7,
                              info="控制文字提示对结果的影响程度")
                with gr.Column():
                    width = gr.Slider(label="宽", minimum=64, maximum=512, step=64, value=512)
                    height = gr.Slider(label="高", minimum=64, maximum=512, step=64, value=512)
    output = gr.Image(label="结果") 
            
    btn.click(fn=generate, inputs=[prompt,negative_prompt,steps,guidance,width,height], outputs=[output])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT4']))
```

![ch06_4_5_Advanced_Options_1.png](/img/llm-cookbook/att/035.png)

当我们需要使用这些高级选项的时候，我们可以通过点击右侧的小三角展开它们。

![ch06_4_5_Advanced_Options_2.png](/img/llm-cookbook/att/036.png)

```python
gr.close_all()
```

<!-- course-full-migration:llm-cookbook:选修-Building Generative-5 -->
## 吴恩达 LLM 课程 · 使用 Gradio 构建生成式 AI 应用 · 第五章 描述和生成游戏 🖍️

### 第五章 描述和生成游戏 🖍️

####  一、背景

本章，我们将通过结合图片文字描述应用程序（第二章）以及文字图片生成应用程序（第四章）来构建一个简单的游戏，即先对图像进行描述，然后通过模型产生的描述再生成一张图片。

#### 二、环境配置

加载 HF API 和相关的 Python API。

```python
import os
import io
from IPython.display import Image, display, HTML
from PIL import Image
import base64 

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
```

#### 三、核心 API 调用

```python
import requests, json

# 我们将会通过这个函数既调用图像描述模型，也调用图像生成模型
def get_completion(inputs, parameters=None, ENDPOINT_URL=""):
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }   
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST",
                                ENDPOINT_URL,
                                headers=headers,
                                data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))
```

```python
#图像生成模型 API
TTI_ENDPOINT = os.environ['HF_API_TTI_BASE']
#图像描述模型 API
ITT_ENDPOINT = os.environ['HF_API_ITT_BASE']
```

#### 四、通过 `gr.Blocks()` 构建简单的游戏

将前几课我们用到的图片到base64、base64到图片、图片描述、图片生成的函数整理如下。

```python
#Bringing the functions from lessons 3 and 4!
# PIL 图像转换为 base64 字符串
def image_to_base64_str(pil_image):
    byte_arr = io.BytesIO()
    pil_image.save(byte_arr, format='PNG')
    byte_arr = byte_arr.getvalue()
    return str(base64.b64encode(byte_arr).decode('utf-8'))

# base64 字符串转换为 PIL 图像
def base64_to_pil(img_base64):
    base64_decoded = base64.b64decode(img_base64)
    byte_stream = io.BytesIO(base64_decoded)
    pil_image = Image.open(byte_stream)
    return pil_image

# 图像描述
def captioner(image):
    base64_image = image_to_base64_str(image)
    result = get_completion(base64_image, None, ITT_ENDPOINT)
    return result[0]['generated_text']

# 图像生成
def generate(prompt):
    output = get_completion(prompt, None, TTI_ENDPOINT)
    result_image = base64_to_pil(output)
    return result_image
```

##### 4.1 第一步：图片描述

我们先用 Gradio 复现图像描述的 GUI。

```python
import gradio as gr 
with gr.Blocks() as demo:
    gr.Markdown("# 描述和生成游戏")
    image_upload = gr.Image(label="你的第一张图片",type="pil")
    btn_caption = gr.Button("生成描述")
    caption = gr.Textbox(label="生成的描述")
    
    btn_caption.click(fn=captioner, inputs=[image_upload], outputs=[caption])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT1']))
```

![ch06_5_1_Describe.png](/img/llm-cookbook/att/037.png)

##### 4.2 第二步：添加图像生成

然后，我们将图像生成功能加入到之前制作的图像描述 GUI 中。

```python
with gr.Blocks() as demo:
    gr.Markdown("# 描述和生成游戏 🖍️")
    image_upload = gr.Image(label="你的第一张图片",type="pil")
    btn_caption = gr.Button("生成描述")
    caption = gr.Textbox(label="生成的描述")
    btn_image = gr.Button("生成图片")
    image_output = gr.Image(label="生成的图片")
    btn_caption.click(fn=captioner, inputs=[image_upload], outputs=[caption])
    btn_image.click(fn=generate, inputs=[caption], outputs=[image_output])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT2']))
```

![ch06_5_2_Add_Generate.png](/img/llm-cookbook/att/038.png)

##### 4.3 合并前两步：直接输入图片得到输出图片

上面我们制作的 GUI 需要分别点击“描述”和“生成”两个按键，现在我们将两个按键统一为一个“描述和生成”按键。这样，我们就可以一步得到重新生成的图片。

```python
def caption_and_generate(image):
    caption = captioner(image)
    image = generate(caption)
    return [caption, image]

with gr.Blocks() as demo:
    gr.Markdown("# Describe-and-Generate game 🖍️")
    image_upload = gr.Image(label="Your first image",type="pil")
    btn_all = gr.Button("Caption and generate")
    caption = gr.Textbox(label="Generated caption")
    image_output = gr.Image(label="Generated Image")

    btn_all.click(fn=caption_and_generate, inputs=[image_upload], outputs=[caption, image_output])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT3']))
```

![ch06_5_3_Describe_Generate.png](/img/llm-cookbook/att/039.png)

```python
gr.close_all()
```

## 推荐学习资源

- [Dify 官方文档](https://docs.dify.ai/)
- [Coze 官方文档](https://www.coze.cn/open/docs)
- [n8n 官方文档](https://docs.n8n.io/)
- [LangGraph 文档（手写框架对照）](https://langchain-ai.github.io/langgraph/)

## 关联技能点

→ `func-call`、`rag`、`multi-agent`、`observability`、`prompt-eng`、`mcp`

