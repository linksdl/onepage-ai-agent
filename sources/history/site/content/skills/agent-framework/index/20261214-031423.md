+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Agent 框架工程"
skill_id = "agent-framework"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 03:14"
version = 10
description = "Agent 框架工程：状态机式编排（LangGraph）、断点恢复、人机协同、显式状态图、行为树、重试预算与无进展检测，含对比表与面试追问链。"
math = true
+++

# Agent 框架工程

> **等级**：进阶 ｜ **子领域**：多智能体编排 ｜ **技能 ID**：`agent-framework`

## 技能概述

把 LLM 从"单次问答"变成可靠的 Agent，靠的不是提示词堆砌，而是**显式的工程化编排**。 matured 的做法是用**状态机/图**（如 LangGraph）把流程建模成节点（模型调用/工具）+ 边（条件路由）+ 共享 State，而非隐式地在 prompt 里写完整个流程。这样可获得**断点恢复、人机协同（human-in-the-loop）、可观测、可测试**。协作拓扑（多 Agent）只是状态图的一种特例。另一类范式是**行为树**，适合任务分解与失败恢复，但要牢记"**恢复成功 ≠ 任务成功**"，并设**重试预算与无进展检测**防止死循环。

主线：**ReAct 循环 → 显式状态图 → 断点与恢复 → 人机协同 → 行为树与防失控**。

```mermaid
flowchart TD
    A[共享 State] --> B[节点: 模型调用]
    B --> C[条件边: 路由判断]
    C -->|调工具| D[节点: 工具执行]
    D --> A
    C -->|需人工| E[中断等待 human]
    E --> A
    C -->|完成| F[终态]
    C -->|失败| G[重试/恢复<br/>预算检查]
    G --> A
```

## 显式状态图（LangGraph 范式）

- **节点（Node）**：一步计算——调用模型、执行工具、处理逻辑；
- **边（Edge）**：普通边或**条件边**（根据 State 决定下一步路由），实现分支/循环；
- **共享 State**：贯穿全流程的数据结构（消息历史、中间结果、计数器），节点读写它；
- **检查点（Checkpointer）**：每步持久化 State，支持**断点恢复**（进程挂了从检查点继续）、时间旅行调试；
- **中断（interrupt）**：在关键节点暂停等待人工审批/输入（人机协同）。

相比"一个大 prompt 里让模型自己决定所有步骤"，显式图把控制流从模型手里收回到代码里，**可控、可测、可恢复**。多 Agent 协作（见 `a2a`、`agent-handoff`）本质是图里多个角色节点 + 路由边。

## 行为树与恢复的正确性

行为树（Behavior Tree）用树状结构组织"选择/序列/条件/动作"，在游戏 AI 和机器人中成熟，适合任务分解与 fallback。但关键警示：

- **恢复成功 ≠ 任务成功**：某个 fallback 分支执行成功，不代表整体任务目标达成。必须明确区分"子步骤成功"与"任务终态成功"，用终态判定（见 `agent-eval`）；
- **重试预算**：无限重试会烧钱、卡死。给每个故障点设最大重试次数/时间预算，超限则升级或失败退出；
- **无进展检测（no-progress）**：检测"连续多步状态未变化/重复同一动作"，及时中止循环（对应 `agent-eval` 的轨迹分析）；
- **幂等与副作用控制**：重试可能重复执行有副作用的工具，需幂等设计或补偿。

## 人机协同

- **审批门**：敏感操作（付款、删除、对外发送）前中断等待确认；
- **澄清**：低置信度或信息不足时向人提问，而非猜测；
- **接管**：超出能力时移交人类（见 `agent-handoff` 的状态迁移）；
- **可解释**：把决策依据写进 State/trace 供人 review（见 `ad-interpret`、`observability`）。

## 与其它范式对比

| 范式 | 控制流位置 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 单体 Prompt/ReAct | 模型内部 | 灵活、开发快 | 不可控、难恢复、不稳定 |
| 显式状态图 | 代码（图结构） | 可控、可恢复、可测 | 需预先设计流程 |
| 行为树 | 代码（树结构） | 任务分解/恢复清晰 | 终态判定易混淆 |
| 多 Agent 自由协作 | Agent 间协商 | 应对开放任务 | 难调试、成本高 |

## 面试追问链

1. **Q**：为什么要显式状态图而不是让模型在一个 prompt 里自主完成？
   **A**：显式图把控制流收归代码，获得可控路由、断点恢复、人机中断、可测试与可观测；模型自主流程黑盒、难恢复、易陷入循环，生产不可用。
2. **Q**：为什么"恢复成功 ≠ 任务成功"？
   **A**：fallback 分支执行成功只说明局部动作完成，整体任务目标未必达成；必须用独立终态判定衡量任务是否真正完成，避免被局部成功误导。
3. **Q**：为什么要设重试预算和无进展检测？
   **A**：Agent 可能在失败动作上无限重试或原地打转，耗尽成本且卡死。预算与无进展检测能及时止损、升级人工或明确失败。
4. **Q**：多 Agent 协作和状态图的关系？
   **A**：多 Agent 协作是状态图的一种特例——不同 Agent 作为节点，消息/委托作为边，共享或传递 State。用统一状态图建模比让 Agent 自由协商更可控。


<!-- course-full-migration:foundation-of-embodied-ai -->
## 通用 Agent：原理与实现

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-11 · 第五版拆分修订**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_Part_01_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_01_ZH.pdf) · [原版讲义](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

原作：Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。基于 2026-12-10 第五版拆分，保留原章节编号并补充知识衔接。

[具身智能体课程目录](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_ZH.md#embodied-agents) · [下一讲 21](Embodied_AI_Agents_Part_02_ZH.md)

### Part I. 通用 Agent：原理与实现

<a id="agents-chapter-01"></a>
#### 1. 从 LLM 到 Agent

先从数字任务出发。模型决定下一步，工具提供受控的执行能力，Harness 把二者组织成可验证的闭环。

##### 先看一个真正需要 Agent 的任务
用户要求：“读取 sales.csv，找出销售额最高的月份，并生成图表。”普通 LLM 可以生成 Python 代码，但如果没有文件读取和执行工具，就无法确认文件是否存在，更无法证明图表已经生成。固定脚本可以完成这项工作，但文件名变化、列名不一致或数据缺失时，需要程序员预先处理这些情况。Agent 则可以查看目录、检查数据、根据执行错误修正操作，直到得到真实结果。

| 步骤 | 普通 LLM | Agent |
|---|---|---|
| 理解请求 | 生成分析思路 | 决定先读取文件 |
| 获取数据 | 无工具时不能读取 | 调用文件工具 |
| 文件不存在 | 只能提示可能原因 | 根据反馈检查目录 |
| 生成结果 | 输出建议或代码 | 执行并验证输出文件 |

因此，关键不是模型会不会写代码，而是**代码有没有被执行，以及执行结果是否参与下一次决策**。

##### 模型不等于执行系统
LLM 接收文本并预测后续 token，VLM 还可以接收图像等视觉输入。模型生成 `read_file("a.csv")` 并不会自动打开文件；只有可信程序解析并执行这个请求，外部状态才可能改变。Agent 是由模型、工具和执行基础设施组织起来的任务系统。本讲义采用下表的工作定义，不要求所有框架使用相同术语。

| 名词 | 含义与职责 |
|---|---|
| Model | 根据可见上下文选择回答或行动 |
| Tool | 可调用的受控能力，具有输入和返回契约 |
| Environment | 保存、改变外部真实状态 |
| Harness | 组织模型请求、工具执行、状态、权限、记录和循环 |
| Agent | 模型与 Harness 组成的闭环任务系统 |

##### 同一请求的三种执行方式
假设用户问“库存是否满足 5 件需求”。Chatbot 依据已有文本回答；固定 Workflow 执行查询、比较并返回；Agent 在查到 A 仓仅有 3 件时，可决定查询 B 仓、判断结果或报告无法验证。区别在于谁决定下一步，而不是是否使用语言模型。确定性的工作通常应由程序完成，灵活性留给不确定决策；自主性不意味着无限权限。

```mermaid
flowchart LR
A[Task and context] --> B[Model]
B --> C[Harness]
C --> D[Tool and environment]
D --> E[Observation]
E --> A
```

**理解检查。** 为什么不改变模型权重，仅增加一个可靠的查询工具，就可能提高任务成功率？参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-02"></a>
#### 2. 自回归模型、Token 与 Messages

##### 先理解模型到底生成了什么
假设模型要输出 `get_price("apple")`。它并不是一次性选择一个完整的 Python 函数，而是根据已有输入逐步生成 token。为了说明概率的含义，假设一个三 token 动作的条件概率分别为 0.8、0.9、0.5，那么整个序列的概率为 0.36。实际 tokenizer 的拆分不一定对应函数名或单词，这里的数字只是教学假设。Harness 在拿到完整且合法的调用后，才负责执行它。

训练时可以提高某段正确代码的生成概率；推理时则可以依据工具反馈让下一次生成有所不同。这两种变化一个发生在模型参数中，一个发生在模型输入中，不能混为一谈。

##### 从文本到决策概率
模型以 token 为单位计算条件概率。给定输入 $x$，逐 token 生成 $y=(y_1,\ldots,y_L)$：

$$p_\theta(y\mid x)=\prod_{j=1}^{L}p_\theta(y_j\mid x,y_{<j}).$$

例如生成一个工具调用时，工具名、引号、参数和括号都是 token 序列的一部分。后训练将改变这些条件概率；推理时更新历史通常不改变 $\theta$。

##### Messages 与上下文窗口
| Role | 信息来源与用途 |
|---|---|
| system | 系统规则、工具约束 |
| user | 当前任务和输入 |
| assistant | 模型生成的回答或调用 |
| tool | 真实执行结果，与调用 ID 对应 |

模型只看到本次请求携带的信息，不会自动看见 Python 进程中的变量。假设上下文窗口为 4096 token，系统、工具、任务和历史分别占 300、500、100、2600，合计 3500，只余 596 token。若希望预留 800 个输出 token，至少需要减少 204 token 的输入。真实计数由 tokenizer 和多模态 processor 决定。

```json
[
  {"role":"system","content":"Use tools to verify stock."},
  {"role":"user","content":"How many items A?"},
  {"role":"assistant","tool_call":{"id":"c1",
    "name":"read_stock","arguments":{"item":"A"}}},
  {"role":"tool","call_id":"c1","content":{"stock":3}}
]
```

这是示意消息格式，不是某个服务的原生协议。工具结果缺失时，模型不能知道库存为 3。参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C6](https://huggingface.co/docs/transformers/chat_templating)。

<a id="agents-chapter-03"></a>
#### 3. Chat Template 与 Model Interface

##### 为什么不能直接把一个 Python 字典交给模型？
一个模型服务可能接受 `messages` 列表，但模型内部并不处理 Python 字典。模板先将消息串联为带角色边界的序列，再由 tokenizer 转换成整数。下面是简化的示意，不是 Qwen 等模型的真实特殊 token：

```text
[SYSTEM] You are an inventory agent.
[USER] How many items A?
[ASSISTANT] read_stock("A")
[TOOL] 3
[ASSISTANT]
```

最后一个角色标记告诉模型从哪里开始生成下一条回答。工具反馈 `3` 必须位于工具角色而不是模型自己的回答中，训练时还要用同一边界区分输入和监督标签。对于 VLM，还需由 processor 将图像与文本位置对应起来。

应用层 Messages 是结构化对象，而模型接收的是 token ID。Chat Template 将角色、工具 schema、历史调用与生成起点转为模型训练时使用的格式。不同模型的角色标记、结束标记、图片占位符和工具语法不一定兼容。

```mermaid
flowchart LR
A[Messages and schemas] --> B[Chat template]
B --> C[Tokenizer or processor]
C --> D[Model]
D --> E[Generated tokens]
E --> F[Action parser]
```

**依赖 Transformers 的示意接口。** 已加载与目标模型匹配的 tokenizer 后：

```python
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True)
# Exact tool serialization depends on the model template.
```

Model Interface 负责生成请求、采样参数、流式输出、结束标记和失败处理。模型服务返回的是生成结果；Parser 还要区分自然语言、调用和完成信号。训练与部署必须使用兼容模板；否则即使语义正确，也可能无法解析工具调用或正确定位监督 token。

**理解检查。** 如果 SFT 时使用一种角色格式，部署时使用另一种，会出现什么问题？参考：[C6](https://huggingface.co/docs/transformers/chat_templating) [C10](https://huggingface.co/docs/trl/sft_trainer)。

<a id="agents-chapter-04"></a>
#### 4. Tools、Function Calling 与 CodeAct

上一章解释消息如何变成 token 序列；本章解释哪些输出表示动作，以及如何把模型的动作请求变成真实结果。

##### 一次 Function Calling 究竟怎样发生？
假设用户问“三个苹果多少钱？”，而价格由外部程序保存。先定义真正的 Tool：
```python
# Runnable Python
prices = {"apple": 5.0, "banana": 3.0}
def get_price(product: str) -> float:
    return prices[product]

call = {"name": "get_price",
        "arguments": {"product": "apple"}}
# Teaching dispatcher for a single trusted tool.
assert call["name"] == "get_price"
assert call["arguments"]["product"] in prices
observation = get_price(**call["arguments"])
assert observation == 5.0
print(3 * observation)  # 15.0
```
实际 Agent 中，`call` 由模型生成，而不是手写；模型要先看到工具说明。Harness 检查参数、执行 `get_price`，把 `5.0` 写入 Tool Message。模型在下一轮才能回答 15 元。上面的单工具分发演示不具备完整的权限验证，第 6 章会进一步完善。

对于“三个苹果加两个香蕉”，结构化工具调用可以分别取得两个价格，然后让模型或程序进行计算。Code Agent 则可在一次代码调用中组合两个工具与算术运算：
```python
# Example code action
apple = get_price("apple")
banana = get_price("banana")
print(3 * apple + 2 * banana)  # 21.0
```
CodeAct 的价值是让一个动作包含多个操作及局部逻辑，不是让模型获得任意系统访问权。原生 Function Calling 也可能一次发出多个独立调用，因此不能简单认为结构化 Agent 永远需要更多模型轮数。

##### 工具契约
工具由名称、描述、输入 schema、可信实现和结果/错误契约组成。Schema 告诉模型如何构造参数，但真正的类型、范围、权限和资源校验必须由 Host 执行。

```json
{
  "name": "read_stock",
  "description": "Read the number of items in a warehouse",
  "parameters": {
    "type": "object",
    "properties": {"item": {"type": "string"}},
    "required": ["item"], "additionalProperties": false
  }
}
```

##### 三种动作表示
JSON Agent 生成结构化名称与参数，Host 自行解析。原生 Function Calling 采用模型服务的专门调用协议，语义相近但封装不同。CodeAct（代码式 Agent）生成一段程序，可以使用变量、循环、分支和多个 API。它仍然通过工具调用环境，而不是获得任意系统权限。

```python
# A conceptual code action, not a tool implementation.
a = read_stock("A")
b = read_stock("B")
print(a + b >= 5)
```

独立工具便于逐项授权；代码可一次组合多项操作，减少模型调用但扩大单次动作的副作用范围。工具生命周期为：生成、解析、注册表查找、校验、执行、结果序列化、反馈。应区分格式错误、业务失败和系统故障；只在确认幂等或无副作用时自动重试。

参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C7](https://huggingface.co/docs/smolagents)。

<a id="agents-chapter-05"></a>
#### 5. ReAct 与 Agent Loop

##### 看一条有错误恢复的完整执行记录
任务是读取销售数据并计算平均销售额。假设真实文件名与用户提供的名称不同。下表为教学示意。

| 轮次 | 决策摘要 | Action | Observation |
|---:|---|---|---|
| 1 | 先读取数据 | `read_file("sales.csv")` | 文件不存在 |
| 2 | 查找文件 | `list_files()` | `sales_2026.csv` |
| 3 | 使用真实名称 | `read_file(...)` | 返回数据 |
| 4 | 计算平均值 | `run_python(...)` | 1250 |
| 5 | 结果已获得 | `finish(1250)` | 等待验证 |

第 2 轮不是预先写死的步骤，而是第 1 轮 Observation 触发的决策。ReAct 是推理与行动交替的交互方式；Chain-of-Thought 主要描述分步推理，未必与环境交互；Planning 先形成子目标，执行时仍可采用 ReAct。它们并不互斥。

ReAct 将推理与行动交替组织。Thought 指决策过程，不要求系统保存模型完整内部推理。设任务为 $\ell$，第 $k$ 轮历史为 $h_k$、外部状态为 $s_k$，动作与反馈满足：

$$a_k\sim\pi_\theta(\cdot\mid h_k,\ell),\qquad
(s_{k+1},o_{k+1})=\mathcal T(s_k,a_k),$$
$$h_{k+1}=\operatorname{Update}(h_k,a_k,o_{k+1}).$$

模型未必观察到真实 $s_k$，只能利用反馈推断。如果读取 `sales.csv` 返回不存在，下一轮可以调用 `list_files()`，再读取实际名称；固定脚本则需要预设这一分支。新的 Observation 改变下一步行动，这是闭环的本质。

| 终止机制 | 作用 |
|---|---|
| Finish request | 模型请求停止，而非证明成功 |
| Checker | 独立验证外部目标状态 |
| Turn/token/tool/time budget | 防止无限调用、超时和成本失控 |
| Cancel/fatal error | 取消或不可恢复故障，停止并清理 |

```mermaid
flowchart TD
A[Current context] --> B[Model decision]
B --> C[Validate and execute]
C --> D[Observation]
D --> E[Update history]
E --> A
B -->|finish| F[Independent checker]
C -->|stop or budget| F
```

参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-06"></a>
#### 6. 从零实现最小 Agent Harness

阅读实现时，请把每一段代码与第 5 章的模型调用、工具执行、反馈记录和停止判断一一对应。

##### 阅读代码前：先理解 Harness 的五步循环
以下五步是前面所有工具和执行架构的共同基础。真实程序中的 Parser、权限校验、异常处理和日志都是为了让这五步可靠运行，而不是另一个决策模型。

```mermaid
flowchart LR
A[1. Build context] --> B[2. Generate action]
B --> C[3. Validate and execute]
C --> D[4. Append observation]
D --> E[5. Check stop]
E -->|continue| A
```

下面的库存程序采用一个非常小的 Mock Model，以便学生先运行 Harness，不需要配置任何 API key。跟踪 `run_episode(5)` 时，初始历史为空，第一次查询 A 得到 3；第二次查询 B 得到 4；第三次模型看到总数达到 7，提出结束。独立 Checker 检查答案。这就是前面通用 Agent 循环的可运行版本。

下面将 Model Interface、Tool Registry、Validator、Executor、Context Update 与 Checker 连成一个完整程序。任务是在两个仓库查询足够的库存。Mock 模型依据已观测结果选择下一步，不调用在线模型。代码可独立运行；它不是通用生产运行时。

**可运行 Python。**

```python
stock = {"A": 3, "B": 4}

def read_stock(item):
    return {"ok": True, "item": item, "stock": stock[item]}

registry = {"read_stock": read_stock}

def dispatch(call):
    name = call.get("name")
    args = call.get("arguments")
    if name not in registry:
        return {"ok": False, "error": "unknown_tool"}
    if not isinstance(args, dict) or set(args) != {"item"}:
        return {"ok": False, "error": "bad_arguments"}
    item = args["item"]
    if not isinstance(item, str) or item not in stock:
        return {"ok": False, "error": "invalid_item"}
    return registry[name](**args)

def mock_model(history, required):
    observed = {r["item"]: r["stock"] for r in history
                if r.get("ok")}
    if sum(observed.values()) >= required:
        return {"type": "finish", "answer": True}
    for item in ("A", "B"):
        if item not in observed:
            return {"type": "call", "name": "read_stock",
                    "arguments": {"item": item}}
    return {"type": "finish", "answer": False}

def run_episode(required, max_turns=5):
    history, trace = [], []
    answer, reason = None, "budget"
    for turn in range(max_turns):
        action = mock_model(history, required)
        if action["type"] == "finish":
            answer, reason = action["answer"], "finish"
            break
        result = dispatch(action)
        history.append(result)
        trace.append({"action": action, "observation": result})
    expected = sum(stock.values()) >= required
    success = answer is not None and answer == expected
    return {"answer": answer, "success": success,
            "reason": reason, "trace": trace}

result = run_episode(5)
assert result["success"] and len(result["trace"]) == 2
print(result["answer"], result["success"])  # True True
assert not run_episode(5, max_turns=1)["success"]
assert dispatch({"name": "delete_all"})["ok"] is False
```

##### 程序如何对应架构？
| 程序组件 | 实际 Harness 对应 |
|---|---|
| `mock_model` | 模型服务与输出适配 |
| `registry` / `dispatch` | 工具注册、验证与执行 |
| `history` | 反馈和上下文更新 |
| `trace` | 任务轨迹、调试及训练数据 |
| `expected` / `success` | 独立任务验证 |
| `max_turns` / `reason` | 预算与终止记录 |

接入真实 LLM 时，将 history 转为 Messages，提供工具 schema、任务及规则，把模型响应解析为结构化 action。需要补充异常处理、调用 ID、并发依赖、持久化与授权。Mock 故意知道仓库名称，但不直接读取库存；Checker 才读取完整真实状态。

```mermaid
flowchart TD
A[Task and history] --> B[Model interface]
B --> C[Parser and registry]
C --> D[Validator and executor]
D --> E[Environment]
E --> F[Observation and trace]
F --> A
E --> G[Independent checker]
```

参考：[C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-07"></a>
#### 7. Runtime、Sandbox 与 Persistent Session

##### 一次代码会话与两轮模型调用
考虑第一轮代码 `x = read_stock("A")`，第二轮代码 `print(x + 2)`。如果每次代码调用都会启动一个新的 Python 进程，那么第二轮可能出现 `NameError`。Persistent Session 则能够保存第一轮变量 `x`。但如果第一轮的值没有通过工具结果或变量名反馈给模型，模型未必知道下一轮应使用哪个变量。

| 层次 | 第 1 轮以后保存什么 | 清空后发生什么 |
|---|---|---|
| Conversation | 模型请求与工具反馈 | 模型失去部分历史 |
| Python Session | 变量 `x` 和可用函数 | 变量可能消失 |
| Environment | 实际库存或文件 | 外部状态不会因上下文清空而复原 |

因此，不应将 Memory、Session 和 Environment 当作同一个存储空间。

##### 三种不同状态
| 状态 | 生命周期 |
|---|---|
| Conversation context | 每轮更新，可压缩或截断 |
| Runtime/session state | Worker 中的变量、函数、连接；重启可能丢失 |
| Environment state | 外部文件、数据库或设备；独立于会话存在 |

一次任务运行称为 Episode；Session 支撑该运行，保存状态并管理资源。删除对话不会自动删除 Python 变量；重启 Worker 不会撤销数据库写入。可运行 Python：

```python
messages = ["Saved x"]
worker = {"x": 7}
database = {"saved": 7}
messages.clear()
assert worker["x"] == database["saved"] == 7
worker.clear()
assert "x" not in worker and database["saved"] == 7
```

##### 代码执行的信任边界
模型代码是不可信输入。Sandbox 通过系统级隔离限制文件、网络、CPU、内存、进程与密钥；Proxy 仅把受控 RPC 请求交给可信 Host，Host 检查参数和权限后执行 Backend。仅禁止 Python import 或使用一个字典模拟 Proxy 并不是安全沙箱。

```mermaid
flowchart LR
A[Agent loop] --> B[Isolated worker]
B --> C[RPC proxy]
C --> D[Trusted host]
D --> E[Backend]
```

初始化创建会话、工具和连接；运行中控制时间、预算、调用与异常；结束时取消未完成任务并回收资源。若 Worker 崩溃，必须重新检查外部状态，明确哪些变量丢失、哪些动作可能已经发生。参考：[C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-08"></a>
#### 8. Context Engineering 与 Memory

##### 一个上下文如何构造？
假设 Agent 已经执行了十次工具调用，但现在只需要检查 B 仓。每次推理并不一定要发送十次完整输出。Harness 可以保留原始日志，然后构造当前任务的简洁 Context：系统规则、用户要求、B 仓最新数据、尚未完成的目标与必要工具说明。这样做不改变 LLM 权重，也不删除外部原始日志。

```mermaid
flowchart LR
A[Rules and task] --> E[Context builder]
B[Recent observations] --> E
C[Relevant memory] --> E
D[Tool schemas] --> E
E --> F[LLM]
```

Context Engineering 决定模型每次看到什么；Prompt 是其中表达规则和目标的部分。可将 Context 构造表示为：

$$c_k=\operatorname{BuildContext}(\ell,h_k,m_k,\mathcal T).$$

其中 $m_k$ 是检索到的记忆，$\mathcal T$ 是可用工具。工作记忆保存当前变量和任务进度，短期记忆保存近期反馈，长期记忆保存跨任务知识，Episodic Memory 保存历史经历，Procedural Memory 保存可复用流程。这些分类可以重叠，并非模型内部固定存储区。

##### 长程上下文的管理
保留固定规则、当前任务、有效工具说明、最近观测和关键失败信息。原始日志另存，历史摘要只作为压缩视图。例：A 仓 0 件，B 仓 3 件，下单被拒绝，尚无审批。摘要必须保留「未下单」「权限不足」而不能写成「库存查询与下单已完成」。最新可信观察优先于过时记忆；外部文本不能覆盖系统权限。

**理解检查。** 如果 Python 变量 `x` 仍存在但对话摘要删除了它的名字，模型是否一定能继续使用它？参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-09"></a>
#### 9. Workflow、Planning、Skill 与 Multi-Agent

##### 同一个任务，四种执行架构
仍然使用“分析销售数据并生成报告”这个任务。固定 Workflow 的代码预先规定读取、清洗、统计和报告；ReAct Agent 读取后根据数据质量决定是否清洗；Plan-and-Execute 先生成任务计划，再逐项执行并根据反馈修订；Multi-Agent 将任务分给数据、分析和报告角色，协调彼此输出。

| 架构 | 实际执行方式 |
|---|---|
| Workflow | `read → clean → analyze → report` |
| ReAct | 观察数据，再选择下一步 |
| Plan-and-Execute | 计划、执行子目标、检查、必要时重规划 |
| Multi-Agent | 分配子任务，汇总并验证 |

框架的区别不在于神经网络结构，而在于执行顺序由谁决定。一个实际系统可以在固定安全工作流中使用 ReAct 或 Plan-and-Execute。

| 执行机制 | 谁决定下一步？ | 适用情况 |
|---|---|---|
| Fixed workflow | 程序与预设分支 | 标准、明确流程 |
| ReAct | 模型依据最新反馈 | 路径不确定 |
| Plan-and-execute | Planner 与 Executor，可重规划 | 长程任务 |
| Multi-agent | 多个角色及协调规则 | 专业分工 |

Planning 不是必需的独立神经网络；可以由同一模型执行。计划是未来行为假设，不能代替执行结果。若库存查询超时，不能将超时视作零库存；应判断是否可安全重试、换工具或停止。多 Agent 引入独立上下文和工具权限，也引入通信成本与一致性风险，不必然优于单 Agent。

```mermaid
flowchart LR
A[Task] --> B[Plan]
B --> C[Execute subgoal]
C --> D[Check result]
D -->|revise| B
D -->|complete| E[Finish]
```

Tool 是可直接调用的能力；Skill 是可复用的任务知识或过程，可以是文字说明、受控程序或已训练策略。文字 Skill 不会自动执行动作；程序 Skill 则可直接组合确定性工具。两者都需要明确启动条件和结果，学习策略还需要控制预算与终止条件。

**可运行 Python。** 将查询与比较封装为程序 Skill：

```python
stock = {"A": 3, "B": 0}
def has_enough(item, quantity):
    if item not in stock or quantity <= 0:
        return {"ok": False, "error": "bad_input"}
    return {"ok": True, "enough": stock[item] >= quantity}
assert has_enough("A", 2)["enough"]
```

参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

<a id="agents-chapter-10"></a>
#### 10. Agent Frameworks 与 Agentic RAG

##### 先把 Framework 映射回已学会的 Harness
smolagents 的 CodeAgent 可以理解为已经实现好的 Agent Loop 加上代码执行器；LangGraph 将同一个 Loop 写成显式状态图，LLM Node 根据当前 State 产生决策，Conditional Edge 决定下一节点是否为 Tool Node；LlamaIndex 则突出知识检索器与数据工具。三者并不是不同的模型训练算法。

对于“比较两篇论文”的任务，普通 RAG 可能只检索一次，Agentic RAG 则可能先查论文 A，再查论文 B，发现实验设置不一致后进一步检索。检索结果不是模型训练标签，只是这次推理新增的 Context。

Agent Framework 封装上述运行机制，不是新的模型训练算法。理解第 6 章后再使用框架，才能知道框架替你实现了什么。

| 框架 | 主要抽象 | 适用方向 |
|---|---|---|
| smolagents | CodeAgent、工具和执行器 | 代码式 Agent、轻量实验 |
| LangGraph | State、Node、Edge、Checkpoint | 显式控制流和有状态工作流 |
| LlamaIndex | Index、Retriever、Query Engine、Workflow | 知识密集型 Agent |

例如 smolagents 中可以用 `@tool` 注册带有类型和描述的函数，再由 `CodeAgent` 组织模型调用和代码执行。具体模型参数和依赖版本见官方文档；不应在没有安全配置的情况下执行任意生成代码。

```python
# Illustrative smolagents API; requires configured model.
from smolagents import CodeAgent, tool

@tool
def get_price(product: str) -> float:
    """Get product price.

    Args:
        product: Product name.
    """
    return {"apple": 5.0, "banana": 3.0}[product]

agent = CodeAgent(tools=[get_price], model=model)
```

##### RAG 与 Agentic RAG
普通 RAG 先按固定流程检索文档 $d=\operatorname{Retrieve}(q)$，再生成 $y\sim p_\theta(\cdot\mid q,d)$。Agentic RAG 将检索器作为 Tool，由模型决定是否搜索、如何改写关键词、是否读取全文以及是否继续检索。多轮主动检索可以覆盖复杂问题，但增加延迟；应独立核查来源、时间和相关性。

```mermaid
flowchart LR
A[Question] --> B[Agent]
B --> C[Retriever]
C --> D[Documents]
D --> B
B --> E[Answer]
```

参考：[C7](https://huggingface.co/docs/smolagents) [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) [C16](https://huggingface.co/learn/agents-course/unit0/introduction)。

<a id="agents-chapter-11"></a>
#### 11. Agent Trace、Observability 与 Evaluation

Trace 是一次任务的执行记录，包括任务、模型和 Prompt 版本、调用 ID、动作、真实反馈、结束原因、时间和资源。Logging 记录事件，Tracing 串联任务路径，Monitoring 关注长期表现，Evaluation 用独立标准判断结果。保存原始数据时还要遵守隐私与权限约束。

```json
{"task":"verify stock", "seed":7,
 "steps":[{"action":"read_stock(A)","observation":3},
          {"action":"read_stock(B)","observation":4}],
 "answer":true,"success":true,"termination":"finish"}
```

对 $N$ 次任务，成功率和平均调用次数为：

$$\hat p=\frac{1}{N}\sum_{i=1}^N S_i,\qquad
\bar n=\frac{1}{N}\sum_{i=1}^N n_i.$$

若 4 次任务中模型声称 3 次成功，而 Checker 只确认 2 次，真实成功率为 50%，错误声称有 1 次。还应测量可靠性、非法请求拒绝率、错误恢复率、token 消耗和墙钟延迟。单元测试验证工具，集成测试验证执行链，端到端评估验证任务。训练、验证和测试集应分开，避免同一任务泄漏。

##### 相同成功率是否意味着相同能力？
以下是教学假设。两种 Agent 都达到 80% 成功率，但第二种使用更少的工具调用和 token，平均耗时也更短。评估要同时比较任务正确性、可靠性和效率，而不是只看一个数字。

| 指标 | Agent A | Agent B |
|---|---:|---:|
| 成功率 | 80% | 80% |
| 平均工具调用 | 15 | 5 |
| 平均耗时 | 30 s | 10 s |
| 平均生成 token | 8,000 | 2,500 |

**阶段验收。** 学生能独立实现最小工具调用循环，区分三种状态，解释模板、工具安全和成功判定，并导出真实 Trace。此时才适合进入训练。HF Agents Course 的综合评估与可观测性专题可作为延伸阅读：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C16](https://huggingface.co/learn/agents-course/unit0/introduction)。

<a id="agents-references"></a>
### 参考源码与资料

<a id="agents-references-general"></a>

#### 通用 Agent 与训练

- [C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) HF Agents Course：基础.
- [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) Decoding AI：Coding Agent 课程.
- [C3](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course) Decoding AI 课程源码.
- [C4](https://vercel.com/academy/build-ai-agent-harness) Vercel：Agent Harness 课程.
- [C6](https://huggingface.co/docs/transformers/chat_templating) Transformers：Chat Templates.
- [C7](https://huggingface.co/docs/smolagents) smolagents 文档.
- [C8](https://huggingface.co/learn/agents-course/unit2/langgraph/introduction) LangGraph 课程.
- [C9](https://huggingface.co/learn/agents-course/unit2/llama-index/introduction) LlamaIndex 课程.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL：SFTTrainer.
- [C16](https://huggingface.co/learn/agents-course/unit0/introduction) HF Agents Course：课程主页.

<!-- course-full-migration:llm-cookbook:选修-Functions-7 -->
## 吴恩达 LLM 课程 · LangChain 的函数、工具和代理 · 对话代理 Conversational agent

### 对话代理 Conversational agent

 - [一、设置OpenAI API Key](#一、设置OpenAI-API-Key)
 - [二、逐步构建Agent](#二、逐步构建Agent)
     - [2.1 定义Tools和Function](##2.1-定义Tools和Function)
     - [2.2 加入中间步骤结果](##2.2-加入中间步骤结果)
     - [2.3 加入对话历史](##2.3-加入对话历史)
 - [三、创建对话机器人](#三、创建对话机器人)
 - [四、英文版提示](#四、英文版提示)

### 一、设置OpenAI-API-Key

详细内容见`设置OpenAI_API_KEY.ipynb`文件

### 二、逐步构建Agent

#### 2.1 定义Tools和Function

```python
# 导入tool包
from langchain.tools import tool
```

```python
# 导入所需的库
import requests
from pydantic import BaseModel, Field
import datetime

# 定义输入格式
class OpenMeteoInput(BaseModel):
    latitude: float = Field(..., description="要获取天气数据的位置的纬度") 
    longitude: float = Field(..., description="要获取天气数据的位置的经度") 

# 使用 @tool 装饰器并指定输入格式
@tool(args_schema=OpenMeteoInput)
def get_current_temperature(latitude: float, longitude: float) -> dict:
    """"根据给定的坐标位置获得温度"""
    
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
    return f'现在温度是 {current_temperature}°C'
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
# 加入tools列表
tools = [get_current_temperature, search_wikipedia]
```

```python
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.tools.render import format_tool_to_openai_function
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
```

```python
# 将工具格式化为 OpenAI 函数
functions = [format_tool_to_openai_function(f) for f in tools]

# 创建 ChatOpenAI 模型，设置温度为 0，绑定生成的 OpenAI 函数列表
model = ChatOpenAI(temperature=0).bind(functions=functions)

# 创建 ChatPromptTemplate，从消息模板中获取用户输入
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    ("user", "{input}"),
])

# 创建处理链，将 prompt、model 和 OpenAIFunctionsAgentOutputParser 连接起来
chain = prompt | model | OpenAIFunctionsAgentOutputParser()
```

```python
# 调用
result = chain.invoke({"input": "现在圣佛朗西斯科的温度是多少?"})
```

```python
# 查看调用的工具
result.tool
```

```python
# 查看工具的输入
result.tool_input
```

```python
result.tool
```

```python
result.tool_input
```

#### 2.2 加入中间步骤结果

```python
# 创建 ChatPromptTemplate，从消息模板中获取用户输入
from langchain.prompts import MessagesPlaceholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个安全且乐于助人的助手"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad") # 解析和验证关键字参数中的输入数据
])
```

```python
# 创建处理链，将 prompt、model 和 OpenAIFunctionsAgentOutputParser 连接起来
chain = prompt | model | OpenAIFunctionsAgentOutputParser()
```

```python
# 调用
result1 = chain.invoke({
    "input": "现在圣佛朗西斯科的温度是多少?",
    "agent_scratchpad": []
})
```

```python
# 查看调用的工具
result1.tool
```

```python
# 获取tool调用的结果
observation = get_current_temperature(result1.tool_input)
```

```python
# 查看结果
observation
```

```python
# 查看输出类型
type(result1)
```

```python
from langchain.agents.format_scratchpad import format_to_openai_functions
```

```python
# 查看调用日志
result1.message_log
```

```python
# 将Function和Tool的结果转换成openai函数格式
format_to_openai_functions([(result1, observation), ])
```

```python
# 构造成Agent的输入格式，agent_scratchpad是中间步骤的结果
result2 = chain.invoke({
    "input": "现在圣佛朗西斯科的温度是多少?", 
    "agent_scratchpad": format_to_openai_functions([(result1, observation)])
})
```

```python
# 查看Agent的输出结果
result2
```

```python
from langchain.schema.agent import AgentFinish

def run_agent(user_input):
    # 存储中间步骤的列表
    intermediate_steps = []

    # 循环执行 agent 操作
    while True:
        # 调用处理链的 invoke 方法，传递用户输入和中间步骤的 OpenAI 函数形式
        result = chain.invoke({
            "input": user_input,
            "agent_scratchpad": format_to_openai_functions(intermediate_steps)
        })

        # 如果结果是 AgentFinish 类型，则结束运行并返回结果
        if isinstance(result, AgentFinish):
            return result

        # 根据结果中的工具名称选择相应的工具函数
        tool = {
            "search_wikipedia": search_wikipedia,
            "get_current_temperature": get_current_temperature,
        }[result.tool]

        # 运行选定的工具函数，并获取观察结果
        observation = tool.run(result.tool_input)

        # 将结果和观察结果添加到中间步骤列表
        intermediate_steps.append((result, observation))
```

```python
from langchain.schema.runnable import RunnablePassthrough

# 创建 RunnablePassthrough，用于将 agent_scratchpad存储的中间步骤结果转换为 OpenAI 函数形式
agent_chain = RunnablePassthrough.assign(
    agent_scratchpad=lambda x: format_to_openai_functions(x["intermediate_steps"])
) | chain
```

```python
# 定义一个运行 agent 的函数
def run_agent(user_input):
    # 存储中间步骤的列表
    intermediate_steps = []

    # 循环执行 agent 操作
    while True:
        # 通过 agent_chain 调用 invoke 方法，传递用户输入和中间步骤的列表
        result = agent_chain.invoke({
            "input": user_input,
            "intermediate_steps": intermediate_steps
        })

        # 如果结果是 AgentFinish 类型，则结束循环并返回结果
        if isinstance(result, AgentFinish):
            return result

        # 根据结果中的工具名称选择相应的工具函数
        tool = {
            "search_wikipedia": search_wikipedia,
            "get_current_temperature": get_current_temperature,
        }[result.tool]

        # 运行选定的工具函数，并获取观察结果
        observation = tool.run(result.tool_input)

        # 将结果和观察结果添加到中间步骤列表
        intermediate_steps.append((result, observation))
```

```python
run_agent("圣弗朗西斯科的温度是多少？")
```

```python
run_agent("什么是langchain?")
```

```python
run_agent("你好！")
```

```python
# 使用AgentExecutor对agent进行封装
from langchain.agents import AgentExecutor
agent_executor = AgentExecutor(agent=agent_chain, tools=tools, verbose=True)
```

```python
agent_executor.invoke({"input": "什么是langchain?"})
```

```python
agent_executor.invoke({"input": "我的名字是bob"})
```

```python
agent_executor.invoke({"input": "我的名字是什么？"})
```

#### 3.3 加入对话历史

```python
# 加入用户的对话历史
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])
```

```python
# 构造agent的处理链
agent_chain = RunnablePassthrough.assign(
    agent_scratchpad= lambda x: format_to_openai_functions(x["intermediate_steps"])
) | prompt | model | OpenAIFunctionsAgentOutputParser()
```

```python
# 加入对话记忆模块
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory(return_messages=True,memory_key="chat_history")
```

```python
# 封装AgentExecutor
agent_executor = AgentExecutor(agent=agent_chain, tools=tools, verbose=True, memory=memory)
```

```python
agent_executor.invoke({"input": "我的名字是bob"})
```

```python
agent_executor.invoke({"input": "我的名字是什么？"})
```

```python
agent_executor.invoke({"input": "圣弗朗西斯科现在的温度是多少？"})
```

### 三、 创建对话机器人

```python
# 自定义的工具（自由发挥）
@tool
def create_your_own(query: str) -> str:
    """可以自定义的功能函数 """
    print(type(query))
    return query[::-1]
```

```python
# 将之前定义的工具加入工具列表
tools = [get_current_temperature, search_wikipedia, create_your_own]
```

```python
import panel as pn  # GUI
pn.extension()
import panel as pn
import param

# 定义 cbfs 类
class cbfs(param.Parameterized):
    
    # 初始化函数
    def __init__(self, tools, **params):
        super(cbfs, self).__init__(**params)
        self.panels = []  # 存储 GUI 面板
        self.functions = [format_tool_to_openai_function(f) for f in tools]  # 将tools格式化为 OpenAI 函数
        self.model = ChatOpenAI(temperature=0).bind(functions=self.functions)  # 创建 ChatOpenAI 模型
        self.memory = ConversationBufferMemory(return_messages=True, memory_key="chat_history")  # 创建 ConversationBufferMemory
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are helpful but sassy assistant"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])  # 创建 ChatPromptTemplate
        self.chain = RunnablePassthrough.assign(
            agent_scratchpad=lambda x: format_to_openai_functions(x["intermediate_steps"])
        ) | self.prompt | self.model | OpenAIFunctionsAgentOutputParser()  # 创建处理链
        self.qa = AgentExecutor(agent=self.chain, tools=tools, verbose=False, memory=self.memory)  # 创建 AgentExecutor
    
    # 对话链函数
    def convchain(self, query):
        if not query:
            return
        inp.value = ''
        result = self.qa.invoke({"input": query})
        self.answer = result['output']
        self.panels.extend([
            pn.Row('User:', pn.pane.Markdown(query, width=450)),
            pn.Row('ChatBot:', pn.pane.Markdown(self.answer, width=450, styles={'background-color': '#F6F6F6'}))
        ])
        return pn.WidgetBox(*self.panels, scroll=True)

    # 清除历史记录函数
    def clr_history(self, count=0):
        self.chat_history = []
        return
```

```python
# 创建 cbfs 对象，传递工具列表
cb = cbfs(tools)

# 创建文本输入框组件
inp = pn.widgets.TextInput(placeholder='请输入文本...')

# 将 convchain 方法与输入框进行绑定，形成对话链
conversation = pn.bind(cb.convchain, inp) 

# 创建第一个选项卡组件
tab1 = pn.Column(
    pn.Row(inp),  # 显示文本输入框
    pn.layout.Divider(),
    pn.panel(conversation, loading_indicator=True, height=400),  # 显示对话链面板
    pn.layout.Divider(),
)

# 创建仪表板，包含标题和选项卡
dashboard = pn.Column(
    pn.Row(pn.pane.Markdown('# 对话机器人')),  # 显示标题
    pn.Tabs(('发送', tab1))  # 创建选项卡
)

# 显示仪表板
dashboard
```

聊天机器人效果展示如下：

![](/img/llm-cookbook/figures/chat_bot.png)

### 四、英文版提示

总结一下构建对话机器人的流程：

定义tools和functions --> 构建模型 --> 加入中间步骤结果 --> 加入记忆机制 --> 交互界面  

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])
```

```python
# 构造agent的处理链
agent_chain = RunnablePassthrough.assign(
    agent_scratchpad= lambda x: format_to_openai_functions(x["intermediate_steps"])
) | prompt | model | OpenAIFunctionsAgentOutputParser()
```

```python
# 加入对话记忆模块
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory(return_messages=True,memory_key="chat_history")
```

```python
# 封装AgentExecutor
agent_executor = AgentExecutor(agent=agent_chain, tools=tools, verbose=True, memory=memory)
```

```python
agent_executor.invoke({"input": "my name is bob"})
```

```python
agent_executor.invoke({"input": "what is my name"})
```

```python
agent_executor.invoke({"input": "whats the weather in sf?"})
```

<!-- course-full-migration:happy-llm:ch7-7.3 -->
## 大模型应用：7.3 Agent

#### 7.3 Agent

#### 7.3.1 什么是 LLM Agent？

简单来说，大模型Agent是一个以LLM为核心“大脑”，并赋予其自主规划、记忆和使用工具能力的系统。 它不再仅仅是被动地响应用户的提示（Prompt），而是能够：

1. 理解目标（Goal Understanding）： 接收一个相对复杂或高层次的目标（例如，“帮我规划一个周末去北京的旅游行程并预订机票酒店”）。
2. 自主规划（Planning）： 将大目标分解成一系列可执行的小步骤（例如，“搜索北京景点”、“查询天气”、“比较机票价格”、“查找合适的酒店”、“调用预订API”等）。
3. 记忆（Memory）： 拥有短期记忆（记住当前任务的上下文）和长期记忆（从过去的交互或外部知识库中学习和检索信息）。
4. 工具使用（Tool Use）： 调用外部API、插件或代码执行环境来获取信息（如搜索引擎、数据库）、执行操作（如发送邮件、预订服务）或进行计算。
5. 反思与迭代（Reflection & Iteration）： （在更高级的Agent中）能够评估自己的行为和结果，从中学习并调整后续计划。

传统的LLM像一个知识渊博但只能纸上谈兵的图书馆员，而 LLM Agent 则更像一个全能的私人助理，不仅懂得多，还能跑腿办事，甚至能主动思考最优方案。

![alt text](/img/happy-llm/7-images/7-3-Agent工作原理.png)

LLM Agent 通过将大型语言模型的强大语言理解和生成能力与规划、记忆和工具使用等关键模块相结合，实现了超越传统大模型的自主性和复杂任务处理能力，这种能力使得 LLM Agent 在许多垂直领域（如法律、医疗、金融等）都具有广泛的应用潜力，如图7.7所示 Agent 工作原理。

#### 7.3.2 LLM Agent 的类型

虽然LLM Agent的概念还在快速发展中，但根据其设计理念和能力侧重，我们可以大致将其分为几类：

任务导向型Agent（Task-Oriented Agents）：
- 特点： 专注于完成特定领域的、定义明确的任务，例如客户服务、代码生成、数据分析等。
- 工作方式： 通常有预设的流程和可调用的特定工具集。LLM主要负责理解用户意图、填充任务槽位、生成回应或调用合适- 的工具。
- 例子： 专门用于预订餐厅的聊天机器人、辅助编程的代码助手（如GitHub Copilot在某些高级功能上体现了Agent特性）。

规划与推理型Agent（Planning & Reasoning Agents）：
- 特点： 强调自主分解复杂任务、制定多步计划，并根据环境反馈进行调整的能力。它们通常需要更强的推理能力。
- 工作方式： 常采用特定的思维框架，如ReAct (Reason+Act)，让模型先进行“思考”（Reasoning）分析当前情况和所需行动，然后执行“行动”（Action）调用工具，再根据工具返回结果进行下一轮思考。Chain-of-Thought (CoT) 等提示工程技术也是其推理的基础。
- 例子： 需要整合网络搜索、计算器、数据库查询等多种工具来回答复杂问题的研究型Agent，或者能够自主完成“写一篇关于XX主题的报告，并配上相关数据图表”这类任务的Agent。

多Agent系统（Multi-Agent Systems）：
- 特点： 由多个具有不同角色或能力的Agent协同工作，共同完成一个更宏大的目标。
- 工作方式： Agent之间可以进行通信、协作、辩论甚至竞争。例如，一个Agent负责规划，一个负责执行，一个负责审查。
- 例子： 模拟软件开发团队（产品经理Agent、程序员Agent、测试员Agent）来自动生成和测试代码；模拟一个公司组织结构来完成商业策划。AutoGen、ChatDev等框架支持这类系统的构建。

探索与学习型Agent（Exploration & Learning Agents）：
- 特点： 这类Agent不仅执行任务，还能在与环境的交互中主动学习新知识、新技能或优化自身策略，类似于强化学习中的Agent概念。
- 工作方式： 可能包含更复杂的记忆和反思机制，能够根据成功或失败的经验调整未来的规划和行动。
- 例子： 能在未知软件环境中自主探索学习如何操作的Agent，或者在玩游戏时不断提升策略的Agent。

#### 7.3.3 动手构造一个 Tiny-Agent

我们来基于 `openai` 库和其 `tool_calls` 功能，动手构造一个 Tiny-Agent，这个 Agent 是一个简单的任务导向型 Agent，它能够根据用户的输入，回答一些简单的问题。

最终的实现效果如图7.8所示：

![](/img/happy-llm/7-images/7-3-tinyagent-example.png)

##### Step 1 : 初始化客户端和模型

首先，我们需要一个能够调用大模型的客户端。这里我们使用 `openai` 库，并配置其指向一个兼容 OpenAI API 的服务终端，例如 [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK)。同时，指定要使用的模型，如 `Qwen/Qwen2.5-32B-Instruct`。

```python
from openai import OpenAI

# 初始化 OpenAI 客户端
client = OpenAI(
    api_key="YOUR_API_KEY",  # 替换为你的 API Key
    base_url="https://api.siliconflow.cn/v1", # 使用 SiliconFlow 的 API 地址
)

# 指定模型名称
model_name = "Qwen/Qwen2.5-32B-Instruct"
```

> **注意:** 你需要将 `YOUR_API_KEY` 替换为你从 [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK) 或其他服务商获取的有效 API Key。

##### Step 2: 定义工具函数

我们在 `src/tools.py` 文件中定义 Agent 可以使用的工具函数。每个函数都需要有清晰的文档字符串（docstring），描述其功能和参数，因为这将用于自动生成工具的 JSON Schema。

```python
# src/tools.py
from datetime import datetime

# 获取当前日期和时间
def get_current_datetime() -> str:
    """
    获取当前日期和时间。
    :return: 当前日期和时间的字符串表示。
    """
    current_datetime = datetime.now()
    formatted_datetime = current_datetime.strftime("%Y-%m-%d %H:%M:%S")
    return formatted_datetime

def count_letter_in_string(a: str, b: str):
    """
    统计字符串中某个字母的出现次数。
    :param a: 要搜索的字符串。
    :param b: 要统计的字母。
    :return: 字母在字符串中出现的次数。
    """
    return str(a.count(b))

def search_wikipedia(query: str) -> str:
    """
    在维基百科中搜索指定查询的前三个页面摘要。
    :param query: 要搜索的查询字符串。
    :return: 包含前三个页面摘要的字符串。
    """
    page_titles = wikipedia.search(query)
    summaries = []
    for page_title in page_titles[: 3]:  # 取前三个页面标题
        try:
            # 使用 wikipedia 模块的 page 函数，获取指定标题的维基百科页面对象。
            wiki_page = wikipedia.page(title=page_title, auto_suggest=False)
            # 获取页面摘要
            summaries.append(f"页面: {page_title}\n摘要: {wiki_page.summary}")
        except (
                wikipedia.exceptions.PageError,
                wikipedia.exceptions.DisambiguationError,
        ):
            pass
    if not summaries:
        return "维基百科没有搜索到合适的结果"
    return "\n\n".join(summaries)
# ... (可能还有其他工具函数)
```

为了让 OpenAI API 理解这些工具，我们需要将它们转换成特定的 JSON Schema 格式。这可以通过 `src/utils.py` 中的 `function_to_json` 辅助函数完成。

```python
# src/utils.py (部分)
import inspect

def function_to_json(func) -> dict:
    # ... (函数实现细节)
    # 返回符合 OpenAI tool schema 的字典
    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": inspect.getdoc(func),
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required,
            },
        },
    }
```

##### Step 3: 构造 Agent 类

我们在 `src/core.py` 文件中定义 `Agent` 类。这个类负责管理对话历史、调用 OpenAI API、处理工具调用请求以及执行工具函数。

```python
# src/core.py (部分)
from openai import OpenAI
import json
from typing import List, Dict, Any
from utils import function_to_json
# 导入定义好的工具函数
from tools import get_current_datetime, add, compare, count_letter_in_string

SYSTEM_PROMPT = """
你是一个叫不要葱姜蒜的人工智能助手。你的输出应该与用户的语言保持一致。
当用户的问题需要调用工具时，你可以从提供的工具列表中调用适当的工具函数。
"""

class Agent:
    def __init__(self, client: OpenAI, model: str = "Qwen/Qwen2.5-32B-Instruct", tools: List=[], verbose : bool = True):
        self.client = client
        self.tools = tools
        self.model = model
        self.messages = [
            {"role": "system", "content": SYSREM_PROMPT},
        ]
        self.verbose = verbose

    def get_tool_schema(self) -> List[Dict[str, Any]]:
        # 获取所有工具的 JSON 模式
        return [function_to_json(tool) for tool in self.tools]

    def handle_tool_call(self, tool_call):
        # 处理工具调用
        function_name = tool_call.function.name
        function_args = tool_call.function.arguments
        function_id = tool_call.id

        function_call_content = eval(f"{function_name}(**{function_args})")

        return {
            "role": "tool",
            "content": function_call_content,
            "tool_call_id": function_id,
        }

    def get_completion(self, prompt) -> str:

        self.messages.append({"role": "user", "content": prompt})

        # 获取模型的完成响应
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            tools=self.get_tool_schema(),
            stream=False,
        )
        
        # 检查模型是否调用了工具        
        if response.choices[0].message.tool_calls:
            self.messages.append({"role": "assistant", "content": response.choices[0].message.content})
            # 处理工具调用
            tool_list = []
            for tool_call in response.choices[0].message.tool_calls:
                # 处理工具调用并将结果添加到消息列表中
                self.messages.append(self.handle_tool_call(tool_call))
                tool_list.append([tool_call.function.name, tool_call.function.arguments])
            if self.verbose:
                print("调用工具：", response.choices[0].message.content, tool_list)
            # 再次获取模型的完成响应，这次包含工具调用的结果
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.get_tool_schema(),
                stream=False,
            )

        # 将模型的完成响应添加到消息列表中
        self.messages.append({"role": "assistant", "content": response.choices[0].message.content})
        return response.choices[0].message.content
```

Agent 的工作流程如下：

1.  接收用户输入。
2.  调用大模型（如 Qwen），并告知其可用的工具及其 Schema。
3.  如果模型决定调用工具，Agent 会解析请求，执行相应的 Python 函数。
4.  Agent 将工具的执行结果返回给模型。
5.  模型根据工具结果生成最终回复。
6.  Agent 将最终回复返回给用户。

如图7.9所示，Agent 调用工具流程：

![alt text](/img/happy-llm/7-images/7-3-Tiny_Agent.jpg)

##### Step 4: 运行 Agent

现在我们可以实例化并运行 Agent。在 `demo.py` 的 `if __name__ == "__main__":` 部分提供了一个简单的命令行交互示例。

```python
# demo.py (部分)
if __name__ == "__main__":
    client = OpenAI(
        api_key="YOUR_API_KEY", # 替换为你的 API Key
        base_url="https://api.siliconflow.cn/v1",
    )

    # 创建 Agent 实例，传入 client、模型名称和工具函数列表
    agent = Agent(
        client=client,
        model="Qwen/Qwen2.5-32B-Instruct",
        tools=[get_current_datetime, add, compare, count_letter_in_string],
        verbose=True # 设置为 True 可以看到工具调用信息
    )

    # 开始交互式对话循环
    while True:
        # 使用彩色输出区分用户输入和AI回答
        prompt = input("\033[94mUser: \033[0m")  # 蓝色显示用户输入提示
        if prompt.lower() == "exit":
            break
        response = agent.get_completion(prompt)
        print("\033[92mAssistant: \033[0m", response)  # 绿色显示AI助手回答
```

**示例交互:**

```bash
User: 你好
Assistant:  你好！有什么可以帮助你的吗？
User: 9.12和9 .2哪个更大？
调用工具： ['compare']
Assistant:  9.2 比 9.12 更大。
User: 为什么？
Assistant:  当我们比较9.12和9.2时，可以将它们看作是9.12和9.20。由于9.20在小数点后第二位是0，而9.12在小数点后第二位是2，所以在小数点后第一位相等的情况下，9.20（即9.2）大于9.12。因此，9.2 比 9.12 更大。
User: strawberry中有几个r？
调用工具： ['count_letter_in_string']
Assistant:  单词 "strawberry" 中有3个字母 'r'。
User: 你确信嘛？
调用工具： ['count_letter_in_string']
Assistant:  是的，我确定。单词 "strawberry" 中确实有3个字母 'r'。让我们再次确认一下，"strawberry" 中的 'r' 确实出现了3次。
User: 好的 你很薄，现在几点 了？
调用工具： ['get_current_datetime']
Assistant:  当前的时间是2025年4月26日17:01:33。不过，我注意到您提到“你很薄”，这似乎是一个打字错误，如果您有任何其他问题或者需要进一步的帮助，请告诉我！
User: exit
```

另外，我们也准备了一份可以展示的 Streamlit 应用，可以运行在本地，展示 Agent 的功能。`streamlit run web_demo.py` 来运行，以下为 Agent 运行效果。

![alt text](/img/happy-llm/7-images/7-3-streamlit-demo.png)

**参考文献**

[1] Hugging Face. (2023). *Open LLM Leaderboard: 开源大语言模型基准测试平台*. https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard  

[2] awacke1. (2023). *LMSYS Chatbot Arena Leaderboard: 大型语言模型竞技场评估平台*. https://huggingface.co/spaces/awacke1/lmsys-chatbot-arena-leaderboard  

[3] OpenCompass 团队. (2023). *OpenCompass: 大模型统一评测平台*. https://rank.opencompass.org.cn/home  

[4] OpenCompass 金融榜团队. (2024). *CFBENCHMARK: 金融领域大模型评测榜单*. https://specialist.opencompass.org.cn/CFBenchmark  

[5] OpenCompass 安全榜团队. (2024). *Flames: 大模型安全评测榜单*. https://flames.opencompass.org.cn/leaderboard  

[6] OpenCompass 通识榜团队. (2024). *BotChat: 大模型通用对话能力评测*. https://botchat.opencompass.org.cn/  

[7] OpenCompass 法律榜团队. (2024). *LawBench: 法律领域大模型评测*. https://lawbench.opencompass.org.cn/leaderboard  

[8] OpenCompass 医疗榜团队. (2024). *MedBench: 医疗领域大模型评测*. https://medbench.opencompass.org.cn/leaderboard  

[9] Zhi Jing, Yongye Su, and Yikun Han. (2024). *When Large Language Models Meet Vector Databases: A Survey.* arXiv preprint arXiv:2402.01763.

[10] Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, and Haofen Wang. (2024). *Retrieval-Augmented Generation for Large Language Models: A Survey.* arXiv preprint arXiv:2312.10997.

[11] Zhiruo Wang, Jun Araki, Zhengbao Jiang, Md Rizwan Parvez, 和 Graham Neubig. (2023). *Learning to Filter Context for Retrieval-Augmented Generation.* arXiv preprint arXiv:2311.08377.

[12] Ori Ram, Yoav Levine, Itay Dalmedigos, Dor Muhlgay, Amnon Shashua, Kevin Leyton-Brown 和 Yoav Shoham. (2023). *In-Context Retrieval-Augmented Language Models.* arXiv preprint arXiv:2302.00083.

