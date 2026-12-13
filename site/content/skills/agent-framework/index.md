+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Agent 框架工程"
skill_id = "agent-framework"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:25"
version = 4
description = "Agent 框架工程：状态机式编排（LangGraph）、断点恢复、人机协同、显式状态图、行为树、重试预算与无进展检测，含对比表与面试追问链。"
math = false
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
- **可解释**：把决策依据写进 State/trace 供人 review（见 `ad-interpret`、`tracing`）。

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


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程精讲整合：通用 Agent：原理与实现（整合自《具身智能基础》主题 20，与上文基础讲解互补）

> 本节把公开课程《具身智能基础》主题 20「通用 Agent：原理与实现」的讲义实质内容消化整理后整合进来，与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。

### 具身智能 Agent（一）：通用 Agent：原理与实现
- **从通用 Agent 到可训练的 Robot-Use Agent**
- **2026-12-11 · 第五版拆分修订**

### 先看一个真正需要 Agent 的任务
- 用户要求：“读取 sales.csv，找出销售额最高的月份，并生成图表。”普通 LLM 可以生成 Python 代码，但如果没有文件读取和执行工具，就无法确认文件是否存在，更无法证明图表已经生成。固定脚本可以完成这项工作，但文件名变化、列名不一致或数据缺失时，需要程序员预先处理这些情况。Agent 则可以查看目录、检查数据、根据执行错误修正操作，直到得到真实结果。

### 模型不等于执行系统
- LLM 接收文本并预测后续 token，VLM 还可以接收图像等视觉输入。模型生成 `read_file("a.csv")` 并不会自动打开文件；只有可信程序解析并执行这个请求，外部状态才可能改变。Agent 是由模型、工具和执行基础设施组织起来的任务系统。本讲义采用下表的工作定义，不要求所有框架使用相同术语。

### 同一请求的三种执行方式
- 假设用户问“库存是否满足 5 件需求”。Chatbot 依据已有文本回答；固定 Workflow 执行查询、比较并返回；Agent 在查到 A 仓仅有 3 件时，可决定查询 B 仓、判断结果或报告无法验证。区别在于谁决定下一步，而不是是否使用语言模型。确定性的工作通常应由程序完成，灵活性留给不确定决策；自主性不意味着无限权限。
- **理解检查。** 为什么不改变模型权重，仅增加一个可靠的查询工具，就可能提高任务成功率？参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

### 先理解模型到底生成了什么
- 假设模型要输出 `get_price("apple")`。它并不是一次性选择一个完整的 Python 函数，而是根据已有输入逐步生成 token。为了说明概率的含义，假设一个三 token 动作的条件概率分别为 0.8、0.9、0.5，那么整个序列的概率为 0.36。实际 tokenizer 的拆分不一定对应函数名或单词，这里的数字只是教学假设。Harness 在拿到完整且合法的调用后，才负责执行它。
- 训练时可以提高某段正确代码的生成概率；推理时则可以依据工具反馈让下一次生成有所不同。这两种变化一个发生在模型参数中，一个发生在模型输入中，不能混为一谈。

### 从文本到决策概率
- 例如生成一个工具调用时，工具名、引号、参数和括号都是 token 序列的一部分。后训练将改变这些条件概率；推理时更新历史通常不改变 $\theta$。

### Messages 与上下文窗口
- 模型只看到本次请求携带的信息，不会自动看见 Python 进程中的变量。假设上下文窗口为 4096 token，系统、工具、任务和历史分别占 300、500、100、2600，合计 3500，只余 596 token。若希望预留 800 个输出 token，至少需要减少 204 token 的输入。真实计数由 tokenizer 和多模态 processor 决定。
- 这是示意消息格式，不是某个服务的原生协议。工具结果缺失时，模型不能知道库存为 3。参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C6](https://huggingface.co/docs/transformers/chat_templating)。

### 为什么不能直接把一个 Python 字典交给模型？
- 一个模型服务可能接受 `messages` 列表，但模型内部并不处理 Python 字典。模板先将消息串联为带角色边界的序列，再由 tokenizer 转换成整数。下面是简化的示意，不是 Qwen 等模型的真实特殊 token：
- 最后一个角色标记告诉模型从哪里开始生成下一条回答。工具反馈 `3` 必须位于工具角色而不是模型自己的回答中，训练时还要用同一边界区分输入和监督标签。对于 VLM，还需由 processor 将图像与文本位置对应起来。
- 应用层 Messages 是结构化对象，而模型接收的是 token ID。Chat Template 将角色、工具 schema、历史调用与生成起点转为模型训练时使用的格式。不同模型的角色标记、结束标记、图片占位符和工具语法不一定兼容。
- **依赖 Transformers 的示意接口。** 已加载与目标模型匹配的 tokenizer 后：

### Exact tool serialization depends on the model template.
- Model Interface 负责生成请求、采样参数、流式输出、结束标记和失败处理。模型服务返回的是生成结果；Parser 还要区分自然语言、调用和完成信号。训练与部署必须使用兼容模板；否则即使语义正确，也可能无法解析工具调用或正确定位监督 token。
- **理解检查。** 如果 SFT 时使用一种角色格式，部署时使用另一种，会出现什么问题？参考：[C6](https://huggingface.co/docs/transformers/chat_templating) [C10](https://huggingface.co/docs/trl/sft_trainer)。

### Teaching dispatcher for a single trusted tool.
- 实际 Agent 中，`call` 由模型生成，而不是手写；模型要先看到工具说明。Harness 检查参数、执行 `get_price`，把 `5.0` 写入 Tool Message。模型在下一轮才能回答 15 元。上面的单工具分发演示不具备完整的权限验证，第 6 章会进一步完善。
- 对于“三个苹果加两个香蕉”，结构化工具调用可以分别取得两个价格，然后让模型或程序进行计算。Code Agent 则可在一次代码调用中组合两个工具与算术运算：

### Example code action
- CodeAct 的价值是让一个动作包含多个操作及局部逻辑，不是让模型获得任意系统访问权。原生 Function Calling 也可能一次发出多个独立调用，因此不能简单认为结构化 Agent 永远需要更多模型轮数。

### 工具契约
- 工具由名称、描述、输入 schema、可信实现和结果/错误契约组成。Schema 告诉模型如何构造参数，但真正的类型、范围、权限和资源校验必须由 Host 执行。

### 三种动作表示
- JSON Agent 生成结构化名称与参数，Host 自行解析。原生 Function Calling 采用模型服务的专门调用协议，语义相近但封装不同。CodeAct（代码式 Agent）生成一段程序，可以使用变量、循环、分支和多个 API。它仍然通过工具调用环境，而不是获得任意系统权限。

### A conceptual code action, not a tool implementation.
- 独立工具便于逐项授权；代码可一次组合多项操作，减少模型调用但扩大单次动作的副作用范围。工具生命周期为：生成、解析、注册表查找、校验、执行、结果序列化、反馈。应区分格式错误、业务失败和系统故障；只在确认幂等或无副作用时自动重试。

### 看一条有错误恢复的完整执行记录
- 第 2 轮不是预先写死的步骤，而是第 1 轮 Observation 触发的决策。ReAct 是推理与行动交替的交互方式；Chain-of-Thought 主要描述分步推理，未必与环境交互；Planning 先形成子目标，执行时仍可采用 ReAct。它们并不互斥。
- ReAct 将推理与行动交替组织。Thought 指决策过程，不要求系统保存模型完整内部推理。设任务为 $\ell$，第 $k$ 轮历史为 $h_k$、外部状态为 $s_k$，动作与反馈满足：
- 模型未必观察到真实 $s_k$，只能利用反馈推断。如果读取 `sales.csv` 返回不存在，下一轮可以调用 `list_files()`，再读取实际名称；固定脚本则需要预设这一分支。新的 Observation 改变下一步行动，这是闭环的本质。

### 阅读代码前：先理解 Harness 的五步循环
- 以下五步是前面所有工具和执行架构的共同基础。真实程序中的 Parser、权限校验、异常处理和日志都是为了让这五步可靠运行，而不是另一个决策模型。
- 下面的库存程序采用一个非常小的 Mock Model，以便学生先运行 Harness，不需要配置任何 API key。跟踪 `run_episode(5)` 时，初始历史为空，第一次查询 A 得到 3；第二次查询 B 得到 4；第三次模型看到总数达到 7，提出结束。独立 Checker 检查答案。这就是前面通用 Agent 循环的可运行版本。
- 下面将 Model Interface、Tool Registry、Validator、Executor、Context Update 与 Checker 连成一个完整程序。任务是在两个仓库查询足够的库存。Mock 模型依据已观测结果选择下一步，不调用在线模型。代码可独立运行；它不是通用生产运行时。

### 程序如何对应架构？
- 接入真实 LLM 时，将 history 转为 Messages，提供工具 schema、任务及规则，把模型响应解析为结构化 action。需要补充异常处理、调用 ID、并发依赖、持久化与授权。Mock 故意知道仓库名称，但不直接读取库存；Checker 才读取完整真实状态。

### 一次代码会话与两轮模型调用
- 考虑第一轮代码 `x = read_stock("A")`，第二轮代码 `print(x + 2)`。如果每次代码调用都会启动一个新的 Python 进程，那么第二轮可能出现 `NameError`。Persistent Session 则能够保存第一轮变量 `x`。但如果第一轮的值没有通过工具结果或变量名反馈给模型，模型未必知道下一轮应使用哪个变量。

### 三种不同状态
- 一次任务运行称为 Episode；Session 支撑该运行，保存状态并管理资源。删除对话不会自动删除 Python 变量；重启 Worker 不会撤销数据库写入。可运行 Python：

### 代码执行的信任边界
- 模型代码是不可信输入。Sandbox 通过系统级隔离限制文件、网络、CPU、内存、进程与密钥；Proxy 仅把受控 RPC 请求交给可信 Host，Host 检查参数和权限后执行 Backend。仅禁止 Python import 或使用一个字典模拟 Proxy 并不是安全沙箱。
- 初始化创建会话、工具和连接；运行中控制时间、预算、调用与异常；结束时取消未完成任务并回收资源。若 Worker 崩溃，必须重新检查外部状态，明确哪些变量丢失、哪些动作可能已经发生。参考：[C2](https://building-a-coding-agent-from-scratch-course.decodingai.com/) [C4](https://vercel.com/academy/build-ai-agent-harness)。

### 一个上下文如何构造？
- 假设 Agent 已经执行了十次工具调用，但现在只需要检查 B 仓。每次推理并不一定要发送十次完整输出。Harness 可以保留原始日志，然后构造当前任务的简洁 Context：系统规则、用户要求、B 仓最新数据、尚未完成的目标与必要工具说明。这样做不改变 LLM 权重，也不删除外部原始日志。
- Context Engineering 决定模型每次看到什么；Prompt 是其中表达规则和目标的部分。可将 Context 构造表示为：
- 其中 $m_k$ 是检索到的记忆，$\mathcal T$ 是可用工具。工作记忆保存当前变量和任务进度，短期记忆保存近期反馈，长期记忆保存跨任务知识，Episodic Memory 保存历史经历，Procedural Memory 保存可复用流程。这些分类可以重叠，并非模型内部固定存储区。

### 长程上下文的管理
- 保留固定规则、当前任务、有效工具说明、最近观测和关键失败信息。原始日志另存，历史摘要只作为压缩视图。例：A 仓 0 件，B 仓 3 件，下单被拒绝，尚无审批。摘要必须保留「未下单」「权限不足」而不能写成「库存查询与下单已完成」。最新可信观察优先于过时记忆；外部文本不能覆盖系统权限。
- **理解检查。** 如果 Python 变量 `x` 仍存在但对话摘要删除了它的名字，模型是否一定能继续使用它？参考：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C4](https://vercel.com/academy/build-ai-agent-harness)。

### 同一个任务，四种执行架构
- 仍然使用“分析销售数据并生成报告”这个任务。固定 Workflow 的代码预先规定读取、清洗、统计和报告；ReAct Agent 读取后根据数据质量决定是否清洗；Plan-and-Execute 先生成任务计划，再逐项执行并根据反馈修订；Multi-Agent 将任务分给数据、分析和报告角色，协调彼此输出。
- 框架的区别不在于神经网络结构，而在于执行顺序由谁决定。一个实际系统可以在固定安全工作流中使用 ReAct 或 Plan-and-Execute。
- Planning 不是必需的独立神经网络；可以由同一模型执行。计划是未来行为假设，不能代替执行结果。若库存查询超时，不能将超时视作零库存；应判断是否可安全重试、换工具或停止。多 Agent 引入独立上下文和工具权限，也引入通信成本与一致性风险，不必然优于单 Agent。
- Tool 是可直接调用的能力；Skill 是可复用的任务知识或过程，可以是文字说明、受控程序或已训练策略。文字 Skill 不会自动执行动作；程序 Skill 则可直接组合确定性工具。两者都需要明确启动条件和结果，学习策略还需要控制预算与终止条件。

### 先把 Framework 映射回已学会的 Harness
- smolagents 的 CodeAgent 可以理解为已经实现好的 Agent Loop 加上代码执行器；LangGraph 将同一个 Loop 写成显式状态图，LLM Node 根据当前 State 产生决策，Conditional Edge 决定下一节点是否为 Tool Node；LlamaIndex 则突出知识检索器与数据工具。三者并不是不同的模型训练算法。
- 对于“比较两篇论文”的任务，普通 RAG 可能只检索一次，Agentic RAG 则可能先查论文 A，再查论文 B，发现实验设置不一致后进一步检索。检索结果不是模型训练标签，只是这次推理新增的 Context。
- Agent Framework 封装上述运行机制，不是新的模型训练算法。理解第 6 章后再使用框架，才能知道框架替你实现了什么。
- 例如 smolagents 中可以用 `@tool` 注册带有类型和描述的函数，再由 `CodeAgent` 组织模型调用和代码执行。具体模型参数和依赖版本见官方文档；不应在没有安全配置的情况下执行任意生成代码。

### RAG 与 Agentic RAG
- 普通 RAG 先按固定流程检索文档 $d=\operatorname{Retrieve}(q)$，再生成 $y\sim p_\theta(\cdot\mid q,d)$。Agentic RAG 将检索器作为 Tool，由模型决定是否搜索、如何改写关键词、是否读取全文以及是否继续检索。多轮主动检索可以覆盖复杂问题，但增加延迟；应独立核查来源、时间和相关性。

### 11. Agent Trace、Observability 与 Evaluation
- Trace 是一次任务的执行记录，包括任务、模型和 Prompt 版本、调用 ID、动作、真实反馈、结束原因、时间和资源。Logging 记录事件，Tracing 串联任务路径，Monitoring 关注长期表现，Evaluation 用独立标准判断结果。保存原始数据时还要遵守隐私与权限约束。
- 若 4 次任务中模型声称 3 次成功，而 Checker 只确认 2 次，真实成功率为 50%，错误声称有 1 次。还应测量可靠性、非法请求拒绝率、错误恢复率、token 消耗和墙钟延迟。单元测试验证工具，集成测试验证执行链，端到端评估验证任务。训练、验证和测试集应分开，避免同一任务泄漏。

### 相同成功率是否意味着相同能力？
- 以下是教学假设。两种 Agent 都达到 80% 成功率，但第二种使用更少的工具调用和 token，平均耗时也更短。评估要同时比较任务正确性、可靠性和效率，而不是只看一个数字。
- **阶段验收。** 学生能独立实现最小工具调用循环，区分三种状态，解释模板、工具安全和成功判定，并导出真实 Trace。此时才适合进入训练。HF Agents Course 的综合评估与可观测性专题可作为延伸阅读：[C1](https://huggingface.co/learn/agents-course/en/unit1/introduction) [C16](https://huggingface.co/learn/agents-course/unit0/introduction)。

完整推导、公式与配套实验见课程原文：[通用 Agent：原理与实现 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [ReAct 论文 (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)
- [Behavior Trees in Robotics (arXiv:1709.00084)](https://arxiv.org/abs/1709.00084)
- [LlamaIndex Agents](https://docs.llamaindex.ai/en/stable/module_guides/delegating/)

## 关联技能点

→ `agent-handoff`、`agent-eval`、`agent-product`、`a2a`、`mcp`、`tracing`
