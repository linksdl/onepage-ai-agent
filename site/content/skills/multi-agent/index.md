+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多 Agent 协作"
skill_id = "multi-agent"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 6
description = "多 Agent 协作：角色分工、消息传递、冲突消解、五种协作拓扑、拆分判据（紧耦合→单 Agent，可并行→扇出隔离）、四失效模式（错误放大/上下文分裂/成本爆炸/责任扩散），含对比表与面试追问链。"
math = false
+++

# multi-agent

> **等级**：进阶 ｜ **子领域**：多智能体编排 ｜ **技能 ID**：`multi-agent`

## 技能概述

多 Agent 系统让多个 LLM Agent 分工协作完成复杂任务（如软件团队：产品/架构/开发/测试）。但"多个 Agent"不总是更好——协作有通信开销、错误会互相放大。核心是判断**什么时候该拆、怎么组织拓扑、如何避免失效**。原则：紧耦合任务用单 Agent，可并行任务才扇出隔离。

```mermaid
flowchart TD
    A[任务] --> B{可并行/可隔离?}
    B -->|否,紧耦合| C[单 Agent]
    B -->|是| D[多 Agent 协作]
    D --> E[选拓扑: 中心化/层级/流水线/群聊/状态图]
    E --> F[消息传递 + 角色分工]
    F --> G[冲突消解]
    G --> H[结果汇总]
    I[四失效模式监控] --> D
```

## 五种协作拓扑

| 拓扑 | 结构 | 适用 |
|---|---|---|
| 中心化 | 中心 Agent 分派汇总 | 主从任务（见 multi-agent） |
| 层级 | 多级上下级 | 大型组织式任务 |
| 流水线 | 阶段串行衔接 | 固定流程（见 multi-agent） |
| 群聊 | 平等讨论 | 多视角碰撞、辩论 |
| 状态图 | 显式状态转移 | 强流程约束 |

## 拆分判据

- **紧耦合→单 Agent**：任务步骤强依赖、共享大量上下文，拆开反而增加通信成本与信息损失。
- **可并行→扇出隔离**：子任务独立、输入输出清晰，扇出给多个 Agent 并行执行再汇总。
- 判断标准：子任务间依赖少、上下文可隔离、失败可独立恢复。

## 四失效模式

1. **错误放大**：一个 Agent 的错误被下游当作输入继续放大。
2. **上下文分裂**：各 Agent 掌握信息不一致，决策矛盾。
3. **成本爆炸**：Agent 间反复对话、token 与调用量激增。
4. **责任扩散**：出错时无人负责，难以定位与追责。

对策：明确职责边界、共享关键状态、设置通信预算、单点问责（Orchestrator 兜底）。

## 代码：扇出协作骨架

```python
def fanout_collaborate(task, worker_agents, aggregator):
    subtasks = decompose(task)                   # 拆成独立子任务
    if tightly_coupled(subtasks):
        return single_agent_solve(task)          # 紧耦合回退单 Agent
    results = {}
    for st in subtasks:
        results[st.id] = worker_agents[st.role].run(st, shared_state)
    return aggregator(results)                   # 汇总 + 冲突消解
```

## 面试追问链

- **Q：多 Agent 一定比单 Agent 好吗？** → 不一定；紧耦合任务拆开会因通信开销和信息损失更差，只有可并行/可隔离任务才适合拆分。
- **Q：五种拓扑怎么选？** → 主从清晰选中心化，固定流程选流水线，多视角辩论选群聊，强流程约束选状态图。
- **Q：什么是错误放大？** → 一个 Agent 的错误输出被下游当真继续处理，错误层层传递放大；需交叉验证与关键节点把关。
- **Q：如何处理 Agent 间冲突？** → 共享关键状态、证据对比、投票/可信度加权、或交给 Orchestrator 裁决。
- **Q：成本爆炸怎么控制？** → 设置通信轮次上限、token 预算、尽早汇总而非无限讨论。

## 推荐学习资源

- [AutoGen: 多 Agent 对话框架](https://microsoft.github.io/autogen/)
- [MetaGPT: 软件公司式多 Agent](https://github.com/geekan/MetaGPT)
- [Anthropic: Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)

## 关联技能点

→ `multi-agent`、`agent-framework`、`state-machine`、`multi-agent`、`multi-agent`、`agent-eval`

<!-- merge:multi-agent -->

## 并入：multi-agent

### 技能概述

Orchestrator（主从编排）是 Agent 系统的核心模式：一个主 Agent（Orchestrator）负责理解任务、拆解分派、协调执行、汇总结果；多个 Worker（子 Agent 或工具）专注具体子任务。相比让所有 Agent 平等协作，主从模式职责清晰、可控性强，是工业界主流架构。

```mermaid
flowchart TD
    A[用户任务] --> B[Orchestrator<br/>规划与拆解]
    B --> C[任务分派]
    C --> D1[Worker 1: 检索]
    C --> D2[Worker 2: 分析]
    C --> D3[Worker 3: 执行]
    D1 & D2 & D3 --> E[结果汇总]
    E --> F{质量检查}
    F -->|不合格| B
    F -->|合格| G[返回用户]
```

### 核心职责

- **任务拆解**：把复杂任务分成可并行的子任务，明确每个 Worker 的输入输出。
- **分派策略**：静态 Worker 池 vs 运行时按需派生；按能力/负载选择。
- **结果汇总**：合并多 Worker 输出，处理冲突、去重、一致性校验。
- **生命周期与恢复**：管理 Worker 的创建/超时/重试，某 Worker 失败时的降级或重派。

### 模式对比

| 模式 | 特点 | 适用 |
|---|---|---|
| Orchestrator-Worker | 主从清晰、集中控制 | 大多数任务 |
| 流水线（Pipeline） | 阶段串行衔接 | 固定流程 |
| 群聊（Group Chat） | 平等讨论 | 需要多视角碰撞 |
| 状态机 | 显式状态转移 | 强流程约束 |

### 代码：Orchestrator 分派骨架

```python
def orchestrate(task, workers):
    subtasks = llm.plan(task)                 # 拆解
    results = {}
    for st in subtasks:
        w = pick_worker(st, workers)          # 选 Worker
        try:
            results[st.id] = w.run(st)
        except Exception as e:
            results[st.id] = {'error': str(e)}
            # 失败恢复：重试或重派
            results[st.id] = retry_or_reassign(st, workers)
    return llm.synthesize(task, results)      # 汇总
```

### 面试追问链

- **Q：Orchestrator 模式的核心价值？** → 集中规划与协调、职责清晰、可控可观测，避免多 Agent 平等协作的混乱与责任扩散。
- **Q：任务拆解粒度怎么把握？** → 太粗则 Worker 负担重、并行度低；太细则协调开销大；按可独立执行+可清晰定义输入输出为准。
- **Q：静态 Worker 池 vs 按需派生？** → 静态池启动快、资源可控；按需派生灵活、适合动态任务，但生命周期管理复杂。
- **Q：结果汇总如何处理冲突？** → 多源投票、可信度加权、交给 Orchestrator 辩证综合，或引入专门的评审 Agent。
- **Q：某 Worker 失败怎么办？** → 重试（带退避）、重派给其他 Worker、降级到简化策略，或把失败作为信息纳入最终结果的说明。

### 推荐学习资源

- [LangGraph：有状态的多 Agent 编排](https://langchain-ai.github.io/langgraph/)
- [Anthropic: Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)
- [AutoGen: 多 Agent 对话框架](https://microsoft.github.io/autogen/)

### 关联技能点

→ `multi-agent`、`planning`、`multi-agent`、`multi-agent`、`state-machine`

<!-- merge:multi-agent -->

## 并入：子 Agent 派发

### 技能概述

子 Agent 派发把复杂任务拆给隔离的执行单元：每个 Worker 拿到独立上下文、明确目标、预算和工具权限，完成后按统一 schema 回传结果。它适合并行检索、代码修改、批量评测和多视角审查。难点是上下文污染、任务边界不清、文件冲突、结果合并和失败回滚。

主线：**任务拆解 → Worker 派发 → 隔离执行 → 结果契约 → 合并校验 → 冲突处理**。

```mermaid
flowchart TD
    A[主任务] --> B[任务拆解]
    B --> C[Worker 1: 独立上下文]
    B --> D[Worker 2: 独立上下文]
    B --> E[Worker N: 独立上下文]
    C --> F[结构化结果]
    D --> F
    E --> F
    F --> G[主 Agent 合并]
    G --> H{冲突/失败?}
    H -->|是| I[补派/重试/人工]
    H -->|否| J[最终输出]
    C --> K[worktree 文件隔离]
    D --> K
    E --> K
```

### 核心机制

#### 1. 任务契约

派发任务必须包含：
- 目标与完成标准。
- 输入上下文的最小必要集合。
- 允许/禁止工具。
- token/时间/步数预算。
- 输出 schema。
- 失败时的回传格式。

不要把主 Agent 的全部历史丢给 Worker，否则上下文污染和成本都会失控。

#### 2. Worker 池 vs 按需派生

- 静态 Worker 池：角色稳定、可复用上下文，适合固定流水线。
- 运行时按需派生：按任务临时创建，适合探索型任务。
- 混合模式：核心角色常驻，临时任务按需 spawn。

#### 3. 文件隔离

并行代码修改必须使用：
- Git worktree：每个 Worker 独立目录。
- 临时分支：结果可审查后合并。
- 文件所有权表：同一文件尽量不派给多个 Worker。
- 只读共享资料：避免并发写。

#### 4. 结果回传与合并

结果应包含：
- status：ok/partial/failed。
- artifact 引用。
- 关键证据摘要。
- 置信度与未解决问题。
- 资源消耗。

主 Agent 合并前要验证事实一致、路径冲突和重复工作。

### 代码骨架

```python
def dispatch(task, worker_pool, budget):
    brief = {
        "goal": task.goal,
        "inputs": task.minimal_context,
        "allowed_tools": task.tools,
        "budget": budget,
        "output_schema": TaskResult.schema(),
    }
    worker = worker_pool.acquire(task.role)
    try:
        raw = worker.run(brief)
        return TaskResult.model_validate(raw)
    finally:
        worker_pool.release(worker)
```

工程要点：
- 派发前先判断任务是否真的可并行。
- 避免 Worker 之间直接共享可变状态。
- 所有子任务都要有幂等键，便于重试。
- 合并失败时保留各 Worker 原始输出供审计。

### 对比表

| 模式 | 隔离性 | 成本 | 适用 |
|---|---:|---:|---|
| 同上下文多角色 | 低 | 低 | 小任务讨论 |
| 独立上下文 Worker | 高 | 中 | 并行检索/分析 |
| worktree 并行改码 | 高 | 高 | 多模块修改 |
| 独立进程/容器 | 最高 | 高 | 不可信任务 |

### 面试追问链

- **Q：为什么子 Agent 需要上下文隔离？** → 防止无关历史和错误假设互相污染，同时控制成本。
- **Q：任务拆解过细会怎样？** → 协调成本和信息损失增加，结果难以合并。
- **Q：静态池和按需派生怎么选？** → 角色固定用池，任务多变用派生。
- **Q：并行改代码如何避免冲突？** → worktree 隔离、文件所有权、合并审查。
- **Q：结果回传为什么用 schema？** → 便于自动校验、合并和失败重试。
- **Q：子 Agent 失败怎么办？** → 按幂等键重试、缩小任务、升级主 Agent 或请求人工。

### 推荐学习资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [OpenAI Agents SDK 文档](https://openai.github.io/openai-agents-python/)
- [Anthropic Multi-agent 实践](https://www.anthropic.com/engineering/building-effective-agents)
- [Git Worktree 文档](https://git-scm.com/docs/git-worktree)

### 关联技能点

→ `agent-framework`、`agent-handoff`、`multi-agent`、`state-machine`、`sandbox`、`tool-routing`

<!-- merge:multi-agent -->

## 并入：multi-agent

### 技能概述

流水线编排（Pipeline Orchestration）把任务拆成固定阶段依次执行（如：检索→分析→生成→审核），每阶段输出是下阶段输入。相比自由协作，流水线结构清晰、可控、易调试，适合流程固定的任务。核心：阶段衔接、数据流、失败重试、断点恢复。

```mermaid
flowchart LR
    A[输入] --> B[阶段1<br/>检索]
    B --> C[阶段2<br/>分析]
    C --> D[阶段3<br/>生成]
    D --> E[阶段4<br/>审核]
    E --> F[输出]
    C -.失败.-> C
    D -.重试.-> D
```

### 核心机制

- **阶段衔接**：定义每阶段输入输出 schema，保证数据契约清晰。
- **数据流**：支持并行阶段（无依赖可并发）、条件分支（按结果走不同路径）。
- **失败重试**：单阶段失败可独立重试（带退避），不影响已完成阶段。
- **断点恢复**：记录每阶段状态，崩溃后从断点继续而非重头再来。

### 模式对比

| 模式 | 特点 | 适用 |
|---|---|---|
| 串行流水线 | 阶段顺序执行 | 强依赖流程 |
| DAG 编排 | 支持并行/分支 | 复杂依赖 |
| 状态机 | 显式状态与转移 | 强流程约束 |
| Orchestrator | 主 Agent 动态规划 | 非固定流程 |

### 代码：带重试的流水线骨架

```python
def run_pipeline(stages, data, state_store):
    for stage in stages:
        if state_store.done(stage.id):
            data = state_store.load(stage.id)
            continue
        for attempt in range(stage.max_retry):
            try:
                data = stage.run(data)
                state_store.save(stage.id, data)
                break
            except Exception:
                if attempt == stage.max_retry - 1: raise
                backoff(attempt)
    return data
```

### 面试追问链

- **Q：流水线 vs Orchestrator 怎么选？** → 流程固定、阶段明确用流水线（可控可调试）；流程动态、需 AI 规划用 Orchestrator（灵活）。
- **Q：为什么要断点恢复？** → 长流程可能中途失败，记录每阶段状态可从断点续跑，避免重复计算与费用。
- **Q：如何处理阶段失败？** → 单阶段独立重试（指数退避）、降级策略、或跳过非关键阶段。
- **Q：并行阶段如何保证正确？** → 用 DAG 明确依赖关系，无依赖阶段可并发，汇合阶段等所有前驱完成。
- **Q：数据契约为什么重要？** → 阶段间靠 schema 传递，契约清晰才能独立开发/测试各阶段，避免隐式耦合。

### 推荐学习资源

- [LangGraph：DAG 式工作流](https://langchain-ai.github.io/langgraph/)
- [Apache Airflow：工作流编排](https://airflow.apache.org/)
- [Temporal：持久化工作流](https://temporal.io/)

### 关联技能点

→ `multi-agent`、`state-machine`、`func-call`、`agent-framework`、`hitl`、`observability`

<!-- merge:multi-agent -->

## 并入：一致性裁决

### 技能概述

多 Agent 系统里，多个成员可能对同一问题给出**不同甚至矛盾的结论**（多个专家的诊断、多个模型的答案、多个传感器的判断）。一致性裁决要解决：如何把分歧**聚合成一个可信决策**——投票、加权投票、置信度融合、Borda 排序、讨论达成共识，或引入裁判 Agent。它不同于分布式系统的共识算法（Raft/Paxos 解决"副本状态一致"，见 `blackboard` 的一致性），这里关注**结论层面的决策融合**。核心挑战：处理**相关性偏差**（多个 Agent 犯同样错）、**权重分配**、**死 break 时的兜底**。

主线：**分歧来源 → 投票机制 → 加权与置信度 → 讨论/裁判 → 兜底与审计**。

```mermaid
flowchart TD
    A[多Agent 各自结论] --> B{分歧?}
    B -->|一致| C[直接采纳]
    B -->|分歧| D[投票/加权聚合]
    D --> E{达到共识阈值?}
    E -->|是| F[采纳多数结论]
    E -->|否| G[讨论/裁判Agent]
    G --> H{仍无法裁决?}
    H -->|是| I[兜底: 人工/保守策略]
    H -->|否| F
    F & I --> J[记录依据+置信度]
```

### 分歧来源

- **异构性**：不同模型/提示/数据源，天然给出不同答案；
- **不确定性**：每个 Agent 的输出是概率性的，采样不同导致分歧；
- **错误相关**：多个 Agent 可能**犯相同的错**（同源训练数据/相同误导输入），导致"多数投票"也错——这是关键陷阱；
- **信息不对称**：看到不同上下文，结论不同但都合理。

### 裁决机制对比

| 机制 | 做法 | 优点 | 局限 |
| --- | --- | --- | --- |
| 多数投票 | 取最多票的结论 | 简单、抗随机错误 | 对相关错误无效、平票 |
| 加权投票 | 按能力/历史准确率加权 | 利用差异可靠性 | 权重难校准 |
| 置信度融合 | 结合各自置信度 | 细腻 | 置信度需校准（见 `cascade`） |
| Borda / 排序融合 | 对多个候选排序计分 | 比简单投票信息多 | 需输出排序 |
| 讨论/辩论 | Agent 互相交换理由迭代 | 可纠正错误 | 成本高、可能被说服错 |
| 裁判 Agent | 更强模型/专门评委裁决 | 高质量 | 单点依赖、judge 偏差（见 `bench-embodied`） |
| human-in-the-loop | 交人类裁决 | 最可靠 | 慢、需人工 |

**自一致性（self-consistency）** 是单模型多次采样投票的特例（见 `prompt-eng`），依赖"正确答案更可能收敛"。

### 冲突消解实践

- **设共识阈值**：不仅看最多票，还要求超过一定比例（如 2/3）才采纳，否则升级；
- **按证据裁决**：要求 Agent 附理由/证据，裁决时看证据质量而非只数人头（见 `ad-interpret` 的决策归因）；
- **去相关**：有意让投票者用**不同模型/不同提示/不同数据视角**，降低相关错误；
- **分层**：简单多数决快速通道 + 分歧时升级裁判/人工；
- **可审计**：记录每个 Agent 的结论、权重、投票过程与最终依据（见 `observability`、`agent-handoff`）。

### 与分布式共识的区别

- **分布式共识**（Raft/Paxos/区块链）：多个副本就"同一个值/顺序"达成一致，容忍节点故障、网络分区，保证一致性/可用性；
- **多 Agent 裁决**：聚合不同智能体的**判断/结论**，容忍意见分歧与相关错误，追求决策质量。
- 前者是系统工程问题（状态复制），后者是决策融合问题（结论聚合）。黑板的并发一致性见 `blackboard`。

### 面试追问链

1. **Q**：多数投票什么时候会失效？
   **A**：当多个 Agent 犯**相关错误**（同源数据/共同误导导致同样错）时，多数票也可能错；此外平票无结论、或多数是低质量答案也会失效。缓解：去相关（异构模型/视角）、设共识阈值、看证据质量、必要时升级裁判。
2. **Q**：加权投票的权重怎么定？
   **A**：可按历史准确率、任务专长、置信度、数据源可靠性设定，并用历史数据校准；但要防止权重偏差导致"权威说了算"，需定期评估与更新。
3. **Q**：多 Agent 裁决和分布式共识（Raft）的区别？
   **A**：分布式共识让多个副本就同一状态达成一致（工程一致性问题）；多 Agent 裁决是融合不同智能体的判断以得到高质量决策（决策融合问题），容忍的是意见分歧而非节点故障。
4. **Q**：为什么分歧时要"看证据"而不只数票？
   **A**：票数相同不代表论据质量相同；要求 Agent 附理由/证据，裁决者可判断哪个更可靠，避免被"人多但都错"或"自信但错误"带偏。

### 推荐学习资源

- [Self-Consistency 论文 (arXiv:2203.11171)](https://arxiv.org/abs/2203.11171)
- [Debate 论文 (arXiv:2210.10802)](https://arxiv.org/abs/2210.10802)
- [多 Agent 协作综述 (arXiv:2402.01680)](https://arxiv.org/abs/2402.01680)

### 关联技能点

→ `blackboard`、`agent-framework`、`agent-eval`、`cascade`、`bench-embodied`、`agent-safety`
