+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多 Agent 协作"
skill_id = "multi-agent"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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
| 中心化 | 中心 Agent 分派汇总 | 主从任务（见 orchestrator） |
| 层级 | 多级上下级 | 大型组织式任务 |
| 流水线 | 阶段串行衔接 | 固定流程（见 pipeline-orch） |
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

→ `orchestrator`、`agent-framework`、`state-machine`、`pipeline-orch`、`subagent-dispatch`、`agent-eval`

