+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Reflexion"
skill_id = "reflexion"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "语言化经验、失败轨迹反馈与再尝试、Actor/Evaluator/Self-Reflection 三角分工、无梯度语言强化学习。"
math = false
+++

# Reflexion

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`reflexion`

## 技能概述

Reflexion 把"失败后的反思"变成 Agent 的显式记忆更新：执行者产生轨迹，评估器判断成败，反思器把失败原因写成自然语言经验，下一轮执行时把经验作为上下文注入。它不需要梯度更新，而是用语言作为策略改进的载体，因此特别适合工具调用、代码修复、搜索决策和长程任务重试。

核心分工：**Actor 做事，Evaluator 判分，Self-Reflection 写教训**。

```mermaid
flowchart TD
    A[任务 x + 记忆 m] --> B[Actor 生成轨迹 τ]
    B --> C[环境/评估器给出奖励 r]
    C --> D{成功?}
    D -->|是| E[写入成功经验]
    D -->|否| F[Self-Reflection 生成失败总结]
    F --> G[更新语言记忆 m]
    G --> H[下一轮重试]
    E --> I[返回答案]
    H --> B
```

## 核心机制

### 1. 三角色结构

- **Actor**：根据任务与记忆生成动作序列，通常复用 ReAct 式"思考—行动—观察"循环。
- **Evaluator**：用规则、单元测试、外部反馈或模型打分给出标量/文本评价。
- **Self-Reflection**：把失败轨迹压缩为可执行建议，例如"先检查边界条件再提交代码"。

与参数更新不同，Reflexion 的状态更新是：
$$
m_t=\mathrm{Reflect}(m_{t-1},\tau_t,r_t),\qquad a_{t+1}\sim\pi(\cdot\mid x,m_t)
$$
其中 $m_t$ 是自然语言记忆，$\pi$ 本身不更新。

### 2. 记忆粒度

反思记忆可以分三层：
- **情节记忆**：本次失败发生了什么。
- **语义记忆**：抽象出的通用规则。
- **工作流记忆**：下一步应该先做什么、避免什么。

高质量反思应满足：
- 归因到可控行为，而不是"我不够聪明"这类空话。
- 指向下一步动作，例如"检索时先限定时间范围"。
- 尽量短，避免把长轨迹原样塞回上下文。
- 能区分偶发错误与系统性策略错误。

### 3. 与 ReAct / RLHF 的区别

| 维度 | ReAct | Reflexion | RLHF/PPO |
|---|---|---|---|
| 改进信号 | 当前观察 | 失败后的语言反思 | 标量奖励与梯度 |
| 是否改参数 | 否 | 否 | 是 |
| 纠正时机 | 单步内 | 跨回合重试 | 训练阶段 |
| 成本 | 低 | 中，需多次调用 | 高，需要训练资源 |
| 适用场景 | 工具推理 | 代码修复、重试型任务 | 稳定偏好优化 |

## 代码骨架：反思循环

```python
def solve_with_reflexion(task, max_trials=3):
    memory = []

    for trial in range(max_trials):
        trace = actor.run(task, memory=memory)
        score, feedback = evaluator.check(trace)

        if score >= 0.9:
            return trace.final_answer

        lesson = reflector.write(
            task=task,
            trace=trace.short_summary(),
            feedback=feedback,
            prev_memory=memory,
            style="one actionable rule",
        )
        memory.append(lesson)

    return trace.final_answer
```

工程实现中要注意：
- 反思器看到的应是结构化摘要，而非完整日志，避免上下文膨胀。
- Evaluator 必须稳定；错误的失败信号会让 Agent 学到错误教训。
- 反思次数要有上限，否则容易陷入"越反思越长"的循环。
- 对可验证任务优先使用单测/编译器/规则校验作为评估器。

## 面试追问链

- **Q：Reflexion 为什么叫"语言强化学习"？** → 它用自然语言反馈改变下一次决策条件，而不是用梯度修改模型参数。
- **Q：它和 self-consistency 有什么不同？** → self-consistency 主要对多条答案投票；Reflexion 会从失败中生成可复用经验并重试。
- **Q：Evaluator 设计的关键是什么？** → 反馈必须与真实目标对齐。可验证任务用规则/测试，开放任务用 rubric 或多评估器交叉校验。
- **Q：什么任务不适合 Reflexion？** → 单次决策、无法获得有效反馈、重试代价过高的任务。
- **Q：如何防止记忆污染？** → 对反思做去重、置信度标注和定期压缩，只保留被后续轨迹验证过的规则。
- **Q：Reflexion 与 Agent 记忆系统的关系？** → Reflexion 是记忆写入策略，回答"失败后写什么"；记忆系统还负责检索、遗忘、索引与权限隔离。

## 推荐学习资源

- [Reflexion: Language Agents with Verbal Reinforcement Learning (arXiv:2303.11366)](https://arxiv.org/abs/2303.11366)
- [ReAct: Synergizing Reasoning and Acting in Language Models (arXiv:2210.03629)](https://arxiv.org/abs/2210.03629)
- [Voyager: An Open-Ended Embodied Agent with Large Language Models (arXiv:2305.16291)](https://arxiv.org/abs/2305.16291)
- [Tree of Thoughts (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601)

## 关联技能点

→ `react`、`memory`、`agent-framework`、`agent-eval`、`agent-skills`、`rl-agent`、`prompt-eng`、`llm`、`code-as-action`
