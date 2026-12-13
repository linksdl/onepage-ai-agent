+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Reflection / Reflexion"
skill_id = "reflection"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 3
description = "Reflection 反思：生成-评审-修正循环、批评信号设计、自我纠错与迭代改进（Reflexion/Self-Refine），含对比表与面试追问链。"
math = false
+++

# Reflection 反思

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`reflection`

## 技能概述

Reflection（反思）让模型在输出后**自我评审、发现问题、再修正**，形成"生成 → 评审 → 修正"的循环，而不是一次成型。它模仿人类"写完检查、发现问题再改"的过程，能显著提升代码、推理、写作、Agent 任务的质量。代表工作：Reflexion（用语言反馈作为记忆迭代）、Self-Refine（自我批评再优化）、CriticGPT。

主线：**为什么需要反思 → 循环机制 → 批评信号设计 → 记忆与迭代 → 局限**。

```mermaid
flowchart TD
    A[任务] --> B[生成初稿 Actor]
    B --> C[评审 Critic<br/>找问题/打分]
    C --> D{通过?}
    D -->|否| E[批评信号<br/>具体反馈]
    E --> F[修正 Revise]
    F --> C
    D -->|是| G[最终输出]
    E --> H[经验记忆<br/>Reflexion 存入]
    H --> B
```

## 为什么需要反思

大模型一次生成容易出错（逻辑漏洞、代码 bug、事实错误、遗漏约束），但**验证/发现问题往往比一次性做对容易**（不对称性）。Reflection 利用这一点：让模型评审自己的输出、指出问题、针对性修正，多轮迭代逼近正确答案。在代码、数学、长文写作、Agent 规划上尤其有效。

## 循环机制

- **Actor**：生成候选输出；
- **Critic（评审者）**：检查并给出具体反馈（可以是同一个模型换提示词、独立模型、或外部工具如编译器/测试/规则检查器）；
- **Revise（修正）**：根据反馈改进输出；
- 循环直到通过评审或达最大轮数。

**批评信号设计**是关键：泛泛的"这不好"没用，要**具体、可执行**（"第3步的公式符号错了""这段缺少边界条件处理"）。有效来源：
- **外部反馈**：单元测试结果、编译器报错、执行轨迹（Agent）、规则校验——**最可靠**（见 `llm-eval`）；
- **自我批评**：模型自评（易过度自信/盲区，需精心提示）；
- **多模型交叉评审**：不同模型互查，减少同源盲点。

## Reflexion 与记忆

**Reflexion** 把每次失败的**语言化反思**（"我上次错在没有检查 X"）存入情景记忆，后续尝试时参考，实现试错学习（无需更新权重）。这对 Agent 多轮任务（如游戏、推理）有效。与 `agent-memory`/`cot` 相关。

**Self-Refine** 用同一模型迭代"生成-反馈-优化"，在不同任务上都能提升。**Self-Consistency**（多次采样投票）也是类似的"生成后处理"思路。

## 局限

- 自我评审可能**盲区**（自己看不出自己的错），外部反馈更可靠；
- 迭代可能**过修正**或来回震荡，需收敛条件；
- 每轮都调用模型，**成本/延迟增加**（见 `cost-ctrl`）；
- 评审标准要先定义好（rubric），否则方向跑偏。

| 方法 | 特点 |
| --- | --- |
| Reflexion | 语言反思 + 情景记忆 |
| Self-Refine | 自评自改循环 |
| CriticGPT/工具反馈 | 外部批评更可靠 |

## 代码：反思循环骨架

```python
def reflection_loop(task, llm, critic, max_rounds=3):
    draft = llm(f"完成任务：{task}")
    for _ in range(max_rounds):
        feedback = critic(f"审查以下输出，指出具体问题：\n{draft}")
        if "通过" in feedback or not feedback.strip():
            return draft
        draft = llm(f"根据反馈修正输出：\n反馈：{feedback}\n原文：{draft}")
    return draft

# critic 最好是外部工具：代码→跑测试，证明→形式验证
```

## 面试追问链

- **Q：为什么反思能提升质量？** → 验证比生成容易（不对称性），自我评审+针对性修正比一次成型更准。
- **Q：批评信号怎么设计才有效？** → 具体、可执行、基于事实；外部工具反馈（测试/编译）比自我批评可靠。
- **Q：Reflexion 和普通重试的区别？** → Reflexion 把失败反思存成语言记忆，指导后续尝试，是试错学习。
- **Q：自我评审的局限？** → 同源盲区、过度自信，看不出自己的错，需外部反馈/交叉评审。
- **Q：反思的代价？** → 每轮都调用模型，成本与延迟增加，需权衡收益（见 `cost-ctrl`）。
- **Q：怎么判断何时停止迭代？** → 评审通过、达到最大轮数、或输出不再改善（收敛）。
- **Q：Reflection 和 Chain-of-Thought 区别？** → CoT 是一次性逐步推理，Reflection 是生成后多轮评审修正（见 `cot`）。
- **Q：Reflection 在 Agent 里的应用？** → 任务失败后反思原因、调整计划重试（见 `reflection`/`agent-memory`/`cot`）。

## 推荐学习资源

- [Reflexion 论文](https://arxiv.org/abs/2303.11366)
- [Self-Refine 论文](https://arxiv.org/abs/2303.17651)
- [ReAct 论文](https://arxiv.org/abs/2210.03629)

## 关联技能点

→ `cot`、`memory`、`llm-eval`、`cost-ctrl`、`multi-agent`、`func-call`

<!-- audit-merge:reflexion -->

## Reflexion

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

→ `react`、`memory`、`agent-framework`、`agent-eval`、`agent-skills`、`rl-agent`
