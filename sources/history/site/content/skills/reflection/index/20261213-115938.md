+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Reflection"
skill_id = "reflection"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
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

→ `cot`（思维链推理）、`agent-memory`（记忆）、`llm-eval`（评估反馈）、`cost-ctrl`（成本权衡）、`multi-agent`（评审角色）、`func-call`（工具反馈）
