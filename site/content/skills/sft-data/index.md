+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "指令数据合成"
skill_id = "sft-data"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 2
description = "指令数据合成：Self-Instruct、Evol-Instruct、Magpie、多智能体协同与质量过滤。"
math = false
+++

# 指令数据合成

> **等级**：高阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`sft-data`

## 技能概述

高质量 SFT 数据决定后训练上限，但人工标注昂贵。指令数据合成通过强模型自生成、演化、反思改写和评判来扩大规模：Self-Instruct 从种子任务生成新指令；Evol-Instruct 对任务做深度/广度演化；Magpie 利用模型对话模板自举用户指令；多智能体流程把生成、反思、改写、评判拆开。关键不是"生成更多"，而是可控的多样性、难度和正确性。

主线：**种子任务 → 指令演化/自举 → 多智能体生成 → 多维过滤 → 去重平衡 → SFT 验证**。

```mermaid
flowchart TD
    A[种子指令池] --> B[Self-Instruct / Evol-Instruct]
    A --> C[Magpie 自举用户指令]
    B --> D[Generator 生成回答]
    C --> D
    D --> E[Reflector 指出问题]
    E --> F[Rewriter 改进答案]
    F --> G[Judge 打分]
    G --> H{PPL/多样性/难度/安全过滤}
    H -->|通过| I[加入 SFT 数据]
    H -->|失败| J[丢弃或回到改写]
```

## 核心机制

### 1. Self-Instruct

流程：
1. 人工写少量种子任务。
2. 模型生成新指令。
3. 过滤相似/无效指令。
4. 生成回答并加入池子。
5. 迭代扩展。

风险是模型偏好重复自身风格，导致分布塌缩。

### 2. Evol-Instruct

演化策略：
- 增加约束、推理步骤、领域知识。
- 改成更具体或更抽象。
- 组合多个任务。
- 替换实体与场景，做广度扩展。

必须检测演化是否成功：任务是否真的更难、是否仍可回答、是否保持语义合理。

### 3. Magpie

Magpie 利用 instruct 模型对话模板：给模型一个只有 user 角色的前缀，让它自然补全用户请求，无需人工种子即可生成多样指令。适合大规模冷启动，但需要严格过滤低质量、重复和越界请求。

### 4. 多智能体协同

角色拆分：
- Generator：生成候选答案。
- Reflector：指出逻辑、事实、格式问题。
- Rewriter：根据反馈改写。
- Judge：按 rubric 打分。

这种流程能把"一次生成"变成"生成—批判—改进"闭环，尤其适合数学、代码和长文任务。

### 5. 过滤指标

- PPL：过滤不自然文本，但低 PPL 不等于高质量。
- Embedding 去重：删除近似重复指令。
- 难度分级：按答案长度、工具调用、推理步数或 judge 评分分层。
- 事实/安全校验：规则、检索或 verifier。
- 平衡：任务类型、语言、长度、拒绝/回答比例。

## 代码骨架：合成流水线

```python
def synthesize_sft(seed_tasks, generator, reflector, judge, filters):
    pool = list(seed_tasks)

    for round_idx in range(N_ROUNDS):
        new_tasks = generator.generate_instructions(pool)
        new_tasks = deduplicate_by_embedding(new_tasks)

        for task in new_tasks:
            ans = generator.answer(task)
            feedback = reflector.review(task, ans)
            ans = generator.rewrite(task, ans, feedback)
            score = judge.score(task, ans)
            if all(f(task, ans, score) for f in filters):
                pool.append((task, ans, score))

    return balance_by_difficulty_and_type(pool)
```

工程要点：
- 种子集质量比数量更重要。
- 强模型生成的数据要标注来源与生成参数。
- Judge 也有偏好，应引入 rubric 与交叉验证。
- 合成数据必须与真实人工数据混合训练，定期评估是否污染风格。

## 对比表

| 方法 | 数据成本 | 多样性 | 主要风险 |
|---|---:|---:|---|
| 人工标注 | 高 | 高 | 规模受限 |
| Self-Instruct | 低 | 中 | 风格塌缩 |
| Evol-Instruct | 低 | 中高 | 演化失败/不可答 |
| Magpie | 极低 | 高 | 质量参差 |
| 多智能体 | 中 | 高 | 成本与 judge 偏差 |

## 面试追问链

- **Q：合成 SFT 数据为什么有效？** → 强模型可提供大量结构化示范，经筛选后能覆盖长尾任务。
- **Q：Self-Instruct 的塌缩如何缓解？** → 引入外部语料、多模型生成、embedding 去重和难度分层。
- **Q：Evol-Instruct 怎么判断演化成功？** → 检查任务是否更具体/更难且仍可回答，并用 judge 或规则过滤。
- **Q：Magpie 为什么能生成用户指令？** → 对话模板已经定义了角色结构，补全 user 角色即可自举请求。
- **Q：PPL 过滤为什么不够？** → 流畅文本仍可能事实错误或逻辑混乱，需要事实与安全校验。
- **Q：合成数据会不会降低模型能力？** → 会。风格单一、错误标注或过度模板化都会污染模型，必须小步验证。

## 推荐学习资源

- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560)
- [WizardLM: Empowering Large Language Models to Follow Complex Instructions](https://arxiv.org/abs/2304.12244)
- [Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing](https://arxiv.org/abs/2406.08464)
- [Hugging Face Alignment Handbook](https://github.com/huggingface/alignment-handbook)

## 关联技能点

→ `sft`、`llm`、`embodied-data`、`data-pipeline`、`prompt-eng`、`distill`

