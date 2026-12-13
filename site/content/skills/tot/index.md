+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Tree-of-Thought"
skill_id = "tot"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "思维树：分支搜索、价值评估与回溯，IO/CoT/ToT 对比及 RAP 式 MCTS 推理。"
math = false
+++

# Tree-of-Thought

> **等级**：进阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`tot`

## 技能概述

Tree-of-Thought（ToT）把一次线性 CoT 扩展为可搜索的推理树：在关键步骤生成多个候选思路，用价值函数或投票筛选，保留有希望分支并回溯失败路径。相比 IO（直接输出）和单链 CoT，ToT 更适合规划、谜题、数学探索和需要试错的任务；代价是更多 token、更长延迟和更复杂的不确定性管理。

主线：**问题分解 → 分支生成 → 状态评估 → 搜索/回溯 → 最佳路径输出**。

```mermaid
flowchart TD
    A[问题 x] --> B[根节点: 初始思路]
    B --> C1[分支 1]
    B --> C2[分支 2]
    B --> C3[分支 3]
    C1 --> D1[评估价值 v1]
    C2 --> D2[评估价值 v2]
    C3 --> D3[评估价值 v3]
    D1 --> E[选择/回溯/扩展]
    D2 --> E
    D3 --> E
    E --> F[最佳推理路径]
    F --> G[最终答案]
```

## 核心机制

### 1. 推理结构对比

| 方法 | 结构 | 优势 | 局限 |
|---|---|---|---|
| IO | 直接答案 | 最快 | 无中间推理 |
| CoT | 单条链 | 成本低、通用 | 一条错就错到底 |
| Self-consistency | 多条链投票 | 简单提升稳定性 | 无过程筛选 |
| ToT | 树搜索 | 可回溯、能探索 | 成本较高 |
| RAP/MCTS | 模拟+回传 | 适合长程规划 | 实现复杂 |

### 2. 三个核心组件

- **Thought Generator**：从当前状态生成若干候选下一步，要求多样且粒度一致。
- **State Evaluator**：用模型自评、规则 verifier 或启发式价值判断分支前景。
- **Search Algorithm**：BFS/DFS/beam search/MCTS 决定扩展哪些节点。

### 3. 价值与回溯

每个节点保存 $v(s)\in[0,1]$ 或离散等级。搜索时维护候选集：
$$
\mathcal{C}_{t+1}=\mathrm{TopK}\big(\{s' \mid s'\in\mathrm{Expand}(s), s\in\mathcal{C}_t\}\big)
$$

若所有子树都失败，要回溯到父节点换分支，而不是在死胡同继续生成。

### 4. RAP 式 MCTS

RAP 把 LLM 推理放进 MCTS 循环：选择（UCB）、扩展（生成动作）、模拟（继续推理到终点）、回传（奖励更新访问价值）。适合需要长期收益判断的任务，但必须控制模拟深度和分支数，否则成本爆炸。

## 代码骨架

```python
def tot_search(problem, breadth=3, depth=5, beam=3):
    frontier = [Node(thought="", value=0.0)]
    for _ in range(depth):
        candidates = []
        for node in frontier:
            thoughts = generate_thoughts(problem, node, k=breadth)
            for t in thoughts:
                candidates.append(Node(thought=t, parent=node,
                                       value=evaluate(problem, t)))
        frontier = top_k(candidates, beam)
        if any(is_final(n) and n.value > 0.9 for n in frontier):
            break
    return best_final_answer(frontier)
```

工程要点：
- 分支宽度和深度要有预算上限。
- evaluator 要独立于 generator 或有 rubric，避免自我偏爱。
- 保存完整搜索树便于调试。
- 对可验证任务用 verifier 替代自评。

## 对比表

| 场景 | 推荐方法 | 原因 |
|---|---|---|
| 简单问答 | IO / 短 CoT | 成本优先 |
| 一般推理 | CoT / self-consistency | 性价比高 |
| 规划/谜题 | ToT | 需要探索与回溯 |
| 可验证数学/代码 | ToT + verifier / RLVR | 有客观反馈 |
| 长程决策 | RAP/MCTS | 需要长期价值估计 |

## 面试追问链

- **Q：ToT 和 self-consistency 区别？** → self-consistency 对多条完整答案投票；ToT 在中间步骤就筛选和回溯。
- **Q：价值评估如何避免自评偏差？** → 用独立 evaluator、rubric、规则 verifier 或交叉模型评估。
- **Q：ToT 一定比 CoT 准吗？** → 不一定。简单任务上 ToT 只是增加成本；只有需要探索/回溯的问题才明显受益。
- **Q：beam width 怎么选？** → 按预算和任务难度调，先用小宽度基线，再观察边际收益。
- **Q：什么时候需要 MCTS 而不是 beam search？** → 长程决策、奖励延迟、需要 exploration-exploitation 平衡时。
- **Q：为什么保存搜索树很重要？** → 失败路径和中间评分能暴露 evaluator 偏差与推理断点。

## 推荐学习资源

- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601)
- [Reasoning via Planning (RAP, arXiv:2305.14992)](https://arxiv.org/abs/2305.14992)
- [Self-Consistency Improves Chain of Thought Reasoning (arXiv:2203.11171)](https://arxiv.org/abs/2303.11171)
- [Reflexion (arXiv:2303.11366)](https://arxiv.org/abs/2303.11366)

## 关联技能点

→ `prompt-eng`、`reflexion`、`reasoning-train`、`llm-eval`、`agent-eval`、`think-budget`、`algo-search`、`rl-agent`、`react`、`llm`
