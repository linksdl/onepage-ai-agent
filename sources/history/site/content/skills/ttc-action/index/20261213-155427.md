+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "动作推理时扩展"
skill_id = "ttc-action"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "动作测试时扩展：best-of-n 采样、候选评分与安全约束下的动作选择。"
math = true
+++

# 动作推理时扩展

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`ttc-action`

## 技能概述

Test-Time Compute 用于机器人动作时，不再只采样一个 action chunk，而是生成多个候选动作方案，通过价值模型、Q 函数、规则检查或短程仿真筛选后执行。它把"模型一次性输出"变成"生成—评估—选择"，能显著改善多模态动作分布下的决策质量，但必须在实时预算和安全约束内完成。

主线：**策略采样 → 候选轨迹 → 快速评分 → 安全过滤 → 执行最优动作**。

```mermaid
flowchart TD
    A[当前观测/语言指令] --> B[策略采样 n 个动作 chunk]
    B --> C1[候选 1]
    B --> C2[候选 2]
    B --> Cn[候选 n]
    C1 --> D[价值/Q 模型评分]
    C2 --> D
    Cn --> D
    D --> E[规则/安全过滤]
    E --> F[选择最优动作]
    F --> G[执行并观察反馈]
    G --> A
```

## 核心机制

### 1. 候选生成

候选可以来自：
- 同一随机策略多次采样。
- 不同温度或噪声尺度。
- 多模型集成。
- 动作扩散模型不同去噪路径。
- 不同语言/子目标条件。

候选必须有足够多样性，否则 best-of-n 只会放大同一错误。

### 2. 评分函数

- Q 函数：估计动作长期价值。
- 成功分类器：判断轨迹会不会完成任务。
- Verifier：规则、距离、接触状态、物理约束。
- 短程 rollout：在仿真/世界模型中前向模拟若干步。
- 不确定性：选择高价值且低风险的候选。

总评分可写为：
$$
s_i=\alpha Q(s,a_i)+\beta V_{\mathrm{safe}}(s,a_i)-\gamma C(a_i)
$$

其中 $C$ 表示能量、 jerk、违反约束等代价。

### 3. 实时约束

机器人不能无限思考。必须设定：
- 最大候选数 $n$。
- 每次评分延迟上限。
- 控制周期截止时间内必须输出动作。
- fallback：超时则用默认策略或安全保持。

### 4. 与 RLVR 的关系

动作 test-time scaling 与 RLVR 类似，都是用验证器筛选候选；区别是动作验证必须在线、低延迟，并且执行错误可能造成物理后果，因此安全过滤不可省略。

## 代码骨架

```python
def best_of_n_actions(policy, value_fn, verifier, obs, n=8):
    candidates = [policy.sample_action_chunk(obs) for _ in range(n)]
    scored = []
    for a in candidates:
        if not verifier.is_safe(obs, a):
            continue
        score = value_fn.score(obs, a) - verifier.cost(a)
        scored.append((score, a))
    if not scored:
        return policy.default_safe_action(obs)
    return max(scored, key=lambda x: x[0])[1]
```

工程要点：
- 评分模型延迟比候选数更关键。
- 安全过滤先于价值排序，不能让高分危险动作通过。
- 记录被拒绝候选，用于离线分析 verifier 是否过严。
- 高频控制层仍需独立安全层，不能依赖动作选择阶段。

## 对比表

| 策略 | 延迟 | 质量 | 适用 |
|---|---:|---:|---|
| 单次采样 | 低 | 波动 | 简单高频控制 |
| best-of-n | 中 | 高 | 操作决策 |
| MCTS/搜索 | 高 | 很高 | 规划与长程任务 |
| 多模型集成 | 高 | 高 | 离线评测 |
| 世界模型 rollout | 中高 | 高 | 接触丰富任务 |

## 面试追问链

- **Q：best-of-n 为什么能提升动作质量？** → 多模态分布中单次采样可能落在差模式，筛选能选出更优候选。
- **Q：候选数越多越好吗？** → 不是，延迟成本线性增长，必须用评分质量和预算决定 n。
- **Q：价值模型和 verifier 如何配合？** → verifier 做硬安全约束，价值模型做软质量排序。
- **Q：如何处理所有候选都不安全？** → 回退到安全动作或保持，并触发重规划。
- **Q：这与 test-time scaling 在 LLM 上有什么不同？** → 机器人动作有物理后果和硬实时约束，安全与延迟优先。
- **Q：如何评估动作 TTC 是否有效？** → 看成功率提升、延迟增加、危险动作拦截率和超时回退率。

## 推荐学习资源

- [Chain-of-Thought Prompting (arXiv:2201.11903)](https://arxiv.org/abs/2201.11903)
- [Tree of Thoughts (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601)
- [VLA 相关综述与 OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `think-budget`、`reasoning-train`、`vla`、`policy-iface`、`safety-layer`、`rl-robot`

