+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "DAgger"
skill_id = "dagger"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "DAgger：数据集聚合、模仿学习的分布偏移修正、专家在线回标，含理论保证、变体与面试追问链。"
math = false
+++

# DAgger

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`dagger`

## 技能概述

DAgger（Dataset Aggregation）解决行为克隆（BC）的**分布偏移**问题：BC 只在专家数据分布上训练，但部署时策略会进入自己造成的、专家数据没覆盖的状态，导致误差累积。**DAgger 的思路**：让当前策略 $\pi_\theta$ 自己 rollout 收集它实际访问到的状态，再请专家为这些状态标注动作，把新数据聚合进数据集重训。如此迭代，使训练分布逐渐覆盖策略会遇到的状态。理论上线性和累计代价从 BC 的 $O(T^2\epsilon)$ 改善到 $O(T\epsilon)$（见 `il`、`act`）。

主线：**BC 的分布偏移 → 策略 rollout → 专家回标 → 数据聚合 → 迭代重训**。

```mermaid
flowchart TD
    A[专家演示数据 D0] --> B[训练策略 πθ]
    B --> C[策略 rollout 收集访问状态]
    C --> D[专家为访问状态回标动作]
    D --> E[聚合 Di = Di-1 ∪ 新数据]
    E --> B
    B --> F{收敛?}
    F -->|否| C
    F -->|是| G[最终策略]
```

## BC 的分布偏移问题

BC 学 $\pi(a|s)$ 从专家状态分布 $p_{exp}$ 采样训练。但策略不完美，会偏离到 $p_{\pi}$ 中的状态——这些状态专家数据里很少，策略没学过该怎么处理，于是错得更多、偏离更远。**复合误差**随 horizon T 累积，代价达 $O(T^2\epsilon)$。DAgger 通过主动收集 $p_\pi$ 上的状态并让专家标注，把训练集扩展到策略真实会遇到的分布。

## DAgger 算法

```
D = 专家演示数据
for i in 1..N:
    π = 在 D 上训练
    用 π rollout，收集状态集合 {s}（不执行专家动作，跟随 π）
    对每个 s 请专家标注 a* = π*(s)
    D = D ∪ {(s, a*)}
return 最后的 π
```

关键点：收集的是**当前策略访问的状态**（而非专家状态），标注的是**专家在这些状态下的动作**（而非策略动作）。2-3 轮通常就显著改善。

## 变体

| 变体 | 做法 | 适用 |
| --- | --- | --- |
| DAgger | 每步都让专家回标 | 理论强，标注成本高 |
| β-DAgger | 以概率 β 混入专家动作，β 递减 | 平滑从专家过渡到策略 |
| HG-DAgger | 人工随时接管并回标 | 真机遥操作（human-gated） |
| SafeDAgger | 只在策略不确定时请求专家标注 | 降低标注成本 |
| Reverse DAgger | 先收集再筛选 | 工程简化 |

**核心瓶颈**：专家需**在线、持续标注**策略访问的状态，成本高。缓解：降低请求频率（置信度触发）、仿真中专家可自动标注（见 `simd`）、半自动/众包标注。

## 与相关方法对比

| 方法 | 解决什么 | 手段 |
| --- | --- | --- |
| BC | 基础模仿 | 专家数据监督（见 `il`） |
| DAgger | BC 分布偏移 | 策略 rollout + 专家回标 |
| ACT | BC 复合误差/因果混淆 | 动作分块 + CVAE（见 `act`） |
| 离线 RL | 从固定数据学更优策略 | 见 `offline-rl` |

DAgger 与 ACT 从不同角度缓解 BC 问题，可结合。

## 工程要点

- **专家回标质量**：标注要与策略实际状态分布一致，延迟/不一致会污染数据；
- **轮数与收益**：通常 2-3 轮收益最大，之后边际递减；
- **安全探索**：策略 rollout 可能在危险状态，需安全约束/人类接管（见 `ad-guardrail`、`agent-safety`）；
- **仿真加速**：仿真里专家可程序化标注，大规模迭代（见 `domain-rand`）。

## 面试追问链

1. **Q**：DAgger 解决 BC 的什么问题？
   **A**：分布偏移。BC 在专家状态分布训练，但部署时策略会进入自己造成的状态（专家数据没覆盖），误差累积。DAgger 让策略 rollout 收集它实际访问的状态，请专家回标并加入训练，使数据覆盖策略真实分布。
2. **Q**：DAgger 收集的是谁的状态、标注的是谁的动作？
   **A**：收集**当前策略**访问的状态（反映策略实际分布），标注**专家**在这些状态下的动作（提供正确监督）。两者结合才能把训练分布拉向策略分布。
3. **Q**：DAgger 的主要瓶颈是什么，怎么缓解？
   **A**：专家需在线持续标注，成本高。缓解：置信度触发的选择性标注（SafeDAgger）、β 递减混合、人机接管（HG-DAgger）、仿真中程序化标注。
4. **Q**：DAgger 和 ACT 缓解 BC 问题的角度有何不同？
   **A**：DAgger 从**数据分布**入手（让训练覆盖策略访问的状态）；ACT 从**策略结构**入手（动作分块减少决策频率与复合误差、CVAE 建模多峰）。二者互补。

## 推荐学习资源

- [DAgger 论文（Ross 等）](https://www.ri.cmu.edu/pub_files/2011/4/Ross-Algorithms-Incurring-Expert-Annotations.pdf)
- [Behavior Cloning 综述 (arXiv:2306.09317)](https://arxiv.org/abs/2306.09317)
- [HG-DAgger (arXiv:1908.06158)](https://arxiv.org/abs/1908.06158)
- [ imitation learning 教程](https://cs224r.stanford.edu/)

## 关联技能点

`il`（模仿学习）、`act`（动作分块）、`offline-rl`（离线 RL）、`simd`（仿真）、`domain-rand`（域随机化）、`agent-safety`（安全探索）、`data-quality`（数据质量）、`lam`（潜在动作模型）。
