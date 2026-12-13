+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "信息论"
skill_id = "math-info"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "信息论：熵、条件熵与互信息、交叉熵、KL 散度、Jensen 不等式、最大熵及其在机器学习中的应用。"
math = false
+++

# 信息论

> **等级**：基础 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-info`

## 技能概述

信息论用“不确定性”和“信息量”描述数据与分布。机器学习里的交叉熵损失、KL 正则、互信息特征选择、最大熵模型、变分推断和模型蒸馏，本质上都来自这套语言。掌握信息论能解释为什么某些目标函数有效，以及不确定性该如何度量。

主线是：**自信息 → 熵 → 条件熵/互信息 → 交叉熵/KL → Jensen 与最大熵**。

```mermaid
flowchart TD
    I[自信息 -log p] --> H[熵 H]
    H --> HC[条件熵 H(Y|X)]
    HC --> MI[互信息 I(X;Y)]
    H --> CE[交叉熵 H(p,q)]
    CE --> KL[KL(p||q)]
    KL --> J[Jensen 不等式]
    J --> ME[最大熵原则]
```

## 核心定义

| 概念 | 公式 | 直觉 |
| --- | --- | --- |
| 自信息 | `I(x) = -log p(x)` | 越罕见的信息量越大 |
| 熵 | `H(X) = -Σ p(x)log p(x)` | 分布平均不确定性 |
| 条件熵 | `H(Y|X)` | 知道 X 后 Y 还剩多少不确定性 |
| 互信息 | `I(X;Y)=H(Y)-H(Y|X)` | X 告诉了 Y 多少信息 |
| 交叉熵 | `H(p,q)=-Σ p log q` | 用 q 编码 p 的平均码长 |
| KL 散度 | `KL(p||q)=Σ p log(p/q)` | q 近似 p 的信息损失 |

熵的单位取决于 log 底：log2 是 bit，ln 是 nat。

## 机器学习中的解释

- **分类交叉熵**：真实标签分布 p 通常是 one-hot，最小化 `H(p,q)` 等价于最大化正确类别 log 概率；
- **KL 正则**：让策略/后验不要偏离参考分布太远（见 `rl-agent`、`grpo`）；
- **互信息**：衡量特征与标签的相关性，也用于对比学习和信息瓶颈；
- **最大熵**：在没有额外偏好时选择最不确定的分布，避免无根据假设；
- **变分推断**：用 KL 最小化让简单分布逼近复杂后验（见 `gan-vae`）；
- **蒸馏**：KL 让小模型匹配教师分布（见 `distill`）。

## Jensen 不等式

对凸函数 `φ`：

`φ(E[X]) ≤ E[φ(X)]`

对凹函数（如 log）方向相反。Jensen 是很多下界推导的基础：

- EM 的下界构造；
- VAE 的 ELBO；
- 变分推断；
- 证明 KL 非负。

直觉：凸函数的“先平均再作用”不大于“先作用再平均”。

## 最大熵原则

最大熵分布是在已知约束下最“不额外假设”的分布：

- 只知道有限均值/方差 → 高斯分布常是最大熵解；
- 离散有限集合无约束 → 均匀分布；
- 指数族模型可从最大熵推导出形式；
- 强化学习中的最大熵 RL 鼓励探索和多样性。

最大熵不是“随便”，而是在约束下保留最多可能性。

## 常见误区

| 误区 | 澄清 |
| --- | --- |
| KL 是距离 | KL 不对称，不满足三角不等式，是散度 |
| 熵高等于模型差 | 熵高表示分布不确定，可能是刻意保留多样性 |
| 互信息等于因果 | 互信息只表示统计依赖，不代表因果 |
| 交叉熵越小一定泛化越好 | 训练集交叉熵可能过拟合，需验证集 |
| log base 不重要 | 数值差常数因子，但单位和优化尺度会变 |

## 面试追问链

1. **Q**：交叉熵为什么适合分类？
   **A**：它对正确类别概率取负对数，预测越错损失越大且梯度形式简洁；与最大似然估计等价。

2. **Q**：KL 散度为什么不对称？
   **A**：`KL(p||q)` 用 p 加权，强调 p 中高概率区域 q 是否覆盖；`KL(q||p)` 关注 q 的支撑落在哪里。二者优化的侧重不同。

3. **Q**：互信息和相关系数有什么不同？
   **A**：相关系数主要测线性关系；互信息能测任意统计依赖，但估计更高维、更需要足够样本。

4. **Q**：Jensen 不等式在 VAE 中起什么作用？
   **A**：它给出 log 似然的下界 ELBO，把难以优化的边际似然转化为可优化的重构项与 KL 项。

5. **Q**：最大熵为什么常用于策略学习？
   **A**：最大熵目标鼓励策略在获得奖励的同时保持动作分布多样性，避免过度早停到局部确定策略，提高探索与鲁棒性。

## 推荐学习资源

- [Cover & Thomas《Elements of Information Theory》](https://www.wiley.com/en-us/Elements+of+Information+Theory-p-9780471241959)
- [MIT OCW 概率系统分析](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/)
- [Stanford CS229 机器学习](https://cs229.stanford.edu/)
- [Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)
- [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/mackay/itila/book.html)

## 关联技能点

`math-opt`（优化理论）、`gan-vae`（变分自编码）、`rl-agent`（强化学习对齐）、`grpo`（策略优化）、`distill`（知识蒸馏）、`contrastive`（对比学习）、`eval-ml`（机器学习评测）。
