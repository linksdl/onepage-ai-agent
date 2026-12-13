+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "隐马尔可夫模型"
skill_id = "hmm"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "隐马尔可夫模型：马尔可夫链与发射概率、前向-后向算法、维特比解码、Baum-Welch/EM 参数估计与数值稳定实现。"
math = false
+++

# 隐马尔可夫模型

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`hmm`

## 技能概述

隐马尔可夫模型（HMM）描述“隐藏状态按马尔可夫链演化，观测由隐藏状态生成”的序列模型。它有三个基本问题：**评估**（观测序列概率多大）、**解码**（最可能的隐藏状态序列是什么）、**学习**（转移/发射/初始概率如何估计）。对应算法是前向-后向、Viterbi 和 Baum-Welch。

主线是：**状态转移 → 观测发射 → 前向/后向 → 维特比 → EM 学习**。

```mermaid
flowchart LR
    Z1[z1] --> Z2[z2] --> Z3[z3]
    Z1 --> X1[x1]
    Z2 --> X2[x2]
    Z3 --> X3[x3]
    Z1 -.转移 A.-> Z2
    Z2 -.转移 A.-> Z3
```

## 模型定义

HMM 由三组参数决定：

- 初始分布 `π_i = P(z_1 = i)`；
- 转移矩阵 `A_ij = P(z_{t+1}=j | z_t=i)`；
- 发射概率 `B_i(o_t) = P(o_t | z_t=i)`。

两个核心假设：

1. **一阶马尔可夫**：下一状态只依赖当前状态；
2. **条件独立**：给定当前状态，观测只依赖当前状态。

离散观测用 categorical 发射，连续观测可用高斯混合 HMM。

## 三个基本问题

| 问题 | 目标 | 算法 | 典型用途 |
| --- | --- | --- | --- |
| 评估 | 计算 `P(O|λ)` | 前向/后向算法 | 模型比较、异常检测 |
| 解码 | 找 `argmax_Z P(Z|O,λ)` | Viterbi 算法 | 词性标注、状态识别 |
| 学习 | 最大化 `P(O|λ)` | Baum-Welch / EM | 无监督参数估计 |

## 前向-后向算法

前向概率：

`α_t(i) = P(o_1...o_t, z_t=i | λ)`

递推：

`α_{t+1}(j) = [Σ_i α_t(i) A_ij] B_j(o_{t+1})`

后向概率：

`β_t(i) = P(o_{t+1}...o_T | z_t=i, λ)`

递推：

`β_t(i) = Σ_j A_ij B_j(o_{t+1}) β_{t+1}(j)`

序列概率：

`P(O|λ) = Σ_i α_T(i) = Σ_i π_i B_i(o_1) β_1(i)`

状态后验：

`γ_t(i) = α_t(i)β_t(i) / Σ_k α_t(k)β_t(k)`

工程上必须对 α/β 做缩放或在对数域计算，否则长序列会数值下溢。

## Viterbi 解码

Viterbi 是动态规划，不是逐时刻取最大后验的贪心：

`δ_t(j) = max_{z_1...z_{t-1}} P(z_1...z_{t-1}, z_t=j, o_1...o_t | λ)`

递推时保留每个状态的最优前驱 `ψ_t(j)`，最后从最优终态回溯整条路径。它与前向算法结构相似，但把“求和”替换为“取最大并记路径”。

## Baum-Welch 参数估计

Baum-Welch 是 EM 在 HMM 上的特例：

- **E 步**：用当前参数计算 γ_t(i)（状态后验）和 ξ_t(i,j)（相邻两状态后验）；
- **M 步**：用期望计数更新 π、A、B。

直觉上，γ 和 ξ 是“软计数”：

- 某状态在某时刻有多少概率属于 i；
- 从 i 转移到 j 有多少概率；
- 在状态 i 下观测到某符号有多少概率。

EM 保证似然单调不降，但只保证局部最优；初始化、平滑项和多次重启很重要。

## 工程要点

- **数值稳定**：使用 log-space 或 scaling factor，记录 log-likelihood 而非原始概率。
- **平滑**：对 A/B 加 Laplace 平滑，防止零概率让整条路径失效。
- **状态数选择**：太少欠拟合，太多过拟合且 EM 不稳定；可用 BIC/AIC 或验证集似然选择。
- **连续观测**：高斯 HMM 需处理协方差退化，可用 diagonal/tied covariance。
- **与深度模型比较**：HMM 可解释、数据需求低，但特征与状态转移建模能力有限；常与神经网络表示结合。
- **典型应用**：词性标注、语音识别早期系统、行为阶段识别、故障状态识别、轨迹模式分割。

## 常见错误

| 错误 | 后果 | 修正 |
| --- | --- | --- |
| 直接乘概率导致下溢 | 长序列概率变 0 | log-space 或缩放 |
| Viterbi 用逐点最大 | 得到不可行全局路径 | 使用动态规划与回溯 |
| 零转移概率 | 训练后某些路径永久不可达 | 加平滑/先验 |
| EM 单次初始化 | 陷入局部最优 | 多次重启、不同初始化 |
| 马尔可夫假设过强 | 长依赖建模不足 | 高阶 HMM、CRF、RNN/Transformer |

## 面试追问链

1. **Q**：HMM 的三个基本问题分别是什么？
   **A**：评估观测序列概率，用前向/后向；解码最可能隐藏状态序列，用 Viterbi；学习模型参数，用 Baum-Welch/EM。

2. **Q**：Viterbi 和前向算法有什么区别？
   **A**：前向算法对所有隐藏路径求和，得到观测似然；Viterbi 对所有路径取最大并记录前驱，得到一条最优状态序列。一个求和，一个取最大。

3. **Q**：为什么 HMM 训练需要 EM，而不能直接监督学习？
   **A**：很多场景只有观测序列，隐藏状态不可见。EM 用当前模型推断隐藏状态的期望计数，再用这些软计数更新参数，逐步提高似然。

4. **Q**：前向-后向为什么要缩放？
   **A**：多个小于 1 的概率连续相乘会迅速下溢。工程上维护缩放因子或改用对数概率，保证长序列训练稳定。

5. **Q**：HMM 和 CRF/RNN 有什么区别？
   **A**：HMM 是生成式模型，显式建模状态转移和观测生成，假设强但可解释；CRF 是判别式序列模型，可直接建模条件概率；RNN/Transformer 能表达更长依赖但数据需求更高。

## 推荐学习资源

- [Stanford CS229 机器学习](https://cs229.stanford.edu/)
- [Rabiner: A Tutorial on Hidden Markov Models](https://www.cs.cmu.edu/afs/cs.cmu.edu/project/voice/ftp/papers/hmm_tutorial.pdf)
- [scikit-learn 官方文档](https://scikit-learn.org/stable/)
- [HMM 与 EM 讲解 (Stanford)](https://cs229.stanford.edu/notes2022fall/cs229-notes12.pdf)
- [Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)

## 关联技能点

`algo-dp`（动态规划）、`decision`（决策建模）、`eval-ml`（机器学习评测）、`data-quality`（数据质量）、`data-pipeline`（数据管线）、`traj-pred`（轨迹预测）、`anomaly-det`（异常检测）。
