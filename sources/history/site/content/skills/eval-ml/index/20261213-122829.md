+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型评测与 A/B"
skill_id = "eval-ml"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "模型评测与 A/B：离线指标、在线实验设计、数据划分与防泄漏、基线对照与统计显著性，含对比表与面试追问链。"
math = false
+++

# 模型评测与 A/B

> **等级**：进阶 ｜ **子领域**：AI 工程化 ｜ **技能 ID**：`eval-ml`

## 技能概述

模型评测是判断"模型到底好不好、改动是否有效"的系统方法：**离线评测**（固定数据集上算指标，快速迭代）与**在线 A/B**（真实流量实验，验证业务价值）结合。核心要素：**数据划分**（train/val/test，防泄漏）、**指标选择**（与业务对齐）、**基线对照**（和现有方案比）、**实验设计**（固定变量、统计显著性）。它与 `eval-protocol`（可复现评测协议）、`agent-eval`（Agent 评测）一脉相承，但更侧重通用 ML 工程与人机实验（见 `data-system`、`algo-arch`）。

主线：**数据划分防泄漏 → 离线指标 → 基线对照 → 在线 A/B → 统计显著性**。

```mermaid
flowchart TD
    A[数据] --> B[划分<br/>train/val/test + 防泄漏]
    B --> C[离线评测<br/>指标 + 基线]
    C -->|通过| D[在线 A/B 实验]
    D --> E[实验设计<br/>分流/样本量]
    E --> F[统计检验<br/>显著性/置信区间]
    F --> G[决策: 上线/回滚]
```

## 数据划分与防泄漏

- **三段划分**：train 训练、val 调参/选模型、test 最终一次性评估。反复用 test 调参会过拟合测试集（见 `eval-protocol`）；
- **防泄漏**：
  - 时序数据按时间切分（避免未来信息泄漏）；
  - 同源样本（同一用户/同一图片的增强）放同一划分；
  - 特征工程/归一化只用 train 统计量（避免 val/test 信息渗入）；
  - 去重（train/test 近重复，见 `data-pipeline`）；
- **分层划分**：保持类别/关键分布在各划分一致（见 `ad-proc` 的分层）。

## 离线指标

| 任务 | 指标 | 注意 |
| --- | --- | --- |
| 分类 | Accuracy、Precision/Recall、F1、AUC/PR-AUC | 不平衡看 PR-AUC 而非 Accuracy |
| 回归 | MAE、RMSE、R² | 异常值影响 |
| 排序/检索 | NDCG、MRR、Recall@k | k 的选择 |
| 生成 | BLEU/ROUGE + 人工评测 | 自动指标与人类相关性弱 |

**指标与业务对齐**是关键——优化代理指标未必提升真实业务目标（见 `algo-arch`、`eval-protocol`）。同时做**切片分析**（按子群/场景分层看，见 `data-system`）发现总体指标掩盖的问题。

## 基线与对照

- **基线**：与"现有方案/简单规则/前人结果"对比，才有意义；没有基线的数字无法判断好坏；
- **消融实验（Ablation）**：逐个去掉组件，看各自贡献（见 `algo-arch` 的固定变量对比）；
- **公平比较**：同数据、同环境、同预算，一次只变一个变量（见 `eval-protocol`）。

## 在线 A/B 与实验设计

- **A/B 测试**：把真实流量随机分到对照组/实验组，看核心业务指标（转化率、留存、时延、成本）差异；
- **实验设计**：
  - 确定核心指标与护栏指标（不能牺牲的，如延迟/成本/安全）；
  - 样本量与功效（power）计算——样本不足得不出结论；
  - 随机化与分层（避免组间分布不均）；
  - 实验周期（覆盖周期波动，如周内/周末）；
- **统计显著性**：假设检验（t 检验/卡方）、置信区间、p 值——区分"真实提升"与"随机波动"（见 `eval-protocol`、`ad-proc`）；
- **多重比较**：同时测多个指标/变体要校正（Bonferroni 等），否则假阳性增多。

## 面试追问链

1. **Q**：为什么不能用 test 集反复调参？
   **A**：每次根据 test 结果改模型都把 test 信息泄漏进决策，test 不再是泛化能力的无偏估计，最终上线会掉点。应只用 val 调参，test 最后一次性评估。
2. **Q**：什么是数据泄漏，举一例？
   **A**：训练过程无意中用到 val/test 的信息。如归一化用全量数据统计（含 test）、时序数据随机切分（未来信息进训练）、同一用户的样本分散在各划分。导致线下虚高、线上掉点。
3. **Q**：A/B 实验为什么要算样本量和显著性？
   **A**：样本不足时观察到的差异可能只是随机波动。样本量/功效计算保证有足够能力检测到真实效应；显著性检验（p 值/置信区间）判断差异是否可信，避免"上了一个其实没用的改动"。
4. **Q**：离线指标好，线上 A/B 一定好吗？
   **A**：不一定。离线代理指标可能与业务目标不完全一致、离线数据分布与线上不同、或有反馈效应（模型影响环境）。所以离线快速筛选后必须在线验证（见 `distribution-shift`、`closed-loop-eval`）。

## 推荐学习资源

- [scikit-learn 模型评估指南](https://scikit-learn.org/stable/model_selection.html)
- [Google SRE / A/B 测试实践](https://sre.google/sre-book/table-of-contents/)
- [Trustworthy Online Controlled Experiments (Kohavi)](https://www.amazon.com/Trustworthy-Online-Controlled-Experiments-Practical/dp/1108724264)
- [Stanford CS229 课程资料](https://cs229.stanford.edu/)

## 关联技能点

`eval-protocol`（评测协议）、`agent-eval`（Agent 评测）、`data-system`（数据方法论）、`data-pipeline`（数据工程）、`algo-arch`（算法选型）、`ad-proc`（概率与统计）、`distribution-shift`（分布偏移）、`mlops`（MLOps）。
