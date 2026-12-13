+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "时间序列分析"
skill_id = "time-series"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 1
description = "时间序列分析：趋势季节分解、平稳性与 ARIMA/Prophet、按时间交叉验证、营销组合建模 MMM。"
math = true
+++

# 时间序列分析

> **等级**：进阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`time-series`

## 技能概述

时间序列是数据科学岗的高频题型，JD 常写 time-series models 与 Marketing Mix Modeling（MMM）。它与普通回归的关键差别是**数据按时间依赖、不能随机打乱**。

## 时序分解

```mermaid
flowchart LR
  A[原始序列 Y_t] --> B[趋势 Trend]
  A --> C[季节 Seasonality]
  A --> D[周期 Cycle]
  A --> E[残差 Noise]
  B --> F[建模与预测]
  C --> F
  D --> F
```

## 平稳性与 ARIMA

ARIMA(p, d, q) 把序列建模为自身过去值（AR）、差分阶数（I）、过去误差（MA）的组合：

$$(1 - \sum_{i=1}^{p}\phi_i L^i)(1-L)^d Y_t = (1 + \sum_{j=1}^{q}\theta_j L^j)\,\varepsilon_t$$

其中 $L$ 是滞后算子，$d$ 是差分阶数。建模前用 ADF 检验判断是否平稳，不平稳就差分到平稳。

## 方法对照

| 方法 | 适用 | 要点 |
| --- | --- | --- |
| 移动平均 / 指数平滑 | 无明显季节 | 简单基线 |
| Holt-Winters | 有趋势+季节 | 三参数平滑 |
| ARIMA / SARIMA | 平稳 / 含季节 | 需定阶、看 ACF/PACF |
| Prophet | 业务时序、节假日 | 自动分解、鲁棒缺失值 |

## 时序交叉验证（关键陷阱）

**禁止随机打乱**——那会让模型"看到未来"。必须按时间做滚动或扩展窗口：

```python
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    model.fit(X[train_idx], y[train_idx])
    score = model.score(X[test_idx], y[test_idx])
```

## Marketing Mix Modeling

用回归把销量分解为各渠道贡献，处理广告的**滞后效应**（adstock）与**饱和效应**（递减回报），用于预算分配——这是无法做渠道级 A/B 时的主流方案。

## 面试追问链

时间序列为何不能随机划分 → 如何检验平稳性 → ARIMA 定阶看什么 → 季节性与周期的区别 → MMM 如何处理广告滞后与饱和。

## 推荐学习资源

- [Forecasting: Principles and Practice](https://otexts.com/fpp3/)

## 关联技能点

→ `stats-infer`、`pandas`、`eval-ml`、`causal-infer`
