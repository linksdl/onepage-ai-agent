+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "因果推断"
skill_id = "causal-infer"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 1
description = "因果推断：潜在结果框架与识别假设，DID/合成控制/PSM/IV/uplift modeling，回答「干预带来什么变化」而非相关。"
math = true
+++

# 因果推断

> **等级**：进阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`causal-infer`

## 技能概述

因果推断回答"**干预会带来什么变化**"，而不只是预测相关。数据科学岗 JD 明确要求 causal inference（DiD、synthetic control、PSM、IV、uplift modeling），用于无法做 A/B 实验时的效果评估。

## 潜在结果框架

对个体 $i$，定义接受干预与不接受干预的潜在结果 $Y_i(1)$、$Y_i(0)$，个体因果效应为：

$$\tau_i = Y_i(1) - Y_i(0)$$

根本难题是**反事实不可观测**：同一个体不能既接受又不接受干预。平均因果效应（ATE）需用可观测数据识别：

$$\mathrm{ATE} = \mathbb{E}[Y(1) - Y(0)]$$

## 混淆与因果图

```mermaid
flowchart LR
  C[混淆变量<br/>如 城市] --> T[干预 T<br/>如 投放广告]
  C --> Y[结果 Y<br/>如 销量]
  T --> Y
  T -.待估计.-> Y
```

若混淆变量同时影响干预和结果，直接比较 $T=1$ 与 $T=0$ 的均值会得到**有偏估计**，必须控制或设计识别策略。

## 常用识别方法

| 方法 | 核心思想 | 关键假设 |
| --- | --- | --- |
| DID 双重差分 | 比较处理组/对照组前后变化的差 | 平行趋势 |
| 合成控制 | 用多个对照加权"合成"一个反事实 | 预处理期拟合好 |
| PSM 倾向得分匹配 | 按接受干预的概率配对 | 可忽略性、重叠性 |
| IV 工具变量 | 借只通过 T 影响 Y 的变量 | 相关性 + 外生性 |
| 断点回归 | 阈值附近个体近似随机 | 阈值处连续 |

DID 的估计量可写为：

$$\hat{\tau}_{DID} = (\bar Y_{T,post} - \bar Y_{T,pre}) - (\bar Y_{C,post} - \bar Y_{C,pre})$$

其中 $T$ 为处理组、$C$ 为对照组，$pre/post$ 为干预前/后；先分别取两组的前后变化，再求两次变化之差。

## 增益建模（uplift modeling）

不估计平均效应，而估计**每个个体的处理增益**，用于精准营销——只对"投放才会买"的人投放，避免打扰"本来就会买"和"投了也不买"的人。

## 面试追问链

相关不等于因果（混淆/对撞）→ DID 的平行趋势怎么验证（事件研究图）→ PSM 匹配后还要做平衡性检验 → IV 的排除限制为何难满足 → uplift 与响应模型的区别。

## 推荐学习资源

- [Causal Inference for The Brave and True](https://matheusfacure.github.io/python-causality-handbook/)

## 关联技能点

→ `eval-ml`、`ab-test`、`stats-infer`、`time-series`
