+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "负责任 AI 与治理"
skill_id = "responsible-ai"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 1
description = "负责任 AI：公平性指标与偏见缓解、可解释性（SHAP/LIME）、隐私保护、治理框架与模型卡审计。"
math = true
+++

# 负责任 AI 与治理

> **等级**：高阶 ｜ **子领域**：质量与安全 ｜ **技能 ID**：`responsible-ai`

## 技能概述

负责任 AI（Responsible AI）是 LinkedIn 增速第一的技能（+517%），Lightcast 把 "AI Strategy, Governance and Ethics" 列为独立子类。它关注模型**公平、可解释、隐私与合规**，是模型从 demo 走向生产不可缺的一环。

## 治理框架

```mermaid
flowchart TD
  A[数据层<br/>偏见审查/脱敏] --> B[模型层<br/>公平约束/可解释]
  B --> C[评估层<br/>分组指标/红队测试]
  C --> D[部署层<br/>护栏/监控/人工兜底]
  D --> E[治理层<br/>模型卡/审计/合规]
  E -.反馈.-> A
```

## 公平性指标

设 $\hat{Y}$ 为模型预测，$S$ 为受保护属性（如性别）。**统计均等**（demographic parity）要求预测与属性独立：

$$P(\hat{Y}=1 \mid S=a) = P(\hat{Y}=1 \mid S=b)$$

**机会均等**（equalized odds）进一步要求在真实正例 $Y=1$ 中各组的真正例率相等：

$$P(\hat{Y}=1 \mid Y=1, S=a) = P(\hat{Y}=1 \mid Y=1, S=b)$$

| 指标 | 定义 | 取舍 |
| --- | --- | --- |
| 统计均等 | 各组正例率相同 | 可能牺牲准确率 |
| 机会均等 | 各组 TPR/FPR 相同 | 允许基线率不同 |
| 预测均等 | 各组精确率相同 | 校准场景常用 |

这些指标常互相冲突（Chouldechova / Kleinberg 不可能三角），需按业务选主指标。

## 可解释性与隐私

- **事后解释**：SHAP（基于 Shapley 值，有一致性保证）、LIME（局部线性近似）。
- **隐私**：差分隐私（加噪，$(\varepsilon,\delta)$-DP）、联邦学习、数据脱敏；防成员推断攻击。
- **治理产物**：模型卡（Model Card）、数据表（Datasheet）、审计日志、风险分级与人工兜底。

## 面试追问链

统计均等与机会均等的区别与冲突 → SHAP 相比 LIME 的优势 → 差分隐私的隐私预算 ε 怎么理解 → 公平约束如何落地到训练（重加权/正则/后处理）→ 模型卡记录什么。

## 推荐学习资源

- [Google PAIR — Responsible AI](https://pair.withgoogle.com/)

## 关联技能点

→ `safety-align`、`eval-ml`、`ai-eval`、`model-fairness`
