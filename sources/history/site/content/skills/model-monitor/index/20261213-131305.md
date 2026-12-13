+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型监控"
skill_id = "model-monitor"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "模型监控：数据漂移与概念漂移检测、性能衰减追踪、告警设计与根因定位、MLOps 监控体系，含漂移指标、对比表、代码与面试追问链。"
math = true
+++

# 模型监控

> **等级**：高阶 ｜ **子领域**：AI 工程化 ｜ **技能 ID**：`model-monitor`

## 技能概述

模型上线不是终点，性能会随真实数据分布变化而衰减。模型监控的核心是"早发现、早定位、早告警"：检测输入数据是否漂移、模型性能是否下降、并区分是数据问题、模型问题还是系统问题。它和 `distribution-shift`（训练时的分布偏移理论）呼应，但更偏工程落地——线上没有即时标签，需要靠代理指标与延迟反馈。

```mermaid
flowchart TD
    A[线上流量] --> B[数据质量监控<br/>缺失/异常/范围]
    A --> C[数据漂移检测<br/>PSI/KL/KS]
    A --> D[性能监控<br/>延迟反馈的准确率]
    B & C & D --> E{超阈值?}
    E -->|是| F[告警 + 根因定位]
    F --> G[数据问题/模型问题/系统问题]
    G --> H[触发重训/回滚/修复]
```

## 漂移类型与检测

| 类型 | 含义 | 检测方法 |
|---|---|---|
| 协变量漂移 | 输入分布 $p(x)$ 变化 | PSI、KS 检验、KL 散度、Embedding 距离 |
| 先验漂移 | 标签分布 $p(y)$ 变化 | 预测分布统计 |
| 概念漂移 | $p(y\mid x)$ 变化（规律变了） | 需要真实标签，性能监控 |
| 数据质量 | 缺失/异常/范围越界 | 规则校验、统计画像 |

**PSI（Population Stability Index）** 是工业界常用指标：
$$
\mathrm{PSI}=\sum_i (A_i-E_i)\ln\frac{A_i}{E_i}
$$
经验阈值：<0.1 稳定，0.1–0.25 轻度漂移，>0.25 显著漂移。

## 性能衰减与告警

- **延迟标签问题**：分类/推荐任务标签可能几天后才到，需用即时代理指标（预测分布、置信度、业务指标 CTR/GMV）先预警。
- **告警设计**：分级告警（P0/P1/P2）、避免告警疲劳、设置静默期与抑制规则；告警要可执行（附带根因线索而非只有数值）。
- **根因定位**：区分数据漂移（输入变了）、模型退化（性能降了）、系统故障（延迟/超时/特征缺失）。

## 代码：PSI 漂移检测

```python
import numpy as np
def psi(expected, actual, bins=10):
    """expected: 基线分布; actual: 当前分布"""
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    e_perc = np.histogram(expected, breakpoints)[0] / len(expected)
    a_perc = np.histogram(actual, breakpoints)[0] / len(actual)
    e_perc = np.clip(e_perc, 1e-6, None)   # 避免除零
    a_perc = np.clip(a_perc, 1e-6, None)
    return np.sum((a_perc - e_perc) * np.log(a_perc / e_perc))

if psi(baseline, current) > 0.25:
    alert("显著数据漂移，触发复核")
```

## 面试追问链

- **Q：为什么要监控模型？** → 真实数据分布随时间变化，模型性能会衰减；线上监控能及时发现并触发重训/回滚。
- **Q：协变量漂移和概念漂移的区别？** → 协变量漂移是输入分布 $p(x)$ 变了但规律 $p(y|x)$ 不变；概念漂移是规律本身变了，更棘手、需真实标签才能发现。
- **Q：没有实时标签怎么监控性能？** → 用代理指标：预测分布稳定性、置信度、业务指标（CTR/GMV），配合延迟到达的真实标签做回溯验证。
- **Q：PSI 怎么解读？** → 衡量两组分布差异，<0.1 稳定、>0.25 显著漂移；对分箱敏感，需固定基线分箱。
- **Q：如何避免告警疲劳？** → 分级告警、设置合理阈值与静默期、告警附带根因线索、抑制重复/抖动告警。

## 推荐学习资源

- [MLOps Principles 监控章节](https://mlops-guide.ai/)
- [Evidently AI：数据漂移与 PSI](https://docs.evidentlyai.com/)
- [Google ML Test Score 论文](https://research.google/pubs/pub46503/)

## 关联技能点

→ `distribution-shift`（分布偏移理论）、`mlops`（MLOps 体系）、`data-quality`（数据质量）、`observability`（可观测性）、`eval-ml`（模型评测）、`model-routing`（降级链路）
