+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "特征存储与数据版本"
skill_id = "feature-store"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 1
description = "特征存储与数据版本基建：Feast 在线/离线特征一致性、DVC/Delta 数据版本、MLflow/W&B 实验追踪。"
math = false
+++

# 特征存储与数据版本

> **等级**：进阶 ｜ **子领域**：AI 工程化 ｜ **技能 ID**：`feature-store`

## 技能概述

ML Engineer JD 常要求 feature stores、data versioning、experiment tracking（MLflow/W&B/Feast）。这套基建解决两个核心问题：**训练-服务特征一致性**与**实验可复现**。

## 训练-服务一致性架构

```mermaid
flowchart TD
  subgraph 离线
    A[批处理计算] --> B[(离线 Feature Store)]
    B --> C[训练数据集<br/>point-in-time join]
  end
  subgraph 在线
    D[实时事件] --> E[(在线 Feature Store)]
    E --> F[在线推理取特征]
  end
  B -.同一特征定义同步.-> E
  C --> G[模型训练]
  G --> F
```

同一个特征在训练和推理时必须用**同一份定义**，否则出现 training-serving skew（训练 Serving 偏差），线上效果远不如离线。

## 三大组件

| 组件 | 代表工具 | 解决什么 |
| --- | --- | --- |
| Feature Store | Feast、Tecton | 在线/离线特征统一供给、point-in-time 正确性 |
| 数据版本 | DVC、Delta Lake | 数据集快照与回滚，训练可追溯到确切数据 |
| 实验追踪 | MLflow、W&B | 记录参数/指标/产物，实验可对比复现 |

## Point-in-Time 正确性

训练样本要用"**当时可见**"的特征值，不能用未来信息。Feast 通过 entity + timestamp 做 point-in-time join：

```python
from feast import FeatureStore
store = FeatureStore(repo_path=".")

# 按 (用户, 时间点) 取当时的特征，杜绝时间泄漏
features = store.get_historical_features(
    entity_df=entity_df,  # 含 user_id 与 event_timestamp
    features=["user_stats:click_count_7d"],
).to_df()
```

## 面试追问链

什么是 training-serving skew → point-in-time join 为何必要（时间泄漏）→ 在线/离线存储为何分离（延迟 vs 吞吐）→ 数据版本与代码版本如何对齐 → 实验追踪记录哪些字段。

## 推荐学习资源

- [Feast 官方文档](https://docs.feast.dev/)

## 关联技能点

→ `mlops`、`data-loop`、`embodied-data`、`eval-ml`
