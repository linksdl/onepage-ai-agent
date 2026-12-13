+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "scikit-learn"
skill_id = "sklearn"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 1
description = "传统机器学习默认工具库：统一的 fit/transform/predict 接口、Pipeline 避免数据泄漏、交叉验证与网格搜索调参。"
math = false
+++

# scikit-learn

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`sklearn`

## 技能概述

scikit-learn 是传统机器学习的默认工具库，JD 常与 NumPy/Pandas 一起点名（"熟悉 NumPy、Pandas、Scikit-learn"）。它的价值在于**统一接口**与**把预处理和模型串成 Pipeline**，从而避免数据泄漏。

## Pipeline 与数据泄漏

```mermaid
flowchart LR
  A[原始数据] --> B[缺失值填充<br/>SimpleImputer]
  B --> C[类别编码 / 标准化<br/>ColumnTransformer]
  C --> D[estimator<br/>模型拟合]
  D --> E[预测]
  CV[交叉验证划分] -.按折拟合变换.-> B
```

关键：变换器必须**只在训练折上 fit**。若先对全量数据标准化再划分，测试折的信息会泄漏进训练，指标虚高。Pipeline 自动保证这一点。

## 标准用法

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), ["age", "income"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"]),
    ])),
    ("clf", LogisticRegression(max_iter=1000)),
])

grid = GridSearchCV(pipe, {"clf__C": [0.1, 1, 10]},
                    cv=StratifiedKFold(5), scoring="roc_auc")
grid.fit(X_train, y_train)
```

## 常用 estimator 选型

| 任务 | 首选 | 备注 |
| --- | --- | --- |
| 线性分类/回归 | LogisticRegression / Ridge | 可解释、快、做 baseline |
| 非线性树模型 | RandomForest / GradientBoosting | 不需缩放，特征重要性直观 |
|  clustering | KMeans / DBSCAN | 前者球形簇，后者任意形状 |
| 降维 | PCA / TruncatedSVD | 稀疏数据用后者 |

## 面试追问链

为什么用 Pipeline（防泄漏）→ `fit` 与 `transform` 区别 → 交叉验证为何用 StratifiedKFold（类别不平衡）→ 网格搜索与随机搜索取舍。

## 推荐学习资源

- [scikit-learn 官方文档](https://scikit-learn.org/stable/)

## 关联技能点

→ `numpy`、`pandas`、`ml-linear`、`feat-eng`、`metrics`
