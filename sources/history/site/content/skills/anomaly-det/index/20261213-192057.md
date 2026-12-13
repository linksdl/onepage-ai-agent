+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "异常行为检测"
skill_id = "anomaly-det"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 3
description = "异常行为检测与分布外识别：统计/距离/密度方法、Isolation Forest、One-Class SVM、自编码器重构、OOD 检测与置信度校准，含公式、对比表、代码与面试追问链。"
math = true
+++

# 异常行为检测

> **等级**：进阶 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`anomaly-det`

## 技能概述

异常检测（Anomaly / Outlier Detection）识别与大多数样本显著不同的稀有样本，用于欺诈检测、设备故障预警、网络入侵、数据清洗，以及大模型/Agent 系统的**执行异常与分布外（OOD）行为识别**。核心难点：**异常样本极少且没有统一模式**，往往只能用无监督或半监督方法建模"正常"，再把偏离正常的判为异常。

主线：**传统统计/距离/密度方法 → 经典算法（IForest/OCSVM）→ 深度方法（自编码器/GMM）→ 深度学习 OOD（置信度/特征空间）**。

```mermaid
flowchart TD
    A[异常检测] --> B[统计法<br/>3σ / 箱线图 / 卡方]
    A --> C[距离/密度<br/>kNN距离 / LOF / DBSCAN]
    A --> D[经典算法]
    D --> D1[Isolation Forest<br/>随机切分 异常更易隔离]
    D --> D2[One-Class SVM<br/>单类支持域]
    A --> E[重构法<br/>Autoencoder 重构误差大=异常]
    A --> F[深度OOD<br/>最大softmax概率 / 温度 / Mahalanobis]
    F --> G[Agent执行异常<br/>轨迹偏离 / 工具调用失败 / 置信度]
```

## 统计与距离方法

**统计法**：假设正常数据服从某分布，落在尾部概率极低的即为异常。一维用 $3\sigma$ 原则（超出 $\mu\pm3\sigma$）或箱线图（超出 $Q1-1.5\,\mathrm{IQR}$ 或 $Q3+1.5\,\mathrm{IQR}$）；多维可用马氏距离 $d_M(\mathbf{x})=(\mathbf{x}-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)$，它考虑特征相关性。

**距离/密度法**：kNN 异常分数 = 到第 $k$ 近邻的距离，异常点周围稀疏、距离大；**LOF（局部离群因子）**比较样本局部密度与邻居密度，能识别相对局部的异常（对密度不均数据比全局距离更稳）。

## 经典算法

**Isolation Forest（孤立森林）**：用随机超平面递归切分数据，异常点因为"孤立"往往只需很少几次切分就能被单独分到叶子。异常分数
$$s(\mathbf{x},n)=2^{-\mathbb{E}[h(\mathbf{x})]/c(n)}$$
其中 $h(\mathbf{x})$ 是样本被隔离的路径长度，$c(n)$ 是平衡树的平均路径长度归一化项。分数越接近 1 越异常。优点是线性时间、无需距离计算、适合高维大数据。

**One-Class SVM**：不在两类间找超平面，而是学习一个包含所有正常样本的**最小超球/支持域**（核映射空间中），域外的判为异常。适合小样本、高维，但需调 $\nu$（异常比例上界）和核参数。

| 方法 | 假设 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 3σ/箱线图 | 分布已知 | 极简可解释 | 只适合一维/单峰 |
| 马氏距离 | 多元高斯 | 考虑相关性 | 需估计协方差，高维不稳 |
| LOF | 局部密度 | 局部异常、密度不均也行 | 高维失效、参数敏感 |
| Isolation Forest | 异常易隔离 | 快、适合大数据 | 高维稀疏数据效果下降 |
| One-Class SVM | 单类支持域 | 高维有效 | 慢、参数敏感 |
| Autoencoder | 正常数据可低维重构 | 非线性、端到端 | 需调阈值、可能重构异常 |

## 重构与深度方法

**自编码器（AutoEncoder）**只在正常数据上训练，学到低维表示后重构；异常样本因为不符合学到的流形，重构误差 $\|\mathbf{x}-\hat{\mathbf{x}}\|^2$ 大，据此判异常（见技能 `gan-vae`）。

**深度 OOD 检测**：分类模型对分布外样本仍是 softmax 强制归一，容易"莫名自信"。常用信号：
- 最大 softmax 概率 $\max_k p_k$：OOD 样本置信度通常更低；
- **温度缩放**与能量分数 $\mathrm{Energy}(\mathbf{x})=-T\log\sum_k e^{f_k/T}$；
- 特征空间 **Mahalanobis 距离**：类条件高斯建模，OOD 离类中心远。

**Agent / 系统执行异常**：在大模型 Agent 场景，异常体现为工具调用连续失败、执行轨迹显著偏离正常路径、输出置信度异常低、循环/空转等，通常结合规则监控 + 轨迹嵌入的距离检测 + LLM 自我校验。

## 代码

```python
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs
import numpy as np

X, _ = make_blobs(n_samples=500, centers=1, random_state=0)   # 正常数据
X_out = np.random.uniform(-10, 10, (20, 2))                   # 注入异常
X = StandardScaler().fit_transform(np.vstack([X, X_out]))

iso = IsolationForest(contamination=0.04, random_state=0).fit(X)
pred = iso.predict(X)          # 正常=1, 异常=-1
score = iso.score_samples(X)   # 越小越异常
print("检出异常数:", (pred == -1).sum())

ocs = OneClassSVM(nu=0.05, gamma="scale").fit(X)
print("OCSVM 异常数:", (ocs.predict(X) == -1).sum())
```

## 面试追问链

- **Q：异常检测和二分类区别？** → 异常样本极少、无统一模式、往往无标签，只能建模"正常"；普通分类两类都有充足标注。
- **Q：Isolation Forest 为什么快？** → 随机切分不需计算距离，复杂度近似 $O(n\log n)$，天然可并行。
- **Q：`contamination` 参数怎么定？** → 大致的异常比例先验；不定可用 `score_samples` 自助选阈值。
- **Q：为什么深度分类模型对 OOD 会过度自信？** → softmax 强制归一 + 训练分布外无约束，需温度缩放/能量分数/OOD 训练缓解。
- **Q：AutoEncoder 做异常检测的假设？** → 正常数据能被低维重构、异常不能；但若异常与正常相似会漏检。
- **Q：高维数据哪种方法更合适？** → Isolation Forest 或基于特征空间的方法；kNN/LOF 在高维会距离集中失效。
- **Q：怎么评估异常检测？** → 若有标签用 PR-AUC（关注少数类）、Recall@K；无标签靠业务反馈/人工抽检。
- **Q：分布偏移和异常的关系？** → 分布偏移（`distribution-shift`）是整体分布变化，异常是个体偏离；OOD 检测是二者的交汇点。

<!-- course-full-migration:ml-books:start -->

## 推荐学习资源

- [scikit-learn：异常检测](https://scikit-learn.org/stable/modules/outlier_detection.html)
- [Isolation Forest 原论文](https://ieeexplore.ieee.org/document/4781136)
- [A Survey on Out-of-Distribution Detection](https://arxiv.org/abs/2110.11334)

## 关联技能点

→ `ml-cluster`、`distribution-shift`、`metrics`、`gan-vae`、`dl-train`

