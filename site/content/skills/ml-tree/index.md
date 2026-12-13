+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "树模型与集成"
skill_id = "ml-tree"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "树模型与集成学习：决策树（ID3/C4.5/CART、信息增益/基尼）、随机森林 Bagging、AdaBoost、GBDT 梯度提升、XGBoost/LightGBM，含公式、对比表、代码与面试追问链。"
math = true
+++

# 树模型与集成

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`ml-tree`

## 技能概述

树模型是表格数据（结构化数据）上的王者，也是集成学习思想最直观的载体。单棵决策树用一系列 if-else 划分特征空间，可解释但易过拟合；集成方法把多棵树组合起来， Basically 三条路线：**Bagging（并行降方差 → 随机森林）、Boosting（串行降偏差 → AdaBoost/GBDT/XGBoost）**、以及 Stacking。面试高频，也是 Kaggle 结构化数据比赛的主力。

主线：**单棵树怎么长（划分准则）→ Bagging 降方差 → Boosting 降偏差 → 工程实现（XGBoost/LightGBM）**。

```mermaid
flowchart TD
    A[决策树] -->|划分准则| B[ID3 信息增益 / C4.5 增益率 / CART 基尼]
    A -->|剪枝| C[预剪枝 / 后剪枝 防过拟合]
    A -->|Bagging 并行| D[随机森林<br/>降方差]
    A -->|Boosting 串行| E[AdaBoost<br/>重加权错分样本]
    E --> F[GBDT<br/>拟合残差/负梯度]
    F --> G[XGBoost<br/>二阶导+正则+工程优化]
    F --> H[LightGBM<br/>直方图+叶子优先生长]
```

## 决策树：划分准则

一棵树递归地选特征、选切分点，把样本分到子节点，直到纯度足够或停止条件满足。核心是"如何衡量划分好坏"：

**信息增益（ID3）**：划分前后信息熵的下降。熵 $H(D)=-\sum_k p_k\log_2 p_k$，信息增益 $g(D,A)=H(D)-\sum_v\frac{|D_v|}{|D|}H(D_v)$。缺点：偏向取值多的特征（如"编号"）。

**增益率（C4.5）**：$g_{\text{ratio}}=g(D,A)/H_A(D)$，用特征自身固有值做归一化，减少上述偏好。

**基尼指数（CART）**：$\mathrm{Gini}(D)=1-\sum_k p_k^2$，选使划分后基尼最小的切分。CART 既可分类也可回归（回归时用平方误差最小）。

| 算法 | 准则 | 任务 | 特点 |
| --- | --- | --- | --- |
| ID3 | 信息增益 | 分类 | 偏多取值特征，不能处理连续值 |
| C4.5 | 增益率 | 分类 | 修正偏好，可处理连续/缺失 |
| CART | 基尼指数 | 分类+回归 | 二叉树，sklearn 默认 |

**过拟合防治**：预剪枝（限制树深 `max_depth`、叶节点最少样本 `min_samples_leaf`、信息增益阈值）与后剪枝（先长成再自底向上剪）。

## Bagging 与随机森林

**Bagging** 对训练集做有放回自助采样，训练 $B$ 个基学习器再投票/平均。集成的偏差不变、方差约为单模型的 $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$——通过平均降低方差。**随机森林**在 Bagging 基础上再加一层随机：每次分裂只从随机选出的 $m$ 个特征里挑最优（通常 $m=\sqrt d$），降低树之间的相关性 $\rho$，因而方差降得更多。RF 对噪声鲁棒、天然可并行、能给出特征重要性。

## Boosting：从 AdaBoost 到 GBDT

Boosting 串行训练弱学习器，每一个都聚焦前一个的错误——**降偏差**。

**AdaBoost**：提高被错分样本的权重，重新训练下一个弱分类器，最终加权投票：
$$H(x)=\sum_{t=1}^T\alpha_t h_t(x),\qquad \alpha_t=\frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}$$
其中 $\epsilon_t$ 是第 $t$ 个弱学习器的加权错误率。

**GBDT（梯度提升树）**：不再重加权样本，而是**每一棵新树拟合当前模型在损失函数上的负梯度（残差的推广）**：
$$r_{ti}=-\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F=F_{t-1}},\qquad F_t(x)=F_{t-1}(x)+\eta\sum_j c_{tj}\mathbf{1}(x\in R_{tj})$$
$\eta$（学习率/收缩率）控制每棵树的贡献。任意可微损失都能套这套框架（这也是它比 AdaBoost 通用的原因）。

## XGBoost / LightGBM

**XGBoost** 在 GBDT 基础上：① 用一阶+二阶导（牛顿法）精确求叶节点最优值；② 目标函数加正则项（叶数、叶权重 L2）控制复杂度；③ 支持列块存储、稀疏感知、并行预排序，工程效率极高。其分裂增益：
$$\text{Gain}=\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma$$

**LightGBM** 进一步优化：直方图算法（连续特征离散成 bin）、**Leaf-wise 叶子优先生长**（比 level-wise 精度更高、更快，但需限制叶数防过拟合）、特征并行/数据并行。适合大规模数据。

| 方法 | 并行性 | 主要降 | 抗噪 | 关键超参 |
| --- | --- | --- | --- | --- |
| 随机森林 | 高 | 方差 | 强 | `n_estimators`, `max_features` |
| AdaBoost | 低（串行） | 偏差 | 弱（对异常敏感） | `n_estimators`, `learning_rate` |
| GBDT | 低 | 偏差 | 中 | `learning_rate`, `max_depth` |
| XGBoost | 中 | 偏差 | 中+正则 | `max_depth`, `min_child_weight`, `subsample` |
| LightGBM | 高 | 偏差 | 中 | `num_leaves`, `learning_rate` |

## 代码

```python
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)

tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=2).fit(Xtr, ytr)
rf   = RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=0).fit(Xtr, ytr)
gb   = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=2).fit(Xtr, ytr)
print(tree.score(Xte, yte), rf.score(Xte, yte), gb.score(Xte, yte))

# 生产常用 XGBoost / LightGBM
# from xgboost import XGBClassifier
# model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, reg_lambda=1)
```

## 面试追问链

- **Q：信息增益 vs 增益率 vs 基尼？** → 信息增益偏多取值特征；增益率归一化修正但偏少取值；基尼计算快、sklearn 默认。
- **Q：随机森林为什么能降方差？** → Bagging 平均 + 特征随机降低树间相关性 $\rho$，方差公式 $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$。
- **Q：Bagging 和 Boosting 区别？** → Bagging 并行、降方差、基学习器强；Boosting 串行、降偏差、基学习器弱，关注错分样本。
- **Q：GBDT 的"梯度"指什么？** → 拟合当前损失对模型输出的负梯度，是残差在一 general 损失下的推广。
- **Q：XGBoost 比 GBDT 强在哪？** → 二阶导牛顿法、显式正则、稀疏/并行工程优化、缺失值自动处理。
- **Q：LightGBM 的 Leaf-wise 有什么风险？** → 可能长出很深的树过拟合，需设 `max_depth`/`num_leaves` 上限。
- **Q：树模型为什么需要特征缩放吗？** → 不需要（划分只看序关系），这是相对 SVM/神经网络的优势。
- **Q：GBDT 为什么用 CART 回归树？** → 每轮拟合连续梯度值，需要回归树；叶节点输出取梯度均值。

## 推荐学习资源

- [scikit-learn：集成方法](https://scikit-learn.org/stable/modules/ensemble.html)
- [XGBoost 官方文档](https://xgboost.readthedocs.io/)
- [LightGBM 官方文档](https://lightgbm.readthedocs.io/)
- [周志华《机器学习》第 4/8 章](https://book.douban.com/subject/26708119/)

## 关联技能点

→ `ml-linear`（对比线性模型）、`ml-svm`（另一经典分类器）、`metrics`（AUC/准确率评估）、`feat-eng`（特征工程对树模型的影响）、`imbalanced`（不平衡下的集成策略）
