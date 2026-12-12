+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "元学习"
skill_id = "meta-learn"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "MAML、少样本学习与学习如何学习"
math = false
source = "sources/content/skills/meta-learn.md"
+++

# 元学习

> **等级**：高阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`meta-learn`

## 技能概述

MAML、少样本学习与学习如何学习

## 知识点拆解

- **MAML**
- **少样本学习与学习如何学习**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「MAML」的原理与适用场景？
- 能否说清「少样本学习与学习如何学习」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学机器学习/Hands-on-ML/第13章 集成学习与梯度提升决策树/.ipynb_checkpoints/13 集成学习与梯度提升决策树-checkpoint.ipynb`（sha `d364b76e74be`）· 13 集成学习与梯度提升决策树-checkpoint

```python
def rmse(regressor):
    # 计算regressor在测试集上的RMSE
    y_pred = regressor.predict(reg_X_test)
    return np.sqrt(np.mean((y_pred - reg_y_test) ** 2))

# XGBoost回归树
xgbr = xgb.XGBRegressor(
    n_estimators=100, # 弱分类器数目
    max_depth=1, # 决策树最大深度
    learning_rate=0.5, # 学习率
    gamma=0.0, # 对决策树叶结点数目的惩罚系数，当弱分类器为stump时不起作用
    reg_lambda=0.1, # L2正则化系数
    subsample=0.5, # 与随机森林类似，表示采样特征的比例
    objective='reg:squarederror', # MSE损失函数
    eval_metric='rmse', # 用RMSE作为评价指标
    random_state=0 # 随机种子
)

xgbr.fit(reg_X_train, reg_y_train)
print(f'XGBoost：{rmse(xgbr):.3f}')

# KNN回归
knnr = KNeighborsRegressor(n_neighbors=5).fit(reg_X_train, reg_y_train)
print(f'KNN：{rmse(knnr):.3f}')

# 线性回归
lnr = LinearRegression().fit(reg_X_train, reg_y_train)
print(f'线性回归：{rmse(lnr):.3f}')

# bagging
stump_reg = DecisionTreeRegressor(max_depth=1,
    min_samples_leaf=1, random_state=0)
bcr = BaggingRegressor(estimator=stump_reg,
    n_estimators=100, random_state=0)
bcr.fit(reg_X_train, reg_y_train)
print(f'Bagging：{rmse(bcr):.3f}')

# 随机森林
rfr = RandomForestRegressor(n_estimators=100, max_depth=1,
    max_features='sqrt', random_state=0)
rfr.fit(reg_X_train, reg_y_train)
print(f'随机森林：{rmse(rfr):.3f}')

# 堆垛，默认元学习器为带L2正则化约束的线性回归
stkr = StackingRegressor(estimators=[
    ('knn', knnr),
    ('ln', lnr),
    ('rf', rfr)
])
stkr.fit(reg_X_train, reg_y_train)
print(f'Stacking：{rmse(stkr):.3f}')

# 带有输入特征的堆垛
stkr_pt = StackingRegressor(estimators=[
    ('knn', knnr),
    ('ln', lnr),
    ('rf'

