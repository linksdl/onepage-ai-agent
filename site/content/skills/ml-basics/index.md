+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机器学习基础概念"
skill_id = "ml-basics"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "机器学习的基础概念：任务类型、过拟合与欠拟合、偏差—方差分解、正则化与交叉验证。"
math = true
+++

# 机器学习基础概念

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`ml-basics`

## 概念

机器学习研究如何让计算机从数据（经验 $E$）中学习，使它在任务 $T$ 上的性能度量 $P$ 随经验增加而提高。按训练数据是否带标签分为：

- **监督学习**：训练数据带标签，学习一个从输入到输出的映射 $f: x \mapsto y$。输出离散为分类，连续为回归。
- **无监督学习**：训练数据无标签，挖掘数据内部结构，如聚类、降维、密度估计。
- **强化学习**：智能体与环境交互，根据奖励信号学习策略。

模型在训练集上的误差叫**经验误差**，在新样本上的误差叫**泛化误差**。学习的目标是让泛化误差尽量小。

## 过拟合、欠拟合与偏差—方差

训练误差低而测试误差高叫**过拟合**；训练误差和测试误差都高叫**欠拟合**。在平方损失下，期望泛化误差可以分解为：

$$
\mathbb{E}\left[(y-\hat f(x))^2\right]=\underbrace{\left(\mathbb{E}[\hat f(x)]-f(x)\right)^2}_{\text{偏差的平方}}
+\underbrace{\mathbb{E}\left[(\hat f(x)-\mathbb{E}[\hat f(x)])^2\right]}_{\text{方差}}
+\underbrace{\mathbb{E}\left[(y-f(x))^2\right]}_{\text{噪声}}
$$

模型容量越大，偏差越小、方差越大，训练过程从欠拟合走向过拟合。抑制过拟合的常用手段是**正则化**，把经验风险最小化改为结构风险最小化：

$$
\min_f \ \frac{1}{N}\sum_{i=1}^{N} L\big(y_i, f(x_i)\big)+\lambda\,\Omega(f)
$$

其中 $\Omega(f)$ 表示模型复杂度，$\lambda$ 用来权衡训练误差与复杂度。$L_2$ 正则取 $\Omega(f)=\lVert w\rVert_2^2$，$L_1$ 正则取 $\Omega(f)=\lVert w\rVert_1$。

```mermaid
flowchart LR
    A[数据] --> B[划分训练集、验证集、测试集]
    B --> C[选择模型与超参数]
    C --> D[训练]
    D --> E{验证误差}
    E -- 训练误差也高 --> F[欠拟合：加大容量、增加特征]
    E -- 训练误差低但验证误差高 --> G[过拟合：正则化、增加数据、早停]
    F --> C
    G --> C
    E -- 可接受 --> H[在测试集上评估]
```

## 交叉验证

数据不多时用 $k$ 折交叉验证：把数据分成 $k$ 份，轮流用其中一份做验证、其余做训练，取 $k$ 次验证误差的均值来选择模型和超参数。

## 代码：交叉验证选择正则化强度

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

X, y = load_breast_cancer(return_X_y=True)

# C 是正则化强度的倒数：C 越小，L2 正则越强
for C in [0.01, 0.1, 1.0, 10.0]:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    scores = cross_val_score(model, X, y, cv=5)          # 5 折交叉验证
    print(f"C={C:<5} 验证准确率均值={scores.mean():.4f} 标准差={scores.std():.4f}")
```

## 对照表

| 现象 | 判断 | 常用对策 |
|---|---|---|
| 训练误差高，验证误差高 | 欠拟合，偏差大 | 增大模型容量、增加特征、减弱正则化 |
| 训练误差低，验证误差高 | 过拟合，方差大 | 正则化、增加训练数据、早停、Dropout |
| 验证误差随训练轮数持续上升 | 开始过拟合 | 在最低点处早停 |

## 参考来源

- [scikit-learn 交叉验证文档](https://scikit-learn.org/stable/modules/cross_validation.html)
