+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "朴素贝叶斯"
skill_id = "naive-bayes"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "朴素贝叶斯：贝叶斯定理与条件独立假设、拉普拉斯平滑、三种模型（多项式/伯努利/高斯）、文本分类应用，含推导、对比表、代码与面试追问链。"
math = true
+++

# naive-bayes

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`naive-bayes`

## 技能概述

朴素贝叶斯是基于贝叶斯定理 + "特征条件独立"假设的分类器。它假设给定类别时各特征相互独立，把联合概率拆成边缘概率的乘积，从而用极少参数高效估计。虽然这个假设常常不成立，但在文本分类等高维稀疏任务上表现意外地好，且训练极快、可在线更新。

主线：**贝叶斯定理 → 条件独立假设 → 极大似然估计 → 拉普拉斯平滑 → 三种朴素贝叶斯模型**。

```mermaid
flowchart TD
    A[输入特征 x1...xd] --> B[贝叶斯定理<br/>P(c|x) ∝ P(c)ΠP(xi|c)]
    B --> C{特征类型}
    C -->|词频| D[多项式 NB]
    C -->|0/1| E[伯努利 NB]
    C -->|连续| F[高斯 NB]
    D & E & F --> G[拉普拉斯平滑<br/>避免零概率]
    G --> H[argmax 后验 → 分类]
```

## 贝叶斯定理与条件独立假设

$$
P(c\mid \mathbf{x})=\frac{P(c)P(\mathbf{x}\mid c)}{P(\mathbf{x})}\propto P(c)\prod_{i=1}^{d}P(x_i\mid c)
$$

条件独立假设：给定类别 $c$ 时，$x_i$ 之间互相独立，于是 $P(\mathbf{x}\mid c)=\prod_i P(x_i\mid c)$。这把需要估计的指数级参数降到线性级。

## 三种模型

| 模型 | 特征 | $P(x_i\mid c)$ 估计 | 适用 |
|---|---|---|---|
| 多项式 NB | 词频计数 | 类别下词频占比 + 平滑 | 文本分类（主流） |
| 伯努利 NB | 0/1 出现 | 类别下该词出现概率 | 短文本、二值特征 |
| 高斯 NB | 连续值 | 正态分布 $\mathcal{N}(\mu_c,\sigma_c^2)$ | 连续特征 |

## 拉普拉斯平滑

某词在某类没出现时 $P(x_i\mid c)=0$ 会让整个乘积为 0。加一平滑：
$$
P(x_i\mid c)=\frac{N_{c,i}+\alpha}{N_c+\alpha V}
$$
其中 $V$ 是词表大小、$\alpha=1$ 为拉普拉斯平滑，$\alpha<1$ 为 Lidstone 平滑。

## 代码：多项式朴素贝叶斯

```python
import numpy as np
class MultinomialNB:
    def fit(self, X, y, alpha=1.0):
        # X: (n_samples, n_words) 词频矩阵
        classes = np.unique(y)
        self.log_prior = {}
        self.log_lik = {}
        V = X.shape[1]
        for c in classes:
            Xc = X[y == c]
            self.log_prior[c] = np.log(len(Xc) / len(X))
            counts = Xc.sum(axis=0) + alpha
            self.log_lik[c] = np.log(counts / counts.sum())
        return self

    def predict(self, X):
        scores = np.array([self.log_prior[c] + X @ self.log_lik[c]
                           for c in self.log_prior])
        return np.array(list(self.log_prior))[scores.argmax(axis=0)]
```

## 面试追问链

- **Q：为什么叫"朴素"？** → 因为它做了特征条件独立的强假设，现实中往往不成立，但换来参数量与计算的大幅下降。
- **Q：为什么文本分类上效果好？** → 高维稀疏、词间近似独立、数据量足够时后验排序稳健；且对无关特征不敏感。
- **Q：什么是零概率问题？** → 测试词在训练某类没出现会导致概率为 0；用拉普拉斯平滑加先验避免。
- **Q：朴素贝叶斯和逻辑回归区别？** → NB 是生成模型、假设特征独立、无需迭代训练；LR 是判别模型、不假设独立、用梯度优化。
- **Q：NB 的缺点？** → 条件独立假设不现实、对特征相关性和输入分布敏感、概率估计不准（但分类排序可用）。

## 推荐学习资源

- [Stanford CS229 机器学习讲义](https://cs229.stanford.edu/)
- [scikit-learn 朴素贝叶斯文档](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [周志华《机器学习》第 7 章](https://book.douban.com/subject/26708119/)

## 关联技能点

→ `ml-linear`、`knn`、`metrics`、`feat-eng`、`ml-tree`

