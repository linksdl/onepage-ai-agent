+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "支持向量机"
skill_id = "ml-svm"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "支持向量机：最大间隔与硬/软间隔、对偶问题与拉格朗日、核技巧与常见核函数、SMO 求解、SVR 回归，含完整推导、对比表、代码与面试追问链。"
math = true
+++

# 支持向量机

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`ml-svm`

## 技能概述

支持向量机（SVM）是深度学习流行之前最强的"浅层"分类器之一，至今在小样本、高维、清晰间隔的场景仍有优势。它的核心思想不是"找一个分开两类的超平面"（这样的平面有无穷多个），而是**找间隔最大的那个超平面**——只对少数几个"支撑向量"敏感，因此泛化能力强、不怕维度高。

主线：**最大间隔 → 拉格朗日对偶 → 核技巧处理非线性 → 软间隔容忍噪声 → SMO 高效求解**。

```mermaid
flowchart TD
    A[线性可分<br/>最大间隔超平面] --> B[原始问题<br/>min ½‖w‖² s.t. yᵢwxᵢ+b≥1]
    B -->|拉格朗日对偶| C[对偶问题<br/>只含内积 xᵢ·xⱼ]
    C -->|非线性: 映射到高维| D[核技巧 K xᵢ,xⱼ<br/>隐式高维无需算 φ]
    C -->|有噪声/不可分| E[软间隔 + 松弛变量 ξ<br/>惩罚参数 C]
    D --> F[SMO 求解 α]
    E --> F
    F --> G[分类: sign ΣαᵢyᵢK+b]
    F --> H[SVR: 回归版 ε-不敏感损失]
```

## 最大间隔与原始问题

设训练集 $(\mathbf{x}_i,y_i)$，$y_i\in\{-1,+1\}$。超平面为 $\mathbf{w}^\top\mathbf{x}+b=0$。点到平面的距离为 $|\mathbf{w}^\top\mathbf{x}+b|/\|\mathbf{w}\|$。若要求正确分类的点满足 $y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1$（把两条边界超平面归一化到 ±1），则两类之间的**间隔（margin）**为 $2/\|\mathbf{w}\|$。最大化间隔等价于最小化 $\|\mathbf{w}\|^2$：

$$\min_{\mathbf{w},b}\ \frac{1}{2}\|\mathbf{w}\|^2 \quad \text{s.t.}\quad y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1,\ \forall i$$

这是凸二次规划。注意：间隔只由离超平面最近的几个点决定——这些点就是**支持向量**（对应约束取等号），移动其他点只要不越过边界，解就不变。这解释了 SVM 为何"稀疏"且鲁棒。

## 对偶问题与核技巧

引入拉格朗日乘子 $\alpha_i\ge 0$，对 $\mathbf{w},b$ 求极小、再对 $\alpha$ 求极大，得到对偶问题：

$$\max_{\boldsymbol\alpha}\ \sum_{i=1}^n\alpha_i-\frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j\,\mathbf{x}_i^\top\mathbf{x}_j \quad \text{s.t.}\quad \sum_i\alpha_i y_i=0,\ \alpha_i\ge 0$$

最终分类器 $\hat y=\mathrm{sign}\big(\sum_i \alpha_i y_i\,\mathbf{x}_i^\top\mathbf{x}+b\big)$。**关键观察：数据和算法只通过内积 $\mathbf{x}_i^\top\mathbf{x}_j$ 打交道。** 于是把内积换成核函数 $K(\mathbf{x}_i,\mathbf{x}_j)=\phi(\mathbf{x}_i)^\top\phi(\mathbf{x}_j)$，就等价于先把数据映射到高维特征空间 $\phi$ 再线性分类，却**不用显式计算高维坐标**——这就是核技巧。常用核：

| 核函数 | 形式 | 特点 |
| --- | --- | --- |
| 线性核 | $\mathbf{x}_i^\top\mathbf{x}_j$ | 特征数多、线性可分首选，最快 |
| 多项式核 | $(\gamma\,\mathbf{x}_i^\top\mathbf{x}_j+r)^d$ | 显式阶数 $d$，易过拟合 |
| RBF / 高斯核 | $\exp(-\gamma\|\mathbf{x}_i-\mathbf{x}_j\|^2)$ | 最常用，无穷维映射，$\gamma$ 控制宽度 |
| Sigmoid 核 | $\tanh(\gamma\mathbf{x}_i^\top\mathbf{x}_j+r)$ | 类似神经网络激活，未必正定 |

## 软间隔与正则化

现实数据有噪声、可能线性不可分。引入松弛变量 $\xi_i\ge 0$ 允许个别点违反间隔：

$$\min_{\mathbf{w},b,\boldsymbol\xi}\ \frac{1}{2}\|\mathbf{w}\|^2+C\sum_i\xi_i \quad \text{s.t.}\ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1-\xi_i$$

惩罚参数 $C$ 控制"间隔宽度"与"错分容忍"的权衡：**$C$ 大 → 几乎不容错、间隔窄、易过拟合；$C$ 小 → 容忍更多错分、间隔宽、易欠拟合**。这个 $\frac{1}{2}\|\mathbf{w}\|^2$ 项本质就是 L2 正则（见技能 `norm`）。对偶约束相应变为 $0\le\alpha_i\le C$（这就是"盒约束"）。

## SVR：回归版本

SVM 也能做回归（SVR）：目标是在 $\varepsilon$ 容差内拟合，只有预测误差超过 $\varepsilon$ 的点才计损失（$\varepsilon$-不敏感损失），同样用核技巧和对偶求解。它和分类 SVM 的区别只是损失函数与约束形式。

## 代码

```python
from sklearn.svm import SVC, SVR
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=500, n_features=20, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

# RBF 核分类；C 越大越不容错，gamma 越大单样本影响范围越小
clf = SVC(kernel="rbf", C=1.0, gamma="scale")
clf.fit(Xtr, ytr)
print(clf.score(Xte, yte))
print("支持向量数:", clf.n_support_)   # 只有支持向量决定分界面

# SVR 回归
# reg = SVR(kernel="rbf", C=1.0, epsilon=0.1).fit(Xtr, ytr)
```

## 面试追问链

- **Q：SVM 为什么用最大间隔？** → 间隔越大，对训练扰动的容忍越强，泛化界越好（结构风险最小化）。
- **Q：为什么支持向量机叫"向量"机？** → 决策函数只依赖少数支持向量的内积，其他样本不影响结果。
- **Q：为什么要推导对偶问题？** → 对偶把问题变成只含内积的形式，才能自然引入核技巧；且约束更简洁便于 SMO 求解。
- **Q：核技巧的本质是什么？** → 用核函数替代高维特征空间里的内积，隐式升维、避免维度灾难下的显式计算。
- **Q：RBF 核的 $\gamma$ 和 $C$ 怎么调？** → 网格搜索 + 交叉验证；$\gamma$ 大/$C$ 大易过拟合，反之欠拟合。
- **Q：软间隔的 $C$ 是什么含义？** → 错分惩罚，等价于正则强度的倒数；$C\to\infty$ 退化为硬间隔。
- **Q：SVM 和逻辑回归区别？** → LR 输出概率、对所有点敏感、用交叉熵；SVM 只关心支持向量与间隔、输出决策边界。
- **Q：SVM 缺点？** → 大规模样本训练慢（$O(n^2)$ 级）、对缺失值和尺度敏感（需标准化）、概率输出需额外校准。

## 推荐学习资源

- [斯坦福 CS229 讲义：SVM](https://cs229.stanford.edu/notes2022fall/cs229-notes3.pdf)
- [scikit-learn：支持向量机](https://scikit-learn.org/stable/modules/svm.html)
- [周志华《机器学习》第 6 章 支持向量机](https://book.douban.com/subject/26708119/)

## 关联技能点

→ `ml-linear`（线性分类器基础）、`norm`（L2 正则与间隔的关系）、`feat-eng`（特征缩放对 SVM 至关重要）、`ml-tree`（另一类经典分类器对比）
