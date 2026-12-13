+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "线性代数"
skill_id = "math-linear"
level = "入门"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 3
description = "深度学习所需的线性代数：标量/向量/矩阵/张量与形状、降维与广播、点积/矩阵乘、L1/L2/Frobenius 范数及其作为目标函数，并延伸到特征分解、SVD、正定矩阵与 PCA。以动手学深度学习线性代数一节为主体，联网补 SVD/PCA，含公式、图、代码与面试追问链。"
math = true
+++

# 线性代数

> **等级**：入门 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-linear`

## 技能概述

线性代数是深度学习的"数据结构与运算语言"：一张灰度图是矩阵、一批彩色图是四阶张量、全连接层是一次矩阵乘法、注意力是一次 $\mathbf{QK}^\top$。本篇顺着动手学深度学习的脉络，从标量一路搭到张量：先建立**形状（shape）**直觉，再讲降维/广播、点积与矩阵乘、范数，最后延伸到特征分解、SVD 与 PCA——这些是理解 PCA 降维、推荐系统、权重初始化和"为什么矩阵能表示变换"的关键。

一句话记住核心对象：**标量是 0 阶、向量是 1 阶、矩阵是 2 阶、张量是任意阶**；深度学习里的一切数据都是张量。

```mermaid
flowchart TD
    S[标量 scalar<br/>0 阶] --> V[向量 vector<br/>1 阶]
    V --> M[矩阵 matrix<br/>2 阶]
    M --> T[张量 tensor<br/>n 阶]
    V --> D[点积 dot<br/>向量→标量]
    M --> MM[矩阵-向量/矩阵-矩阵乘]
    T --> RD[降维 sum/mean<br/>axis 指定轴]
    RD --> BC[广播 broadcast<br/>形状自动对齐]
    V --> N[范数 norm<br/>L1/L2/Frobenius]
    M --> EVD[特征分解<br/>方阵]
    M --> SVD[SVD<br/>任意矩阵]
    EVD --> PCA[PCA 降维]
    SVD --> PCA
```

## 标量、向量、矩阵、张量

**标量**就是一个数，用 $x\in\mathbb{R}$ 表示，在代码里是零维张量。`len()` 拿不到它的长度。

**向量**是标量组成的一维数组 $\mathbf{x}=[x_1,x_2,\dots,x_n]^\top$，长度也叫**维度（dimensionality）**。向量既表示数据的一个样本（如一组特征），也表示空间中的一个点/方向。

**矩阵**是二维数组 $\mathbf{A}\in\mathbb{R}^{m\times n}$，形状为 $(m,n)$；行列数相等叫**方阵**。转置 $\mathbf{A}^\top$ 交换行列。

**张量**是任意阶数组：向量是一阶张量、矩阵是二阶张量，图像（高×宽×通道）、视频、一批样本都是更高阶张量。张量的核心属性是**形状**和**数据类型（dtype）**。

## 降维与广播

沿指定轴求和会**降维**：对矩阵 $\mathbf{A}\in\mathbb{R}^{m\times n}$，`sum(axis=0)` 对所有行求和得到长度 $n$ 的向量（0 轴消失），`sum(axis=1)` 对所有列求和得到长度 $m$ 的向量。若想保持维度（便于后续广播），用 `keepdims=True`。

**广播（broadcasting）**是张量运算的灵魂：当两个张量形状不同时，框架自动把较小的沿长度为 1 的轴复制扩展，使形状对齐后再逐元素运算。典型如一个向量加到一个矩阵的每一行——向量被"广播"到与矩阵同行数。理解广播能看懂绝大多数深度学习代码里的隐式形状变换。

## 点积与矩阵乘法

**点积** $\mathbf{x}^\top\mathbf{y}=\sum_i x_i y_i$ 把两个等长向量压成一个标量，几何上是 $\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$——衡量两个向量的相似度（注意力机制的核心就是点积打分）。

**矩阵-向量积** $\mathbf{A}\mathbf{x}$：把 $\mathbf{A}$ 的每一行与 $\mathbf{x}$ 点积，结果是把 $\mathbf{x}$ 从 $\mathbb{R}^n$ 线性映射到 $\mathbb{R}^m$。**矩阵-矩阵乘** $\mathbf{C}=\mathbf{A}\mathbf{B}$，元素 $c_{ij}=\sum_k a_{ik}b_{kj}$，形状 $(m\times k)\times(k\times n)\to(m\times n)$。全连接层 $y=\mathbf{W}x+b$ 本质就是一次矩阵-向量乘；批量样本则是一次矩阵-矩阵乘，这正是 GPU 擅长的高度并行运算。

## 范数：向量的"大小"

范数 $\|\mathbf{x}\|$ 把向量映射成标量，度量其"有多大"，需满足齐次性、非负性、三角不等式，且仅零向量范数为 0。常见范数：

| 范数 | 定义 | 直观 / 用途 |
| --- | --- | --- |
| $L_1$ | $\\|\mathbf{x}\\|_1=\sum_i\\|x_i\\|$ | 曼哈顿距离；诱导稀疏（Lasso） |
| $L_2$ | $\\|\mathbf{x}\\|_2=\sqrt{\sum_i x_i^2}$ | 欧氏距离；最常用 |
| $L_p$ | $\\|\mathbf{x}\\|_p=(\sum_i\\|x_i\\|^p)^{1/p}$ | 统一形式，$p\to\infty$ 为最大范数 |
| Frobenius | $\\|\mathbf{X}\\|_F=\sqrt{\sum_{i,j}X_{ij}^2}$ | 矩阵的 $L_2$，度量矩阵"大小" |

**范数与目标函数**：很多训练目标就是在优化范数。让权重小 → 加 $L_2$ 正则 $\frac{\lambda}{2}\|\mathbf{w}\|^2$（权重衰减，防过拟合）；让权重稀疏 → 加 $L_1$ 正则；推荐系统里预测评分与真实评分之差用 Frobenius 范数衡量。范数把"我们希望模型具有的性质"写成了可优化的数学目标。

## 特征分解与 SVD（联网补充）

**特征分解**：方阵 $\mathbf{A}$ 若可对角化，存在特征向量 $\mathbf{v}$ 与特征值 $\lambda$ 使 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$——特征向量在变换下方向不变，只被拉伸 $\lambda$ 倍。实对称矩阵的特征值全为实数、特征向量可正交，故可正交对角化 $\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$。

**正定矩阵**：对所有非零 $\mathbf{x}$ 有 $\mathbf{x}^\top\mathbf{A}\mathbf{x}>0$（半正定则 $\ge 0$）。协方差矩阵、核矩阵都是半正定的；正定保证二次型有唯一极小值，是凸优化的基石。

**SVD（奇异值分解）**：任意矩阵（不要求是方阵）都能分解

$$\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$$

其中 $\mathbf{U},\mathbf{V}$ 正交，$\boldsymbol{\Sigma}$ 对角线上是奇异值 $\sigma_1\ge\sigma_2\ge\dots\ge0$。它把任意线性变换拆成"**旋转 → 沿各轴缩放 → 再旋转**"。奇异值与特征值的关系：$\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$；矩阵秩 = 非零奇异值个数。对称正定矩阵的奇异值等于特征值。

SVD 的关键性质是**奇异值衰减极快**——前几个大奇异值就集中了矩阵绝大部分"能量"，截掉小的即可近似重建（低秩近似），这是图像压缩、去噪、降维的数学根据。

## PCA：特征分解与 SVD 的落地

PCA 找数据方差最大的方向投影。步骤：中心化数据 $\mathbf{X}$ → 协方差 $\mathbf{C}=\frac{1}{n}\mathbf{X}^\top\mathbf{X}$（实对称）→ 对 $\mathbf{C}$ 特征分解，取最大特征值对应的特征向量作主成分 → 投影降维。因为 $\mathbf{X}^\top\mathbf{X}$ 正是 SVD 中的项，所以**直接对 $\mathbf{X}$ 做 SVD 与对 $\mathbf{C}$ 做特征分解等价**，且 SVD 数值更稳、在特征维度远大于样本数时更高效。PCA 丢掉的正是方差最小（信息量最少）的方向。

## 代码示例

```python
import numpy as np

# 形状与降维
A = np.arange(20).reshape(5, 4)          # 矩阵形状 (5,4)
print(A.sum(axis=0).shape, A.sum(axis=1).shape)   # (4,) (5,)
print(A.sum(axis=1, keepdims=True).shape)         # (5,1) 保维，便于广播

# 点积与矩阵乘
x, y = np.array([1., 2., 3.]), np.array([4., 5., 6.])
print(x @ y)                              # 点积 → 32.0
W = np.arange(12).reshape(4, 3)
print((W @ x).shape)                      # (4,) 全连接层的一次线性映射

# 范数
print(np.abs(x).sum(), np.linalg.norm(x, 2))   # L1=6, L2≈3.74
print(np.linalg.norm(A, 'fro'))                # Frobenius

# SVD 与 PCA
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print(s)                                  # 奇异值，通常快速衰减
# 低秩近似：只保留前 k 个奇异值
k = 2
A_approx = (U[:, :k] * s[:k]) @ Vt[:k, :]
```

## 面试追问链

- **Q：点积的几何意义？** → $\mathbf{x}^\top\mathbf{y}=\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$，衡量方向相似度；是注意力打分的根基。
- **Q：矩阵乘法的计算复杂度？** → $(m\times k)(k\times n)$ 是 $O(mkn)$；GPU 高度并行，批量一次算完。
- **Q：$L_1$ 与 $L_2$ 范数做正则的区别？** → $L_2$ 让权重整体变小、平滑；$L_1$ 产生稀疏解（很多权重恰好为 0），可做特征选择。
- **Q：SVD 和特征分解区别？** → 特征分解仅限可对角化方阵；SVD 适用任意矩阵，数值更稳，$\sigma_i=\sqrt{\lambda_i(A^\top A)}$。
- **Q：为什么 PCA 用 SVD？** → 协方差 $C\propto X^\top X$，对 $X$ 做 SVD 与对 $C$ 特征分解等价，且避开显式算 $X^\top X$（高维时昂贵、损精度）。
- **Q：秩与奇异值关系？** → 秩 = 非零奇异值个数；小奇异值对应噪声/冗余方向，截掉即降维去噪。
- **Q：广播的规则？** → 从尾部维度对齐，各维相等或其中一个为 1（1 被扩展）；不兼容则报错。

<!-- course-full-migration:ml-books:start -->

## 推荐学习资源

- [3Blue1Brown：线性代数的本质](https://www.3blue1brown.com/topics/linear-algebra)
- [动手学深度学习：线性代数（在线版）](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html)
- [MIT OCW：线性代数 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)
- [DataCamp：奇异值分解（SVD）教程](https://datacamp.com/zh/tutorial/singular-value-decomposition)

## 关联技能点

→ `math-prob`、`math-opt`、`math-info`、`math-calc`
