+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·方差"
skill_id = "wu-12-08"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "随机变量的方差是随机变量的分布围绕其平均值集中程度的度量。形式上，随机变量的方差定义为："
math = true
+++

# 方差
随机变量$X$的**方差**是随机变量$X$的分布围绕其平均值集中程度的度量。形式上，随机变量$X$的方差定义为：
$$
\operatorname{Var}[X] \triangleq E\left[(X-E(X))^{2}\right]
$$
使用上一节中的性质，我们可以导出方差的替代表达式:
$$
\begin{aligned} E\left[(X-E[X])^{2}\right] &=E\left[X^{2}-2 E[X] X+E[X]^{2}\right] \\ &=E\left[X^{2}\right]-2 E[X] E[X]+E[X]^{2} \\ &=E\left[X^{2}\right]-E[X]^{2} \end{aligned}
$$

其中第二个等式来自期望的线性，以及$E[X]$相对于外层期望实际上是常数的事实。

**性质：**

- 对于任意常数 $a \in \mathbb{R}$，$Val[a]=0$
- 对于任意常数 $a \in \mathbb{R}$，$Var[af(X)]=a^2Var[f(X)]$

**举例：**

计算均匀随机变量$X$的平均值和方差，任意$x \in [0，1]$，其**PDF**为 $p_X(x)= 1$，其他地方为0。
$$
E[X]=\int_{-\infty}^{\infty} x f_{X}(x) d x=\int_{0}^{1} x d x=\frac{1}{2}
$$
$$
E\left[X^{2}\right]=\int_{-\infty}^{\infty} x^{2} f_{X}(x) d x=\int_{0}^{1} x^{2} d x=\frac{1}{3}
$$
$$
Var[X]=E[X^2]-E[X]^2=\frac{1}{3}-\frac{1}{4}=\frac{1}{12}
$$
**举例：**

假设对于一些子集$A \subseteq \Omega$，有$g(x) = 1\{x \in A\}$，计算$E[g(X)]$?

**离散情况：**
$$
E[g(X)]=\sum_{x \in V a l(X)} 1\{x \in A\} P_{X}(x) d x=\sum_{x \in A} P_{X}(x) d x=P(x \in A)
$$

**连续情况：**
$$
E[g(X)]=\int_{-\infty}^{\infty} 1\{x \in A\} f_{X}(x) d x=\int_{x \in A} f_{X}(x) d x=P(x \in A)
$$
