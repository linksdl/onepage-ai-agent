+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·概率密度函数"
skill_id = "wu-12-06"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "对于一些连续随机变量，累积分布函数处可微。在这些情况下，我们将概率密度函数(PDF)定义为累积分布函数的导数，即："
math = true
+++

# 概率密度函数
对于一些连续随机变量，累积分布函数$F_X (x)$处可微。在这些情况下，我们将**概率密度函数(PDF)**定义为累积分布函数的导数，即：
$$
f_{X}(x) \triangleq \frac{d F_{X}(x)}{d x}
$$

请注意，连续随机变量的概率密度函数可能并不总是存在的(即，如果它不是处处可微)。 

根据微分的性质，对于很小的$\Delta x$，
$$
P(x \leq X \leq x+\Delta x) \approx f_{X}(x) \Delta x
$$
**CDF**和**PDF(**当它们存在时！)都可用于计算不同事件的概率。但是应该强调的是，任意给定点的**概率密度函数(PDF)**的值不是该事件的概率，即$f _X (x) \not = P(X = x)$。例如，$f _X (x)$可以取大于1的值(但是$f _X (x)$在$\mathbb{R}$的任何子集上的积分最多为1)。

**性质：**

- $f_X(x)\geq 0$
- $\int_{-\infty}^{\infty} f_{X}(x)=1$
- $\int_{x \in A} f_{X}(x) d x=P(X \in A)$
