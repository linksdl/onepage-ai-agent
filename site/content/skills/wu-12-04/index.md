+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·累积分布函数"
skill_id = "wu-12-04"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "为了指定处理随机变量时使用的概率度量，通常可以方便地指定替代函数(CDF、PDF和PMF)，在本节和接下来的两节中，我们"
math = true
+++

# 累积分布函数
为了指定处理随机变量时使用的概率度量，通常可以方便地指定替代函数(**CDF**、**PDF**和**PMF**)，在本节和接下来的两节中，我们将依次描述这些类型的函数。

**累积分布函数(CDF)**是函数$F_{X} : \mathbb{R} \rightarrow[0,1]$，它将概率度量指定为：
$$
F_{X}(x) \triangleq P(X \leq x)
$$
通过使用这个函数，我们可以计算任意事件发生的概率。图1显示了一个样本**CDF**函数。

![](/images/wu/c89fd93c5d6dccce89762d57fcd66dac.png)

<center>图1：一个累计分布函数(CDF)</center>
**性质：**

- $0 \leq F_{X}(x)\leq 1$
- $\lim _{x \rightarrow-\infty} F_{X}(x)=0$
- $\lim _{x \rightarrow\infty} F_{X}(x)=1$
- $x \leq y \Longrightarrow  F_{X}(x)\leq F_{X}(y)$
