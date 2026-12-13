+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·概率质量函数"
skill_id = "wu-12-05"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "当随机变量取有限种可能值(即，是离散随机变量)时，表示与随机变量相关联的概率度量的更简单的方法是直接指定随机变量可以假设"
math = true
+++

# 概率质量函数
当随机变量$X$取有限种可能值(即，$X$是离散随机变量)时，表示与随机变量相关联的概率度量的更简单的方法是直接指定随机变量可以假设的每个值的概率。特别地，概率质量函数(**PMF**)是函数 $p_{X} : \Omega \rightarrow \mathbb{R}$，这样：
$$
p_{X}(x) \triangleq P(X=x)
$$

在离散随机变量的情况下，我们使用符号$Val(X)$表示随机变量$X$可能假设的一组可能值。例如，如果$X(\omega)$是一个随机变量，表示十次投掷硬币中的正面数，那么$Val(X) =\{0，1，2，...，10\}$。

**性质：**

- $0 \leq p_{X}(x)\leq 1$
- $\sum_{x \in V \text { al }(X)} p_{X}(x)=1$
- $\sum_{x \in A} p_{X}(x)=P(X \in A)$
