+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·期望"
skill_id = "wu-12-07"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "假设是一个离散随机变量，其PMF为 ，是一个任意函数。在这种情况下，可以被视为随机变量，我们将的期望值定义为："
math = true
+++

# 期望
假设$X$是一个离散随机变量，其**PMF**为 $p_X (x)$，$g : \mathbb{R} \longrightarrow \mathbb{R}$是一个任意函数。在这种情况下，$g(X)$可以被视为随机变量，我们将$g(X)$的期望值定义为：
$$
E[g(X)] \triangleq \sum_{x \in V a l(X)} g(x) p_{X}(x)
$$
如果$X$是一个连续的随机变量，其**PDF** 为$f _X (x)$，那么$g(X)$的期望值被定义为：
$$
E[g(X)] \triangleq \int_{-\infty}^{\infty} g(x) f_{X}(x) d x
$$

直觉上，$g(X)$的期望值可以被认为是$g(x)$对于不同的$x$值可以取的值的“加权平均值”，其中权重由$p_X(x)$或$f_X(x)$给出。作为上述情况的特例，请注意，随机变量本身的期望值，是通过令$g(x) = x$得到的，这也被称为随机变量的平均值。

**性质：**

- 对于任意常数 $a \in \mathbb{R}$，$E[a]=a$
- 对于任意常数 $a \in \mathbb{R}$，$E[af(X)]=aE[f(X)]$
- (线性期望)：$E[f(X)+g(X)]=E[f(X)]+E[g(X)]$
- 对于一个离散随机变量$X$，$E[1\{X=k\}]=P(X=k)$
