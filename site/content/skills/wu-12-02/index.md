+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·条件概率和独立性"
skill_id = "wu-12-02"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "假设是一个概率非0的事件，我们定义在给定的条件下 的条件概率为："
math = true
+++

# 条件概率和独立性

假设$B$是一个概率非0的事件，我们定义在给定$B$的条件下$A$ 的条件概率为：
$$
P(A | B) \triangleq \frac{P(A \cap B)}{P(B)}
$$
换句话说，$P(A|B$)是度量已经观测到$B$事件发生的情况下$A$事件发生的概率，两个事件被称为独立事件当且仅当$P(A \cap B) = P(A)P(B)$（或等价地，$P(A|B) = P(A)$)。因此，独立性相当于是说观察到事件$B$对于事件$A$的概率没有任何影响。
