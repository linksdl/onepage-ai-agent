+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·联合概率和边缘概率质量函数"
skill_id = "wu-12-12"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "如果和是离散随机变量，那么联合概率质量函数  由下式定义："
math = true
+++

# 联合概率和边缘概率质量函数
如果$X$和$Y$是离散随机变量，那么**联合概率质量函数**  $p_{X Y} : \mathbb{R} \times \mathbb{R} \rightarrow [0,1]$由下式定义：

$$
p_{X Y}(x,y)=P(X=x,Y=y)
$$

这里, 对于任意$x$，$y$，$0 \leq P_{XY} (x,y) \leq 1$, 并且 $\sum_{x \in V a l(X)} \sum_{y \in V a l(Y)} P_{X Y}(x, y)=1$

两个变量上的**联合PMF**分别与每个变量的概率质量函数有什么关系？事实上：
$$
p_{X}(x)=\sum_{y} p_{X Y}(x, y)
$$

对于$p_Y (y)$类似。在这种情况下，我们称$p_X(x)$为$X$的边际概率质量函数。在统计学中，将一个变量相加形成另一个变量的边缘分布的过程通常称为“边缘化”。
