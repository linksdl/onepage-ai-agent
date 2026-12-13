+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·联合分布和边缘分布"
skill_id = "wu-12-11"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "假设我们有两个随机变量，一个方法是分别考虑它们。如果我们这样做，我们只需要和。但是如果我们想知道在随机实验的结果中，和同"
math = true
+++

# 联合分布和边缘分布
假设我们有两个随机变量，一个方法是分别考虑它们。如果我们这样做，我们只需要$F_X (x)$和$F_Y (y)$。但是如果我们想知道在随机实验的结果中，$X$和$Y$同时假设的值，我们需要一个更复杂的结构，称为$X$和$Y$的**联合累积分布函数**，定义如下:
$$
F_{XY}(x,y)=P(X \leq x,Y \leq y)
$$


可以证明，通过了解联合累积分布函数，可以计算出任何涉及到$X$和$Y$的事件的概率。

联合**CDF**: $F_{XY }(x,y)$和每个变量的联合分布函数$F_X(x)$和$F_Y (y)$分别由下式关联:
$$
F_{X}(x)=\lim _{y \rightarrow \infty} F_{X Y}(x, y) d y
$$

$$
F_{Y}(y)=\lim _{y \rightarrow \infty} F_{X Y}(x, y) dx
$$
这里我们称$F_X(x)$和$F_Y (y)$为 $F_{XY }(x,y)$的**边缘累积概率分布函数**。

**性质：**

- $0 \leq F_{XY }(x,y) \leq 1$
- $\lim _{x, y \rightarrow \infty} F_{X Y}(x, y)=1$
- $\lim _{x, y \rightarrow -\infty} F_{X Y}(x, y)=0$
- $F_{X}(x)=\lim _{y \rightarrow \infty} F_{X Y}(x, y)$
