+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·一些常见的随机变量"
skill_id = "wu-12-09"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "- 伯努利分布：硬币掷出正面的概率为（其中：），如果正面发生，则为1，否则为0。"
math = true
+++

# 一些常见的随机变量
**离散随机变量**

- 伯努利分布：硬币掷出正面的概率为$p$（其中：$0 \leq p \leq 1$），如果正面发生，则为1，否则为0。
  $$
  p(x)=\left\{\begin{array}{ll}{p} & {\text { if } p=1} \\ {1-p} & {\text { if } p=0}\end{array}\right.
  $$

- 二项式分布：掷出正面概率为$p$（其中：$0 \leq p \leq 1$）的硬币$n$次独立投掷中正面的数量。
$$
p(x)=\left(\begin{array}{l}{n} \\ {x}\end{array}\right) p^{x}(1-p)^{n-x}
$$

- 几何分布：掷出正面概率为$p$（其中：$p >0$）的硬币第一次掷出正面所需要的次数。

  

- 泊松分布：用于模拟罕见事件频率的非负整数的概率分布（其中：$\lambda >0$）。
$$
p(x)=e^{-\lambda} \frac{\lambda^{x}}{x !}
$$

**连续随机变量**

- 均匀分布：在$a$和$b$之间每个点概率密度相等的分布（其中：$a<b$）。
$$
f(x)=\left\{\begin{array}{ll}{\frac{1}{b-a}} & {\text { if } a \leq x \leq b} \\ {0} & {\text { otherwise }}\end{array}\right.
$$

- 指数分布：在非负实数上有衰减的概率密度（其中：$\lambda >0$）。
$$
f(x)=\left\{\begin{array}{ll}{\lambda e^{-\lambda x}} & {\text { if } x \geq 0} \\ {0} & {\text { otherwise }}\end{array}\right.
$$

- 正态分布：又被称为高斯分布。
$$
f(x)=\frac{1}{\sqrt{2 \pi} \sigma} e^{-\frac{1}{2 \sigma^{2}}(x-\mu)^{2}}
$$


一些随机变量的概率密度函数和累积分布函数的形状如图2所示。

![](/images/wu/b958c16cfdce9e6bd2b810b10d71416e.png)

<center>图2：一些随机变量的概率密度函数(PDF)和累积分布函数(CDF)</center>
下表总结了这些分布的一些特性：

|                分布                |          概率密度函数(PDF)或者概率质量函数(**PMF**)          |        均值         |         方差          |
| :--------------------------------: | :----------------------------------------------------------: | :-----------------: | :-------------------: |
|     $Bernoulli(p)$(伯努利分布)     | $\left\{\begin{array}{ll}{p} & {\text { if } x=1} \\ {1-p} & {\text { if } x=0}\end{array}\right.$ |         $p$         |       $p(1-p)$        |
|    $Binomial(n,p)$(二项式分布)     | $\left(\begin{array}{l}{n} \\ {k}\end{array}\right) p^{k}(1-p)^{n-k}$  其中：$0 \leq k \leq n$ |        $np$         |         $npq$         |
|      $Geometric(p)$(几何分布)      |             $p(1-p)^{k-1}$  其中：$k=1,2,\cdots$             |    $\frac{1}{p}$    |  $\frac {1-p}{p^2}$   |
|    $Poisson(\lambda)$(泊松分布)    |    $e^{-\lambda} \lambda^{x} / x !$  其中：$k=1,2,\cdots$    |      $\lambda$      |       $\lambda$       |
|      $Uniform(a,b)$(均匀分布)      |              $\frac{1}{b-a}$ 存在$x \in (a,b)$               |   $\frac{a+b}{2}$   | $\frac{(b-a)^2}{12}$  |
| $Gaussian(\mu,\sigma^2)$(高斯分布) | $\frac{1}{\sqrt{2 \pi} \sigma} e^{-\frac{1}{2 \sigma^{2}}(x-\mu)^{2}}$ |        $\mu$        |      $\sigma^2$       |
|  $Exponential(\lambda)$(指数分布)  |        $\lambda e^{-\lambda x}$   $x\geq0,\lambda>0$         | $\frac{1}{\lambda}$ | $\frac{1}{\lambda^2}$ |
