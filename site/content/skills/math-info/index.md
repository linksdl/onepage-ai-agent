+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "信息论"
skill_id = "math-info"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "熵、条件熵/互信息、交叉熵、KL 散度、Jensen 不等式、最大熵"
math = false
source = "sources/content/skills/math-info.md"
+++

# 信息论

> **等级**：基础 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-info`

## 技能概述

熵、条件熵/互信息、交叉熵、KL 散度、Jensen 不等式、最大熵

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/DeepLearning-master | 3 概率与信息论.pdf | PDF |
| PhyAI-shenlan/18-移动机器人运动规划新版 | 第三章作业讲评-Franklin同学.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/3 概率与信息论.pdf`（sha `714d02f784df`）· 第1页

概率与信息论
朱明超
Email: deityrayleigh@gmail.com
Github: github.com/MingchaoZhu/DeepLearning
1 概率
1.1 概率与随机变量
• 频率学派概率 (Frequentist Probability)：认为概率和事件发⽣的频率相关。
• 贝叶斯学派概率 (Bayesian Probability)：认为概率是对某件事发⽣的确定程度，可以理解成是确信的程度。
• 随机变量 (Random Variable)：⼀个可能随机取不同值的变量。例如：抛掷⼀枚硬币，出现正⾯或者反⾯的结果。
1.2 概率分布
1.2.1 概率质量函数
概率质量函数 (Probability Mass Function)：对于离散型变量，我们先定义⼀个随机变量，然后⽤ ~ 符号来说明它遵循的分布：x ∼ P (x) ，函
数 P 是随机变量 x 的 PMF。
例如, 考虑⼀个离散型 x 有 k 个不同的值，我们可以假设 x 是均匀分布的 (也就是将它的每个值视为等可能的)，通过将它的 PMF 设为：
P (x = xi) = 1 k (1)
对于所有的 i 都成⽴。
1.2.2 概率密度函数
当研究的对象是连续型时，我们可以引⼊同样的概念。如果⼀个函数 p 是概率密度函数 (Probability Density Function)：
• 分布满⾜⾮负性条件：∀x ∈ x, p (x) ≥ 0
• 分布满⾜归⼀化条件：
∫ ∞
−∞
p (x) dx = 1
例如在 (a, b) 上的均匀分布：
U (x; a, b) = 111ab(x) b−a
这⾥ 111ab(x) 表⽰在 (a, b) 内为 1，否则为 0。
1.2.3 累积分布函数
累积分布函数 (Cummulative Distribution Function) 表⽰对⼩于 x 的概率的积分：
CDF (x) =
∫ x
−∞
p(t) dt (2)
[21]: import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform
%matplotlib inline
[22]: # 生成样本
fig, ax = plt.subplots(1, 1)
r = uniform.rvs(loc=0, scale=1, size=1000)
ax.hist(r, density=True, histtype='stepfilled', alpha=0.5)
# 均匀分布 pdf
x = np.linspace(uniform.ppf(0.01), uniform.ppf(0.99), 100)
ax.plot(x, uniform.pdf(x), 'r-', lw=5, alpha=0.8, label='uniform pdf')
[22]: [<matplotlib.lines.Line2D at 0x118521b38>]
1

### 来源：`AI Basics/DeepLearning-master/3 概率与信息论.pdf`（sha `714d02f784df`）· 第2页

深度学习：概率与信息论 朱明超
1.3 条件概率与条件独立
边缘概率 (Marginal Probability)：如果我们知道了⼀组变量的联合概率分布，但想要了解其中⼀个⼦集的概率分布。这种定义在⼦集上的概率
分布被称为边缘概率分布。
∀x ∈ x, P (x = x) =
∑
y
P (x = x, y = y) (3)
条件概率 (Conditional Probability)：在很多情况下，我们感兴趣的是某个事件，在给定其他事件发⽣时出现的概率。这种概率叫做条件概率。
我们将给定 x = x，y = y 发⽣的条件概率记为 P (y = y | x = x)。这个条件概率可以通过下⾯的公式计算:
P (y = y | x = x) = P (y = y, x = x) P (x = x) (4)
条件概率的链式法则 (Chain Rule of Conditional Probability)：任何多维随机变量的联合概率分布，都可以分解成只有⼀个变量的条件概率
相乘的形式:
P (x1, ..., xn) = P (x1)
n∏
i=2
P (xi | x1, ..., xi−1) (5)
独立性 (Independence)：两个随机变量 x 和 y，如果它们的概率分布可以表⽰成两个因⼦的乘积形式，并且⼀个因⼦只包含 x 另⼀个因⼦只包含
y，我们就称这两个随机变量是相互独⽴的:
∀x ∈ x, y ∈ y, p(x = x, y = y) = p(x = x)p(y = y) (6)
条件独立性 (Conditional Independence)：如果关于 x 和 y 的条件概率分布对于 z 的每⼀个值都可以写成乘积的形式，那么这两个随机变量 x 和
y 在给定随机变量 z 时是条件独⽴的。
∀x ∈ x, y ∈ y, z ∈ z, p(x = x, y = y | z = z) = p(x = x | z = z)p(y = y | z = z) (7)
1.4 随机变量的度量
期望 (Expectation)：函数 f 关于概率分布 P (x) 或 p(x) 的期望表⽰为由概率分布产⽣ x，再计算 f 作⽤到 x 上后 f (x) 的平均值。对于离散型随
机变量，这可以通过求和得到：
Ex∼P [f (x)] =
∑
x
P(x)f (x) (8)
对于连续型随机变量可以通过求积分得到：
Ex∼p[f (x)] =
∫
P (x)f (x)dx (9)
另外，期望是线性的：
Ex[αf (x) + βg(x)] = αEx[f (x)] + βEx[f (x)] (10)
方差 (Variance)：衡量的是当我们对 x 依据它的概率分布进⾏采样时，随机变量 x 的函数值会呈现多⼤的差异，描述采样得到的函数值在期望上
下的波动程度：
Var (f (x)) = E[(f (x) − E[f (x)])2] (11)
将⽅差开平⽅即为标准差 (Standard Deviation)。
协方差 (Covariance)：⽤于衡量两组值之间的线性相关程度：
Cov (f (x), g(y)) = E[(f (x) − E[f (x)])(g(y) − E[g(y)])] (12)
注意，独⽴⽐零协⽅差要求更强，因为独立还排除了非线性的相关。
[23]: x = np.array([1,2,3,4,5,6,7,8,9])
y = np.array([9,8,7,6,5,4,3,2,1])
Mean = np.mean(x)
Var 

### 来源：`AI Basics/DeepLearning-master/3 概率与信息论.pdf`（sha `714d02f784df`）· 第3页

深度学习：概率与信息论 朱明超
Mean, Var, Var_unbias, Cov
[23]: (5.0, 6.666666666666667, 7.5, array([[ 7.5, -7.5],
[-7.5, 7.5]]))
1.5 常用概率分布
1.5.1 伯努利分布 (两点分布)
伯努利分布 (Bernoulli Distribution) 是单个二值随机变量的分布，随机变量只有两种可能。它由⼀个参数 ϕ ∈ [0, 1] 控制，ϕ 给出了随机变量等
于 1 的概率：
P (x = 1) = ϕ
P (x = 0) = 1 − ϕ
P (x = x) = ϕx(1 − ϕ)1−x
(13)
表⽰⼀次试验的结果要么成功要么失败。
[24]: def plot_distribution(X, axes=None):
""" 给定随机变量，绘制 PDF，PMF，CDF"""
if axes is None:
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
x_min, x_max = X.interval(0.99)
x = np.linspace(x_min, x_max, 1000)
if hasattr(X.dist, 'pdf'): # 判断有没有 pdf，即是不是连续分布
axes[0].plot(x, X.pdf(x), label="PDF")
axes[0].fill_between(x, X.pdf(x), alpha=0.5) # alpha 是透明度，alpha=0 表示 100% 透明，alpha=100 表示完全不透明
else: # 离散分布
x_int = np.unique(x.astype(int))
axes[0].bar(x_int, X.pmf(x_int), label="PMF") # pmf 和 pdf 是类似的
axes[1].plot(x, X.cdf(x), label="CDF")
for ax in axes:
ax.legend()
return axes
[25]: from scipy.stats import bernoulli
fig, axes = plt.subplots(1, 2, figsize=(10, 3)) # 画布
p = 0.3
X = bernoulli(p) # 伯努利分布
plot_distribution(X, axes=axes)
[25]: array([<matplotlib.axes._subplots.AxesSubplot object at 0x1187d3d30>,
<matplotlib.axes._subplots.AxesSubplot object at 0x11885ccf8>],
dtype=object)
[26]: # 产生成功的概率
possibility = 0.3
def trials(n_samples):
samples = np.random.binomial(n_samples, possibility) # 成功的次数
proba_zero = (n_samples-samples)/n_samples
proba_one = samples/n_samples
return [proba_zero, proba_one]
3

### 来源：`AI Basics/DeepLearning-master/3 概率与信息论.pdf`（sha `714d02f784df`）· 第4页

深度学习：概率与信息论 朱明超
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
# 一次试验， 伯努利分布
n_samples = 1
axes[0].bar([0, 1], trials(n_samples), label="Bernoulli")
# n 次试验， 二项分布
n_samples = 1000
axes[1].bar([0, 1], trials(n_samples), label="Binomial")
for ax in axes:
ax.legend()
1.5.2 范畴分布 (分类分布)
范畴分布 (Multinoulli Distribution) 是指在具有 k 个不同值的单个离散型随机变量上的分布:
p(x = x) =
∏
i
ϕxi i (14)
例如每次试验的结果就可以记为⼀个 k 维的向量，只有此次试验的结果对应的维度记为 1，其他记为 0。
[27]: def k_possibilities(k):
"""
随机产生一组 10 维概率向量
"""
res = np.random.rand(k)
_sum = sum(res)
for i, x in enumerate(res):
res[i] = x / _sum
return res
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
# 一次试验， 范畴分布
k, n_samples = 10, 1
samples = np.random.multinomial(n_samples, k_possibilities(k)) # 各维度“成功”的次数
axes[0].bar(range(len(samples)), samples/n_samples, label="Multinoulli")
# n 次试验， 多项分布
n_samples = 1000
samples = np.random.multinomial(n_samples, k_possibilities(k))
axes[1].bar(range(len(samples)), samples/n_samples, label="Multinomial")
for ax in axes:
ax.legend()
4

### 来源：`AI Basics/DeepLearning-master/3 概率与信息论.pdf`（sha `714d02f784df`）· 第5页

深度学习：概率与信息论 朱明超
1.5.3 高斯分布 (正态分布)
⾼斯分布 (Gaussian Distribution) 或正态分布 (Normal Distribution) 形式如下：
N (x; µ, σ2) =
√
1
2πσ2 exp
(
− 1 2σ2 (x − µ)2
)
(15)
有时也会⽤ β = 1 σ2 表⽰分布的精度 (precision)。中⼼极限定理 (Central Limit Theorem) 认为，⼤量的独⽴随机变量的和近似于⼀个正态分布，
因此可以认为噪声是属于正态分布的。
[28]: from scipy.stats import norm
fig, axes = plt.subplots(1, 2, figsize=(10, 3)) # 画布
mu, sigma = 0, 1
X = norm(mu, sigma) # 标准正态分布
plot_distribution(X, axes=axes)
[28]: array([<matplotlib.axes._subplots.AxesSubplot object at 0x118b76710>,
<matplotlib.axes._subplots.AxesSubplot object at 0x118c54978>],
dtype=object)
1.5.4 多元高斯分布 (多元正态分布)
多元正态分布 (Multivariate Normal Distribution) 形式如下：
N (x; µ, Σ) =
√
1
(2π)n det(Σ) exp
(
− 1 2 (x − µ)⊤Σ−1(x − µ) ) (16)
[29]: from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
x, y = np.mgrid[-1:1:.01, -1:1:.01]
pos = np.dstack((x, y))
fig = plt.figure(figsize=(4,4))
axes = fig.add_subplot(111)
mu = [0.5, -0.2] # 均值
sigma = [[2.0, 0.3], [0.3, 0.5]] # 协方差矩阵
X = multivariate_normal(mu, sigma)
axes.contourf(x, y, X.pdf(pos))
[29]: <matplotlib.contour.QuadContourSet at 0x118cd4438>
5

