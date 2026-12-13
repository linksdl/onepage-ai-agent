+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "概率与统计"
skill_id = "math-prob"
level = "入门"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "深度学习所需的概率与统计：概率公理、随机变量与分布、联合/条件概率、贝叶斯定理、期望方差协方差、常见分布族、MLE 与 MAP（及与正则化的关系）、中心极限定理。以动手学深度学习概率一节为主体，联网补 MLE/MAP/CLT，含公式、图、代码与面试追问链。"
math = true
+++

# 概率与统计

> **等级**：入门 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-prob`

## 技能概述

概率论是"用数学描述不确定性"的语言，也是深度学习的另一半地基：损失函数来自极大似然、softmax 输出被解释为概率分布、Dropout 与权重衰减能从贝叶斯角度解释、生成模型直接建模数据分布。本篇顺着动手学深度学习的概率一节，从概率公理搭到随机变量、条件概率与贝叶斯，再到期望方差、常见分布，最后补上统计推断的核心工具 MLE/MAP 与中心极限定理。

一句话串起主线：**公理定义概率 → 随机变量把结果数值化 → 联合/条件概率处理多变量 → 贝叶斯用证据更新信念 → 期望方差概括分布 → MLE/MAP 用数据估计分布参数**。

```mermaid
flowchart TD
    A[概率公理<br/>非负/归一/可加] --> B[随机变量<br/>离散·连续]
    B --> C[分布<br/>PMF/PDF/CDF]
    C --> D[联合概率]
    D --> E[条件概率 P A|B]
    E --> F[贝叶斯定理<br/>后验∝似然×先验]
    C --> G[期望/方差/协方差]
    G --> H[常见分布族<br/>伯努利/二项/高斯/指数]
    H --> I[MLE 极大似然<br/>等价于最小化交叉熵]
    F --> J[MAP 极大后验<br/>等价于加正则]
    I --> J
    G --> K[中心极限定理<br/>和趋近高斯]
```

## 概率公理与随机变量

**样本空间** $\mathcal{S}$ 是随机实验所有结果的集合（如骰子的 $\{1,\dots,6\}$），**事件**是样本空间的子集。概率 $P$ 满足科尔莫戈罗夫三公理：

1. 非负性：$P(\mathcal{A})\ge 0$；
2. 归一性：$P(\mathcal{S})=1$；
3. 可加性：互斥事件的可数并，概率等于概率之和。

**随机变量** $X$ 把随机结果映射成数值。离散随机变量（骰子点数）用**概率质量函数** PMF 描述 $P(X=a)$；连续随机变量（身高）用**概率密度函数** PDF 描述——某一点的概率为 0，只有区间上的积分才有意义，密度值本身可以大于 1。

## 联合、条件概率与贝叶斯

**联合概率** $P(A,B)$ 是 A、B 同时发生的概率；**条件概率** $P(A\mid B)=\dfrac{P(A,B)}{P(B)}$ 是在 B 已发生前提下 A 的概率；**边际化** $P(A)=\sum_B P(A,B)$ 把无关变量求和消去；**独立**指 $P(A,B)=P(A)P(B)$。

**贝叶斯定理**由条件概率对称推导，是"用新证据更新信念"的核心公式：

$$P(A\mid B)=\frac{P(B\mid A)\,P(A)}{P(B)}$$

四项有固定名字：$P(A)$ **先验**（看到证据前的信念）、$P(B\mid A)$ **似然**、$P(A\mid B)$ **后验**（更新后的信念）、$P(B)$ 证据（归一化常数）。一句话记：**后验 ∝ 似然 × 先验**。

经典反直觉例子：某病发病率 1%，检测真阳性率 95%、假阳性率 5%，检测呈阳性时真实患病概率并不是 95%，而是 $\frac{0.95\times0.01}{0.95\times0.01+0.05\times0.99}\approx16\%$——低发病率（强先验）大幅拉低了后验。这是理解"准确率陷阱"的关键。

## 期望、方差与协方差

**期望**是加权平均 $E[X]=\sum_x xP(x)$（离散）或 $\int xp(x)dx$（连续）；**方差** $\mathrm{Var}(X)=E[(X-E[X])^2]$ 度量离散程度，标准差是其平方根；**协方差** $\mathrm{Cov}(X,Y)=E[(X-E[X])(Y-E[Y])]$ 度量线性相关，标准化后是相关系数 $\rho=\frac{\mathrm{Cov}(X,Y)}{\sigma_X\sigma_Y}\in[-1,1]$。

期望与方差有线性性：$E[aX+b]=aE[X]+b$，$\mathrm{Var}(aX+b)=a^2\mathrm{Var}(X)$。协方差矩阵 $\Sigma_{ij}=\mathrm{Cov}(X_i,X_j)$ 刻画多维数据的相关结构，是 PCA、高斯分布、BatchNorm 的共同语言——**BatchNorm 本质就是把每批特征标准化到接近 $N(0,1)$ 以稳定训练**。

## 常见分布族

| 分布 | 记号 | 用途 |
| --- | --- | --- |
| 伯努利 | $\mathrm{Bern}(p)$ | 单次二值试验；二分类输出 |
| 二项 | $\mathrm{Bin}(n,p)$ | n 次独立伯努利的成功次数 |
| 类别 / 多项 | $\mathrm{Cat}(\mathbf{p})$ | 多分类；softmax 输出 |
| 均匀 | $U(a,b)$ | 区间等概率 |
| 高斯（正态） | $N(\mu,\sigma^2)$ | 深度学习最重要；初始化、噪声建模 |
| 指数 | $\mathrm{Exp}(\lambda)$ | 事件间隔；与 L1 正则先验相连 |

高斯密度 $p(x)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$。高斯有两条好用性质：仿射变换 $aX+b\sim N(a\mu+b,a^2\sigma^2)$、独立高斯之和仍是高斯（均值方差相加）——这解释了为什么大量独立小噪声叠加后近似高斯。

## MLE 与 MAP（联网补充）

**极大似然估计（MLE）** 选择让观测数据概率最大的参数：

$$\hat\theta_{\mathrm{MLE}}=\arg\max_\theta P(D\mid\theta)$$

对 i.i.d. 数据取对数把连乘变连加，最大化对数似然。**MLE 等价于最小化交叉熵**：对分类模型，最大化 $\sum_i\log p_\theta(y_i\mid x_i)$ 正是最小化交叉熵损失——这是"损失函数从哪来"的答案。

**极大后验估计（MAP）** 在似然上乘一个先验：

$$\hat\theta_{\mathrm{MAP}}=\arg\max_\theta P(D\mid\theta)P(\theta)=\arg\max_\theta\bigl[\log P(D\mid\theta)+\log P(\theta)\bigr]$$

**MAP 与正则化的对应关系**是面试高频点：先验取高斯 $\Rightarrow$ 加上 $\frac{\lambda}{2}\|\theta\|^2$ 的 **L2 正则**（权重衰减）；先验取拉普拉斯 $\Rightarrow$ 加上 $\lambda\|\theta\|_1$ 的 **L1 正则**（诱导稀疏）。所以"加正则"从贝叶斯看就是"引入先验"。

以抛硬币为例：MLE 得 $\hat\theta=\frac{\alpha_H}{\alpha_H+\alpha_T}$，样本少时会给出 0 或 1 这种极端值；MAP 配 Beta 先验（共轭先验）得 $\frac{\alpha_H+\beta_H-1}{\alpha_H+\beta_H+\alpha_T+\beta_T-1}$，相当于"虚拟多抛了几次"，把估计从极端拉回合理区间。**数据量趋于无穷时，先验被"遗忘"，MAP 趋近 MLE**。

## 中心极限定理（CLT）

大量**独立同分布**随机变量之和（或均值），无论原分布是什么，其分布都趋近高斯：

$$\frac{1}{n}\sum_{i=1}^n X_i \ \xrightarrow{\text{近似}}\ N\!\left(\mu,\frac{\sigma^2}{n}\right)$$

这解释了现实世界中高斯分布为何无处不在（测量误差、噪声），也是很多统计近似与假设检验成立的前提。注意前提是独立（或弱相关）、有限方差。

## 代码实践

```python
import numpy as np

# 贝叶斯：医疗诊断 P(病|阳)
p_dis, p_pos_given_dis, p_pos_given_healthy = 0.01, 0.95, 0.05
p_pos = p_pos_given_dis*p_dis + p_pos_given_healthy*(1-p_dis)
print(p_pos_given_dis*p_dis/p_pos)          # ≈0.161

# 期望/方差/协方差
x = np.random.randn(10000)
print(x.mean(), x.var())
data = np.random.multivariate_normal([0,0], [[1,0.8],[0.8,1]], 1000)
print(np.cov(data.T))                       # 协方差矩阵

# CLT：任意分布的样本均值趋近高斯
uniform_means = [np.random.uniform(-1,1,30).mean() for _ in range(10000)]
print(np.mean(uniform_means), np.var(uniform_means))   # ≈0, ≈(1/3)/30

# MLE：伯努利分布参数 p 的极大似然 = 样本均值
flips = np.random.binomial(1, 0.3, 1000)
print(flips.mean())                         # p 的 MLE
```

## 面试追问链

- **Q：贝叶斯定理三项是什么？** → 先验、似然、后验；后验 ∝ 似然 × 先验。
- **Q：为什么阳性检测不等于真患病？** → 基础率（先验）低时，假阳性数量会淹没真阳性，后验被拉低。
- **Q：MLE 和交叉熵什么关系？** → 最大化数据对数似然 ≡ 最小化负对数似然 ≡ 最小化交叉熵。
- **Q：MAP 与 L1/L2 正则关系？** → 高斯先验→L2，拉普拉斯先验→L1；正则就是引入先验。
- **Q：数据很多时 MAP 和 MLE 谁为主？** → 似然主导，先验被遗忘，二者趋同；数据少时先验（正则）更重要，防过拟合。
- **Q：为什么高斯分布这么常见？** → 中心极限定理：独立小噪声叠加趋近高斯。
- **Q：离散/连续随机变量有何不同？** → 离散用 PMF 直接给点概率；连续用 PDF，单点概率为 0，需区间积分。
- **Q：协方差为 0 是否独立？** → 不一定；协方差只衡量线性相关，0 只说明无线性关系，可能存在非线性依赖。

## 推荐学习资源

- [MIT OCW：概率论 6.041](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/)
- [动手学深度学习：概率（在线版）](https://zh.d2l.ai/chapter_preliminaries/probability.html)
- [3Blue1Brown：概率论](https://www.3blue1brown.com/topics/probability)
- [CMU 10-701 课件：MLE vs MAP](https://www.cs.cmu.edu/~aarti/Class/10701/slides/Lecture3.pdf)

## 关联技能点

→ `math-linear`、`math-opt`、`math-info`、`math-calc`
