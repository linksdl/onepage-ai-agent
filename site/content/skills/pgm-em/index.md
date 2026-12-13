+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "概率图模型与 EM"
skill_id = "pgm-em"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 16:08"
version = 2
description = "概率图模型与 EM 算法：贝叶斯网络/马尔可夫随机场、朴素贝叶斯文本分类、Ising 模型图像去噪与 ICM、GMM 高斯混合与 EM 迭代（含 random/KMeans 初始化）、Jensen 不等式与下界。以动手学机器学习概率图模型/EM 章节为主体，含公式、代码与面试追问链。"
math = true
+++

# 概率图模型与 EM 算法

> **等级**：进阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`pgm-em`

## 技能概述

概率图模型用**图**表达高维联合概率的结构：节点是随机变量、边是变量间的依赖，从而把指数级的联合分布分解成局部因子的乘积。两条主线：**有向图（贝叶斯网络）**用条件概率链式分解、**无向图（马尔可夫随机场）**用势函数/能量分解。当模型含隐变量、直接最大化似然困难时，**EM 算法**通过交替"估计隐变量后验（E 步）+ 最大化期望似然（M 步）"求解——GMM 是它最经典的例子。

```mermaid
flowchart TD
    A[概率图模型 PGM] --> B[有向: 贝叶斯网络<br/>联合=条件概率链式相乘]
    A --> C[无向: 马尔可夫随机场<br/>联合=势函数乘积/能量指数]
    B --> D[朴素贝叶斯<br/>分类: 后验∝先验×似然]
    C --> E[Ising 模型<br/>图像去噪: 能量最小化]
    F[含隐变量的模型] --> G[EM 算法]
    G --> H[E步: 用当前参数算隐变量后验]
    H --> I[M步: 最大化期望完全似然]
    I --> H
    G --> J[GMM 高斯混合<br/>KMeans 初始化/对数似然收敛]
```
## 一、贝叶斯网络（有向图）

联合分布按**链式法则**分解为各节点在其父节点条件下的概率之积：

$$P(x_1,\dots,x_d)=\prod_{i=1}^{d}P(x_i\mid \mathrm{pa}(x_i))$$

**朴素贝叶斯**是最简贝叶斯网络（类别 $y$ 为父节点，各特征条件独立）：

$$P(y\mid x_1,\dots,x_d)\propto P(y)\prod_i P(x_i\mid y)$$

- 文本分类：把词频当特征，用**多项式/伯努利**似然 + 拉普拉斯平滑（加 $\alpha$ 先验防零概率），取对数后验最大者——动手学机器学习第16章的新闻主题分类就是取 $\log P(y)+\sum_{v\in\text{词}}\log P(v\mid y)$。
- 条件独立假设强，但分类任务上常 surprisingly 好用。

## 二、马尔可夫随机场（无向图）

无向图上联合分布用**势函数**（ clique 上的非负函数）乘积表示，常写成能量形式 $P(x)=\frac{1}{Z}\exp(-E(x))$，$Z$ 为配分函数（归一化常数，常难算）。

**Ising 模型图像去噪**（第16章）：二值图像每个像素 $X_{ij}\in\{-1,+1\}$ 是节点，能量综合"数据项"（当前像素与观测像素 $Y_{ij}$ 一致）与"平滑项"（相邻像素同号）：

$$E(X)=-\beta\sum_{ij}X_{ij}Y_{ij}-\alpha\sum_{(i,j)\sim(i',j')}X_{ij}X_{i'j'}$$

- **ICM（迭代条件模式）**：固定其他像素，逐像素取使局部能量最小的取值（$+1$ 或 $-1$），反复迭代至收敛——坐标下降优化。
- 相关的采样推断还有 **Gibbs 采样**（按条件分布随机采样）。
- 无向图 vs 有向图：无向图能表达"相互依赖"的对称关系（如相邻像素），没有贝叶斯网络那种天然的因果方向。

## 三、EM 算法（第17章）

面对隐变量 $Z$ 的概率模型，直接最大化 $P(X\mid\theta)$ 困难（对数里面有求和）。EM 反复构造并最大化似然的**下界**：

- **E 步**：用当前参数 $\theta^{(t)}$ 计算隐变量后验 $Q_i(z)=P(z\mid x_i,\theta^{(t)})$；
- **M 步**：最大化期望完全数据对数似然 $\theta^{(t+1)}=\arg\max_\theta\sum_i\sum_z Q_i(z)\log P(x_i,z\mid\theta)$。

由 **Jensen 不等式**，每轮单调不减似然，收敛到局部最优。

### GMM（高斯混合模型）

假设数据由 $K$ 个高斯混合生成，每个样本属于哪个高斯是隐变量：

$$p(x)=\sum_{k=1}^{K}\phi_k\,\mathcal{N}(x\mid\mu_k,\Sigma_k)$$

EM 对 GMM 的迭代（第17章实现要点）：

- E 步：**responsibility**（样本 $i$ 属于簇 $k$ 的概率）$\gamma_{ik}=\frac{\phi_k\mathcal N(x_i|\mu_k,\Sigma_k)}{\sum_j\phi_j\mathcal N(x_i|\mu_j,\Sigma_j)}$，用 log-sum-exp 技巧保数值稳定；
- M 步：$N_k=\sum_i\gamma_{ik}$，$\phi_k=N_k/N$，$\mu_k=\frac{1}{N_k}\sum_i\gamma_{ik}x_i$，$\Sigma_k=\frac{1}{N_k}\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top$；
- **初始化**：`random` 或 **KMeans 初始化**（后者收敛更快更稳）；终止条件是对数似然变化小于阈值 $\epsilon$。
- GMM 给**软分配**（概率）且能拟合椭圆簇，比 KMeans 的硬分配、球形簇更灵活。

## 代码骨架：GMM 的 EM

```python
def em_gmm(X, K, eps=1e-4, max_iter=100, init='kmeans'):
    phi, mu, cov = init_params(X, K, init)          # 混合权重/均值/协方差
    prev_ll = -np.inf
    for _ in range(max_iter):
        # E步: 计算 responsibility (log-sum-exp 稳定)
        log_prob = np.stack([np.log(phi[k]) + log_gaussian(X, mu[k], cov[k])
                             for k in range(K)], axis=1)         # (N,K)
        log_norm = logsumexp(log_prob, axis=1, keepdims=True)
        gamma = np.exp(log_prob - log_norm)                       # (N,K)
        # M步: 更新参数
        Nk = gamma.sum(axis=0)
        phi = Nk / len(X)
        mu = (gamma.T @ X) / Nk[:, None]
        for k in range(K):
            d = X - mu[k]
            cov[k] = (gamma[:, k][:, None] * d).T @ d / Nk[k]
        ll = log_norm.sum()                                       # 对数似然
        if ll - prev_ll < eps:
            break
        prev_ll = ll
    return phi, mu, cov, gamma
```
## 面试追问链

1. **Q：概率图模型为什么有用？** → 用图结构把高维联合分布分解为局部因子乘积，把指数级复杂度降到可控，便于建模依赖与推断。
2. **Q：贝叶斯网络 vs 马尔可夫随机场？** → 前者有向、链式条件概率分解、可表达因果；后者无向、势函数/能量分解、适合对称依赖（如相邻像素），但配分函数难算。
3. **Q：朴素贝叶斯"朴素"在哪？** → 假设给定类别后各特征条件独立，把 $P(x_1..x_d|y)$ 拆成 $\prod P(x_i|y)$；假设强但分类常有效。
4. **Q：EM 为什么保证似然单调上升？** → 由 Jensen 不等式，E 步构造的 Q 函数是似然的下界且在旧参数处取等，M 步最大化下界，故每轮似然不减。
5. **Q：GMM 为什么比 KMeans 强？** → 软分配（概率而非硬归属）、能拟合椭圆簇（协方差）、概率建模可采样；代价是参数多、需初始化。
6. **Q：GMM 为什么常用 KMeans 初始化？** → EM 对初值敏感、易陷局部最优；KMeans 先给一个不错的簇中心，EM 收敛更快更稳。
7. **Q：ICM 和 Gibbs 采样区别？** → ICM 是坐标下降、确定性地取能量最小；Gibbs 是按条件分布随机采样，能跳出局部但更慢。
## 公开资源

- [动手学机器学习（在线章节）](https://github.com/cnmlcn/handbook-ML)
- [EM 算法详解（科普中国/机器之心）](https://www.cs.cmu.edu/~awm/papers/em-tutorial.pdf)
- [Sutton & GMM/EM 推导](https://www.nature.com/articles/s42256-020-00268-1)
## 关联技能点

→ `naive-bayes`、`ml-cluster`、`hmm`、`math-prob`、`rec-system`
