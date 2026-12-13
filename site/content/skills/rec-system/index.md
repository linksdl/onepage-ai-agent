+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "推荐系统"
skill_id = "rec-system"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 1
description = "推荐系统核心算法：协同过滤与矩阵分解（MF，含用户/物品偏置）、因子分解机（FM，二阶交叉的线性复杂度优化）、AutoRec（自编码器非线性协同过滤）、CTR 预估（点击率二分类）。以动手学深度学习推荐系统章节为主体，含公式推导、对比表、代码与面试追问链。"
math = true
+++

# 推荐系统

> **等级**：进阶 ｜ **子领域**：机器学习 ｜ **技能 ID**：`rec-system`

## 技能概述

推荐系统的核心任务是预测用户 $u$ 对物品 $i$ 的偏好（评分、点击、购买）。主流路线是**协同过滤**（Collaborative Filtering）——只用“用户-物品交互矩阵”，不依赖物品内容。本技能串起四个里程碑模型：从线性低秩的**矩阵分解 MF**，到统一建模任意特征交叉的**因子分解机 FM**，再到引入非线性表达能力的**AutoRec**，最后是工业界最常见的**CTR 预估**范式。

```mermaid
flowchart LR
    A[用户-物品交互矩阵 R] --> B[MF<br/>低秩分解 + 偏置]
    B --> C[FM<br/>任意特征二阶交叉]
    C --> D[AutoRec<br/>自编码器非线性]
    D --> E[CTR 预估<br/>点击率二分类]
    B --> F[Embedding<br/>用户/物品向量]
```

## 一、矩阵分解 MF

### 模型

MF 是协同过滤的经典算法（因 Netflix Prize 声名鹊起）。它把交互矩阵 $\mathbf{R}\in\mathbb{R}^{m\times n}$（$m$ 用户、$n$ 物品）分解为两个低秩矩阵：用户潜矩阵 $\mathbf{P}\in\mathbb{R}^{m\times k}$、物品潜矩阵 $\mathbf{Q}\in\mathbb{R}^{n\times k}$，其中 $k\ll m,n$。

最基础的预测是内积 $\hat{\mathbf{R}}=\mathbf{PQ}^\top$。但它无法建模“苛刻用户”和“热门物品”的系统性偏差，因此加入**用户偏置** $b_u$ 与**物品偏置** $b_i$：

$$
\hat{\mathbf{R}}_{ui} = \mathbf{p}_u\mathbf{q}_i^\top + b_u + b_i + \mu
$$

其中 $\mathbf{p}_u$ 衡量用户对各潜在特征的兴趣强度，$\mathbf{q}_i$ 衡量物品在各特征上的取值。

### 目标函数

在观测集合 $\mathcal{K}=\{(u,i)\mid \mathbf{R}_{ui}\text{ 已知}\}$ 上最小化平方误差，加 $L_2$ 正则防过拟合：

$$
\underset{\mathbf{P},\mathbf{Q},b}{\arg\min}\sum_{(u,i)\in\mathcal{K}}
\left\|\mathbf{R}_{ui}-\hat{\mathbf{R}}_{ui}\right\|^2
+\lambda\left(\|\mathbf{P}\|_F^2+\|\mathbf{Q}\|_F^2+b_u^2+b_i^2\right)
$$

用 SGD 或 Adam 优化。注意**只对已知评分计算损失**——这正是稀疏交互矩阵的关键：未知项不参与梯度。

```python
class MF(nn.Module):
    def __init__(self, num_users, num_items, k):
        self.P = nn.Embedding(num_users, k)   # 用户潜向量
        self.Q = nn.Embedding(num_items, k)   # 物品潜向量
        self.bu = nn.Embedding(num_users, 1)
        self.bi = nn.Embedding(num_items, 1)

    def forward(self, u, i):
        return (self.P(u) * self.Q(i)).sum(dim=-1) + self.bu(u).squeeze() + self.bi(i).squeeze()

# 损失只在观测到的 (u,i) 上计算
pred = model(users, items)
loss = F.mse_loss(pred, ratings) + lam * (model.P.weight.norm()**2 + model.Q.weight.norm()**2)
```

## 二、因子分解机 FM

### 为什么需要 FM

MF 只建模“用户×物品”一种交叉；现实中特征有用户年龄、时段、设备、物品类别等 $d$ 维，**任意两特征之间都可能有交叉**。FM（Rendle 2010）是线性回归与 MF 的推广，还能看成带多项式核的 SVM，但用因式分解把高维交叉的计算降到线性。

### 模型

二阶 FM 的预测：

$$
\hat{y}(\mathbf{x}) = w_0 + \sum_{i=1}^{d} w_i x_i
+ \sum_{i=1}^{d}\sum_{j=i+1}^{d}\langle \mathbf{v}_i,\mathbf{v}_j\rangle x_i x_j
$$

- 前两项是**线性回归**；
- 第三项用两个 $k$ 维隐向量 $\mathbf{v}_i,\mathbf{v}_j$ 的内积建模特征 $i,j$ 的交叉；
- 若特征 $i$ 是物品、$j$ 是用户，第三项恰好退化为 MF 的用户-物品内积——**MF 是 FM 的特例**。

### 线性复杂度的关键推导

直接算 $O(kd^2)$。利用对称性重组第三项，降到 $O(kd)$：

$$
\sum_{i<j}\langle \mathbf{v}_i,\mathbf{v}_j\rangle x_i x_j
= \frac{1}{2}\sum_{l=1}^{k}\left[
\left(\sum_{i=1}^{d} v_{i,l} x_i\right)^2
- \sum_{i=1}^{d} v_{i,l}^2 x_i^2
\right]
$$

对稀疏特征只有非零元素参与，整体复杂度与**非零特征数**线性相关——这是 FM 在广告/推荐高维稀疏场景被广泛采用的根本原因。

损失按任务选：回归用 MSE，分类用交叉熵，排序用 BPR（贝叶斯个性化排序）损失。

```python
def fm_second_order(x, v):
    # x: (batch, d), v: (batch, d, k) 特征嵌入
    summed = (v * x.unsqueeze(-1)).sum(dim=1)        # (batch, k)
    return 0.5 * (summed.pow(2) - (v.pow(2) * x.unsqueeze(-1)**2).sum(dim=1)).sum(dim=-1)

def fm(x, w0, w, v):
    linear = w0 + (x * w).sum(dim=-1)
    return linear + fm_second_order(x, v)
```

## 三、AutoRec（自编码器协同过滤）

MF 本质是线性模型，无法捕捉非线性偏好。AutoRec（Sedhain et al. 2015）把**自编码器**引入协同过滤：

- 输入是交互矩阵的一列 $\mathbf{R}_{*i}$（物品向量）或一行（用户向量），未知评分默认填 0；
- 网络 $h(\mathbf{R}_{*i})=f(\mathbf{W}\cdot g(\mathbf{V}\mathbf{R}_{*i}+\mu)+b)$；
- 目标不是学隐层表示，而是**在输出层重构完整的评分矩阵**，把输入中缺失的条目补齐。

$$
\underset{\mathbf{W},\mathbf{V},\mu,b}{\arg\min}\sum_{i=1}^{M}
\left\|\mathbf{R}_{*i}-h(\mathbf{R}_{*i})\right\|_{\mathcal{O}}^2
+\lambda\left(\|\mathbf{W}\|_F^2+\|\mathbf{V}\|_F^2\right)
$$

$\|\cdot\|_{\mathcal{O}}$ 表示**训练时只考虑已知评分**，只有与已知输入关联的权重才在反向传播中更新。分基于物品（item-based）和基于用户（user-based）两种变体。

## 四、CTR 预估

点击率（Click-Through Rate）是广告与推荐系统的核心指标，CTR 预估通常转化为**二分类**：给定用户/物品/上下文特征，预测是否被点击。

- 数据：如 Criteo 展示广告数据集，含 13 个连续字段 + 26 个类别字段（共 34 字段），标签 0/1 表示未点击/点击；
- 类别特征先做独热或嵌入，再送入模型；
- 模型演进：LR → FM（自动二阶交叉）→ DeepFM / DIN / DIEN（引入深度网络与注意力）。

## 模型对比

| 模型 | 核心思想 | 表达力 | 特征交叉 | 复杂度 |
|---|---|---|---|---|
| MF | 交互矩阵低秩分解 + 偏置 | 线性 | 仅用户×物品 | $O(k\|\mathcal{K}\|)$ |
| FM | 线性回归 + 隐向量二阶交叉 | 线性（可高阶） | 任意特征两两交叉 | $O(kd)$（稀疏线性） |
| AutoRec | 自编码器重构评分矩阵 | 非线性 | 隐式（神经网络） | 依赖网络规模 |
| CTR 预估 | 点击率二分类 | 取决于模型 | LR 无/FM 二阶/DNN 高阶 | 视模型而定 |

## 面试追问链

1. **MF 为什么要加用户偏置和物品偏置？** 不加会把“用户整体打分高/低”和“物品整体质量”错误地塞进潜向量内积，偏置项把这些全局趋势剥离，让潜向量专注刻画个性化偏好。
2. **MF 的损失函数为什么只对观测项求和？** 交互矩阵极度稀疏，未知项不代表评分为 0，而是“没有交互”；对全体 $m\times n$ 求损失会引入海量伪负样本。
3. **FM 相比 MF 的优势？如何把计算复杂度从 $O(kd^2)$ 降到 $O(kd)$？** FM 能建模任意特征交叉；通过 $\frac{1}{2}[(\sum v_{i,l}x_i)^2-\sum v_{i,l}^2x_i^2]$ 的重组消掉两两枚举，稀疏下只算非零特征。
4. **FM 为什么适合高维稀疏场景？** 隐向量共享——每个特征只学一个 $k$ 维向量，交叉通过内积隐式表达，参数量随特征数线性增长而非平方。
5. **MF 是 FM 的特例，怎么理解？** 当只保留“用户 ID”和“物品 ID”两个特征域，FM 的二阶交叉项就是 $\langle \mathbf{p}_u,\mathbf{q}_i\rangle$，即 MF 的内积。
6. **AutoRec 和 MF 的本质区别？** MF 是线性低秩分解；AutoRec 用神经网络的非线性激活逼近任意函数，表达力更强，但训练更复杂、可解释性弱。
7. **CTR 预估为什么是二分类？正负样本不平衡怎么处理？** 点击与否天然是 0/1；负样本远多于正样本，常用下采样、代价敏感损失、Focal Loss 等。

## 公开资源

- 动手学深度学习（Dive into Deep Learning）推荐系统章节：<https://d2l.ai/chapter_recommender-systems/index.html>
- Factorization Machines 原论文（Rendle 2010）：<https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf>
- Netflix Prize 技术报告：<https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf>
- DeepFM（华为，CTR 预估经典工作）：<https://arxiv.org/abs/1703.04247>

## 关联技能点

→ `embedding`（用户/物品向量表示）、`ml-linear`（FM 的线性回归基础）、`loss-func`（MSE/交叉熵/BPR）、`feat-eng`（CTR 特征处理）、`contrastive`（向量召回）
