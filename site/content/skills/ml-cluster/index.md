+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "聚类与降维"
skill_id = "ml-cluster"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 18:38"
version = 3
description = "聚类与降维：KMeans/KMeans++、DBSCAN、层次聚类、GMM，以及 PCA/t-SNE/UMAP 降维可视化，含原理、公式、对比表、代码与面试追问链。"
math = true
+++

# 聚类与降维

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`ml-cluster`

## 技能概述

聚类和降维是无监督学习的两大主干。聚类把无标签样本按相似度自动分组（KMeans/DBSCAN/层次/GMM）；降维把高维数据压到低维，用于去噪、可视化、缓解维度灾难（PCA 线性、t-SNE/UMAP 非线性）。它们常用于数据探查、用户分群、特征预处理和聚类后的人工标注。

主线：**聚类（怎么定义"相似"、怎么分组）→ 评估（无标签怎么衡量好坏）→ 降维（线性 PCA vs 非线性流形）**。

```mermaid
flowchart TD
    A[无标签数据] --> B{聚类}
    A --> C{降维}
    B --> B1[KMeans<br/>质心迭代 需定K 球形]
    B --> B2[DBSCAN<br/>密度连通 任意形状 自动K]
    B --> B3[层次聚类<br/>树状图 无需定K]
    B --> B4[GMM/EM<br/>软分配 概率生成]
    C --> C1[PCA<br/>线性 最大方差 可解释]
    C --> C2[t-SNE<br/>非线性 保局部 可视化]
    C --> C3[UMAP<br/>非线性 保局部+全局 更快]
```

## KMeans 与 KMeans++

KMeans 把数据分成 $K$ 个簇，目标是最小化簇内平方和（惯性 inertia）：
$$\arg\min_{\{S_k\}}\sum_{k=1}^K\sum_{\mathbf{x}\in S_k}\|\mathbf{x}-\boldsymbol\mu_k\|^2,\quad \boldsymbol\mu_k=\frac{1}{|S_k|}\sum_{\mathbf{x}\in S_k}\mathbf{x}$$
算法交替两步：① 把每个点分配到最近质心；② 用簇内均值更新质心，直到收敛。它是 EM 的一种特例，保证目标单调下降但只收敛到局部最优。**KMeans++** 改进初始质心选择——每个新质心按到已有质心距离的平方概率采样，让质心尽量分散，显著改善局部最优问题。缺点：需预设 $K$、对尺度敏感（必须标准化）、只适合凸/球形簇、对异常值敏感。

## DBSCAN 与层次聚类

**DBSCAN**（基于密度的聚类）用两个参数：$\varepsilon$（邻域半径）、`min_samples`（核心点所需最少邻居）。核心点密度连通形成簇，边界点归属某簇，噪声点被标为 -1。优点：**无需预设簇数、能发现任意形状簇、自动识别异常点**；缺点：对 $\varepsilon$ 敏感、密度不均的数据效果差。

**层次聚类**不做硬划分，而是自底向上（凝聚）或自顶向下（分裂）构建一棵聚类树（树状图 dendrogram），在任意高度"切一刀"得到不同粒度的簇，无需预设 $K$，但计算复杂度 $O(n^2)$ 以上。

**GMM + EM**：假设数据由多个高斯分布混合生成，用 EM 算法迭代估计每个高斯的均值/方差/权重，给每个样本输出属于各簇的**概率（软分配）**，比 KMeans 的硬分配更灵活，能拟合椭圆簇。EM 的框架也可套到其他生成模型：例如**无监督朴素贝叶斯聚类**把每个簇当成一个朴素贝叶斯模型（E 步按 Bayes 公式算样本归属各簇的概率、M 步重估先验和词概率），对文本这类高维离散数据比对角协方差的高斯更自然。

**文本聚类的特殊点**：文本先转成 TF-IDF 向量再聚类，且**必须做 L2 归一化**——不归一化时长文档向量模长更大，KMeans 会按"文档长度"而非"主题相似"聚类，直接失败。TF-IDF 维度极高时还可先用 PCA 降维（如降到 50 维）再跑 GMM，否则距离计算过慢。

| 方法 | 需预设K | 簇形状 | 抗噪 | 复杂度 | 适用 |
| --- | --- | --- | --- | --- | --- |
| KMeans | 是 | 球形 | 弱 | $O(nKd)$ | 大数据、簇近似圆形 |
| DBSCAN | 否 | 任意 | 强（识别噪声） | $O(n\log n)$ | 形状不规则、需找异常 |
| 层次 | 否 | 任意 | 中 | $O(n^2)$ | 小数据、需层次结构 |
| GMM | 是 | 椭圆 | 中 | $O(nKd^2)$ | 需软分配/概率 |

## PCA：线性降维

PCA（主成分分析）找一组正交方向，使数据投影后方差最大。做法：对中心化数据做 SVD 或协方差矩阵特征分解 $\mathbf{X}^\top\mathbf{X}=\mathbf{Q}\boldsymbol\Lambda\mathbf{Q}^\top$，取最大特征值对应的特征向量作为主成分，投影 $\mathbf{Z}=\mathbf{X}\mathbf{Q}_k$。保留的方差比例由累计解释方差 $\sum_{i\le k}\lambda_i/\sum_i\lambda_i$ 决定。**必须先标准化**（否则大量纲特征主导）。PCA 线性、可解释、可逆（近似重构），但只能捕捉线性结构。

## t-SNE 与 UMAP

**t-SNE** 把高维样本间距离转成条件概率（高斯核），在低维用 t 分布建模相似度，最小化两分布 KL 散度，擅长**保留局部结构**、可视化聚类效果惊艳。缺点：计算 $O(n^2)$、不保留全局距离、每次结果因随机种子不同、不能直接映射新样本。

**UMAP** 基于流形学习，同时保局部与更多全局结构，速度更快、可扩展到大数据、支持 transform 新样本，逐渐取代 t-SNE 成为可视化首选。二者都主要用于**可视化**，不适合当作通用特征降维（数值无物理含义）。

## 代码

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score

X, _ = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)          # 聚类/PCA 前必须标准化

km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(X)
print("轮廓系数:", silhouette_score(X, km.labels_))

db = DBSCAN(eps=0.5, min_samples=5).fit(X)     # -1 为噪声点
print("簇数:", len(set(db.labels_)) - (1 if -1 in db.labels_ else 0))

Z = PCA(n_components=2).fit_transform(X)       # 线性降到2维
# from umap import UMAP
# Z2 = UMAP(n_components=2).fit_transform(X)   # 非线性可视化
```

## 面试追问链

- **Q：KMeans 一定收敛到全局最优吗？** → 否，是局部最优；用 KMeans++ 初始化、多次 `n_init` 缓解。
- **Q：怎么选 K？** → 肘部法（惯性下降变缓处）、轮廓系数、领域知识。
- **Q：KMeans 为什么要标准化？** → 它是基于欧氏距离的，量纲大的特征会主导距离计算。
- **Q：DBSCAN 相比 KMeans 优势？** → 不需预设 K、能发现任意形状簇、自动识别噪声点。
- **Q：DBSCAN 对什么敏感？** → $\varepsilon$ 和 `min_samples`；数据密度差异大时效果差（可用 HDBSCAN）。
- **Q：PCA 的原理？** → 投影到方差最大的正交方向，等价于协方差矩阵特征分解/数据 SVD。
- **Q：PCA 为什么要中心化/标准化？** → 中心化消除均值影响，标准化消除量纲差异。
- **Q：t-SNE 和 PCA 区别？** → PCA 线性、保全局、可逆；t-SNE 非线性、保局部、主要用于可视化且结果随机。
- **Q：怎么评估聚类效果（无标签）？** → 轮廓系数、Calinski-Harabasz、Davies-Bouldin 等内部指标（见 `metrics`）。

<!-- course-full-migration:hands-on-ml:start -->
## 第14章 k 均值聚类

```python
import numpy as np
import matplotlib.pyplot as plt

dataset = np.loadtxt('kmeans_data.csv', delimiter=',')
print('数据集大小：', len(dataset))
```

```text
数据集大小： 80
```

```python
# 绘图函数
def show_cluster(dataset, cluster, centroids=None):  
    # dataset：数据
    # centroids：聚类中心点的坐标
    # cluster：每个样本所属聚类
    # 不同种类的颜色，用以区分划分的数据的类别
    colors = ['blue', 'red', 'green', 'purple']
    markers = ['o', '^', 's', 'd']
    # 画出所有样例
    K = len(np.unique(cluster))
    for i in range(K):
        plt.scatter(dataset[cluster == i, 0], dataset[cluster == i, 1], 
            color=colors[i], marker=markers[i])

    # 画出中心点
    if centroids is not None:
        plt.scatter(centroids[:, 0], centroids[:, 1], 
            color=colors[:K], marker='+', s=150)  
        
    plt.show()

# 初始时不区分类别
show_cluster(dataset, np.zeros(len(dataset), dtype=int))
```

```python
def random_init(dataset, K):
    # 随机选取是不重复的
    idx = np.random.choice(np.arange(len(dataset)), size=K, replace=False)
    return dataset[idx]
```

```python
def Kmeans(dataset, K, init_cent):
    # dataset：数据集
    # K：目标聚类数
    # init_cent：初始化中心点的函数
    centroids = init_cent(dataset, K)
    cluster = np.zeros(len(dataset), dtype=int)
    changed = True
    # 开始迭代
    itr = 0
    while changed:
        changed = False
        loss = 0
        for i, data in enumerate(dataset):
            # 寻找最近的中心点
            dis = np.sum((centroids - data) ** 2, axis=-1)
            k = np.argmin(dis)
            # 更新当前样本所属的聚类
            if cluster[i] != k:
                cluster[i] = k
                changed = True
            # 计算损失函数
            loss += np.sum((data - centroids[k]) ** 2)
        # 绘图
        print(f'Iteration {itr}, Loss {loss:.3f}')
        show_cluster(dataset, cluster, centroids)
        # 更新中心点
        for i in range(K):
            centroids[i] = np.mean(dataset[cluster == i], axis=0)
        itr += 1

    return centroids, cluster
```

```python
np.random.seed(0)
cent, cluster = Kmeans(dataset, 4, random_init)
```

```text
Iteration 0, Loss 711.336
```

```text
Iteration 1, Loss 409.495
```

```text
Iteration 2, Loss 395.264
```

```text
Iteration 3, Loss 346.068
```

```text
Iteration 4, Loss 294.244
```

```text
Iteration 5, Loss 178.808
```

```text
Iteration 6, Loss 151.090
```

```python
def kmeanspp_init(dataset, K):
    # 随机第一个中心点
    idx = np.random.choice(np.arange(len(dataset)))
    centroids = dataset[idx][None]
    for k in range(1, K):
        d = []
        # 计算每个点到当前中心点的距离
        for data in dataset:
            dis = np.sum((centroids - data) ** 2, axis=-1)
            # 取最短距离的平方
            d.append(np.min(dis) ** 2)
        # 归一化
        d = np.array(d)
        d /= np.sum(d)
        # 按概率选取下一个中心点
        cent_id = np.random.choice(np.arange(len(dataset)), p=d)
        cent = dataset[cent_id]
        centroids = np.concatenate([centroids, cent[None]], axis=0)

    return centroids
```

```python
cent, cluster = Kmeans(dataset, 4, kmeanspp_init)
```

```text
Iteration 0, Loss 373.939
```

```text
Iteration 1, Loss 158.147
```

```text
Iteration 2, Loss 151.273
```

## 第15章 主成分分析

```python
import numpy as np
import matplotlib.pyplot as plt

# 导入数据集
data = np.loadtxt('PCA_dataset.csv', delimiter=',')
print('数据集大小：', len(data))

# 可视化
plt.figure()
plt.scatter(data[:, 0], data[:, 1], color='blue', s=10)
plt.axis('square')
plt.ylim(-2, 8)
plt.grid()
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.show()
```

```text
数据集大小： 500
```

```python
def pca(X, k):
    d, m = X.shape
    if d < k:
        print('k应该小于特征数')
        return X, None

    # 中心化
    X = X - np.mean(X, axis=0)
    # 计算协方差矩阵
    cov = X.T @ X
    # 计算特征值和特征向量
    eig_values, eig_vectors = np.linalg.eig(cov)
    # 获取最大的k个特征值的下标
    idx = np.argsort(-eig_values)[:k]
    # 对应的特征向量
    W = eig_vectors[:, idx]
    # 降维
    X = X @ W
    return X, W
```

```python
X, W = pca(data, 2)
print('变换矩阵：\n', W)

# 绘图
plt.figure()
plt.scatter(X[:, 0], X[:, 1], color='blue', s=10)
plt.axis('square')
plt.ylim(-5, 5)
plt.grid()
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.show()
```

```text
变换矩阵：
 [[ 0.90322448 -0.42916843]
 [ 0.42916843  0.90322448]]
```

```python
from sklearn.decomposition import PCA

# 中心化
X = data - np.mean(data, axis=0)
pca_res = PCA(n_components=2).fit(X)
W = pca_res.components_.T
print ('sklearn计算的变换矩阵：\n', W)
X_pca = X @ W

# 绘图
plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], color='blue', s=10)
plt.axis('square')
plt.ylim(-5, 5)
plt.grid()
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.show()
```

```text
sklearn计算的变换矩阵：
 [[-0.90322448  0.42916843]
 [-0.42916843 -0.90322448]]
```

<!-- course-full-migration:hands-on-ml:end -->

## 推荐学习资源

- [scikit-learn：聚类方法](https://scikit-learn.org/stable/modules/clustering.html)
- [scikit-learn：降维](https://scikit-learn.org/stable/modules/decomposition.html)
- [UMAP 官方文档](https://umap-learn.readthedocs.io/)
- [Distill：t-SNE 可视化详解](https://distill.pub/2016/misread-tsne/)

## 关联技能点

→ `feat-eng`、`metrics`、`distribution-shift`、`anomaly-det`

