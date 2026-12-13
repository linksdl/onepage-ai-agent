+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "编程作业7 K均值与PCA"
skill_id = "wu-ex7"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "吴恩达机器学习编程作业：编程作业7 K均值与PCA，含完整源码与执行输出。"
math = true
+++

# 编程作业7 K均值与PCA

# 机器学习练习 7 - K-means 和PCA（主成分分析）

本章代码涵盖了基于Python的解决方案，用于Coursera机器学习课程的第六个编程练习。 请参考[练习文本](ex7.pdf)了解详细的说明和公式。

代码修改并注释：黄海广，haiguang2000@qq.com

在本练习中，我们将实现K-means聚类，并使用它来压缩图像。 我们将从一个简单的2D数据集开始，以了解K-means是如何工作的，然后我们将其应用于图像压缩。 我们还将对主成分分析进行实验，并了解如何使用它来找到面部图像的低维表示。

## K-means 聚类

我们将实施和应用K-means到一个简单的二维数据集，以获得一些直观的工作原理。 K-means是一个迭代的，无监督的聚类算法，将类似的实例组合成簇。 该算法通过猜测每个簇的初始聚类中心开始，然后重复将实例分配给最近的簇，并重新计算该簇的聚类中心。 我们要实现的第一部分是找到数据中每个实例最接近的聚类中心的函数。

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from scipy.io import loadmat
```

```python
def find_closest_centroids(X, centroids):
    m = X.shape[0]
    k = centroids.shape[0]
    idx = np.zeros(m)
    
    for i in range(m):
        min_dist = 1000000
        for j in range(k):
            dist = np.sum((X[i,:] - centroids[j,:]) ** 2)
            if dist < min_dist:
                min_dist = dist
                idx[i] = j
    
    return idx
```

让我们来测试这个函数，以确保它的工作正常。 我们将使用练习中提供的测试用例。

```python
data = loadmat('data/ex7data2.mat')
X = data['X']
initial_centroids = initial_centroids = np.array([[3, 3], [6, 2], [8, 5]])

idx = find_closest_centroids(X, initial_centroids)
idx[0:3]
```

> 输出：
> array([ 0.,  2.,  1.])

输出与文本中的预期值匹配（记住我们的数组是从零开始索引的，而不是从一开始索引的，所以值比练习中的值低一个）。 接下来，我们需要一个函数来计算簇的聚类中心。 聚类中心只是当前分配给簇的所有样本的平均值。

```python
data2 = pd.DataFrame(data.get('X'), columns=['X1', 'X2'])
data2.head()
```

> 输出：
>          X1        X2 0  1.842080  4.607572 1  5.658583  4.799964 2  6.352579  3.290854 3  2.904017  4.612204 4  3.231979  4.939894

```python
sb.set(context="notebook", style="white")
sb.lmplot('X1', 'X2', data=data2, fit_reg=False)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xd608400>

```python
def compute_centroids(X, idx, k):
    m, n = X.shape
    centroids = np.zeros((k, n))
    
    for i in range(k):
        indices = np.where(idx == i)
        centroids[i,:] = (np.sum(X[indices,:], axis=1) / len(indices[0])).ravel()
    
    return centroids
```

```python
compute_centroids(X, idx, 3)
```

> 输出：
> array([[ 2.42830111,  3.15792418],        [ 5.81350331,  2.63365645],        [ 7.11938687,  3.6166844 ]])

此输出也符合练习中的预期值。 
下一部分涉及实际运行该算法的一些迭代次数和可视化结果。 
这个步骤是由于并不复杂，我将从头开始构建它。 为了运行算法，我们只需要在将样本分配给最近的簇并重新计算簇的聚类中心。

```python
def run_k_means(X, initial_centroids, max_iters):
    m, n = X.shape
    k = initial_centroids.shape[0]
    idx = np.zeros(m)
    centroids = initial_centroids
    
    for i in range(max_iters):
        idx = find_closest_centroids(X, centroids)
        centroids = compute_centroids(X, idx, k)
    
    return idx, centroids
```

```python
idx, centroids = run_k_means(X, initial_centroids, 10)
```

```python
cluster1 = X[np.where(idx == 0)[0],:]
cluster2 = X[np.where(idx == 1)[0],:]
cluster3 = X[np.where(idx == 2)[0],:]

fig, ax = plt.subplots(figsize=(12,8))
ax.scatter(cluster1[:,0], cluster1[:,1], s=30, color='r', label='Cluster 1')
ax.scatter(cluster2[:,0], cluster2[:,1], s=30, color='g', label='Cluster 2')
ax.scatter(cluster3[:,0], cluster3[:,1], s=30, color='b', label='Cluster 3')
ax.legend()
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0x4d92080>

我们跳过的一个步骤是初始化聚类中心的过程。 这可以影响算法的收敛。 我们的任务是创建一个选择随机样本并将其用作初始聚类中心的函数。

```python
def init_centroids(X, k):
    m, n = X.shape
    centroids = np.zeros((k, n))
    idx = np.random.randint(0, m, k)
    
    for i in range(k):
        centroids[i,:] = X[idx[i],:]
    
    return centroids
```

```python
init_centroids(X, 3)
```

> 输出：
> array([[ 6.03762833,  2.68303512],        [ 1.96547974,  1.2173076 ],        [ 3.16109021,  1.29422893]])

我们的下一个任务是将K-means应用于图像压缩。 从下面的演示可以看到，我们可以使用聚类来找到最具代表性的少数颜色，并使用聚类分配将原始的24位颜色映射到较低维的颜色空间。 

下面是我们要压缩的图像。

```python
from IPython.display import Image
Image(filename='data/bird_small.png')
```

> 输出：
> <IPython.core.display.Image object>

The raw pixel data has been pre-loaded for us so let's pull it in.

```python
image_data = loadmat('data/bird_small.mat')
image_data
```

> 输出：
> {'A': array([[[219, 180, 103],          [230, 185, 116],          [226, 186, 110],          ...,           [ 14,  15,  13],          [ 13,  15,  12],          [ 12,  14,  12]],           [[230, 193, 119],          [224, 192, 120],          [226, 192, 124],          ...,           [ 16,  16,  13],          [ 14,  15,  10],          [ 11,  14,   9]],           [[228, 191, 123],          [228, 191, 121],          [220, 185, 118],          ...,           [ 14,  16,  13],          [ 13,  13,  11],          [ 11,  15,  10]],           ...,          [[ 15,  18,  16],          [ 18,  21,  18],          [ 18,  19,  16],          ...,           [ 81,  45,  45],          [ 70,  43,  35],          [ 72,  51,  43]],           [[ 16,  17,  17],          [ 17,  18,  19],          [ 20,  19,  20],          ...,           [ 80,  38,  40],          [ 68,  39,  40],          [ 59,  43,  42]],           [[ 15,  19,  19],          [ 20,  20,  18],          [ 18,  19,  17],          ...,           [ 65,  43,  39],          [ 58,  37,  38],          [ 52,  39,  34]]], dtype=uint8),  '__globals__': [],  '__header__': b'MATLAB 5.0 MAT-file, Platform: GLNXA64, Created on: Tue Jun  5 04:06:24 2012',  '__version__': '1.0'}

```python
A = image_data['A']
A.shape
```

> 输出：
> (128, 128, 3)

现在我们需要对数据应用一些预处理，并将其提供给K-means算法。

```python
# normalize value ranges
A = A / 255.

# reshape the array
X = np.reshape(A, (A.shape[0] * A.shape[1], A.shape[2]))
X.shape
```

> 输出：
> (16384, 3)

```python
# randomly initialize the centroids
initial_centroids = init_centroids(X, 16)

# run the algorithm
idx, centroids = run_k_means(X, initial_centroids, 10)

# get the closest centroids one last time
idx = find_closest_centroids(X, centroids)

# map each pixel to the centroid value
X_recovered = centroids[idx.astype(int),:]
X_recovered.shape
```

> 输出：
> (16384, 3)

```python
# reshape to the original dimensions
X_recovered = np.reshape(X_recovered, (A.shape[0], A.shape[1], A.shape[2]))
X_recovered.shape
```

> 输出：
> (128, 128, 3)

```python
plt.imshow(X_recovered)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xaef5be0>

您可以看到我们对图像进行了压缩，但图像的主要特征仍然存在。 这就是K-means。 下面我们来用scikit-learn来实现K-means。

```python
from skimage import io

# cast to float, you need to do this otherwise the color would be weird after clustring
pic = io.imread('data/bird_small.png') / 255.
io.imshow(pic)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xaf1f630>

```python
pic.shape
```

> 输出：
> (128, 128, 3)

```python
# serialize data
data = pic.reshape(128*128, 3)
```

```python
data.shape
```

> 输出：
> (16384, 3)

```python
from sklearn.cluster import KMeans#导入kmeans库

model = KMeans(n_clusters=16, n_init=100, n_jobs=-1)
```

```python
model.fit(data)
```

> 输出：
> KMeans(algorithm='auto', copy_x=True, init='k-means++', max_iter=300,     n_clusters=16, n_init=100, n_jobs=-1, precompute_distances='auto',     random_state=None, tol=0.0001, verbose=0)

```python
centroids = model.cluster_centers_
print(centroids.shape)

C = model.predict(data)
print(C.shape)
```

> 输出：
> (16, 3) (16384,)

```python
centroids[C].shape
```

> 输出：
> (16384, 3)

```python
compressed_pic = centroids[C].reshape((128,128,3))
```

```python
fig, ax = plt.subplots(1, 2)
ax[0].imshow(pic)
ax[1].imshow(compressed_pic)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xaabdc50>

## Principal component analysis（主成分分析）

PCA是在数据集中找到“主成分”或最大方差方向的线性变换。 它可以用于降维。 在本练习中，我们首先负责实现PCA并将其应用于一个简单的二维数据集，以了解它是如何工作的。 我们从加载和可视化数据集开始。

```python
data = loadmat('data/ex7data1.mat')
data
```

> 输出：
> {'X': array([[ 3.38156267,  3.38911268],         [ 4.52787538,  5.8541781 ],         [ 2.65568187,  4.41199472],         [ 2.76523467,  3.71541365],         [ 2.84656011,  4.17550645],         [ 3.89067196,  6.48838087],         [ 3.47580524,  3.63284876],         [ 5.91129845,  6.68076853],         [ 3.92889397,  5.09844661],         [ 4.56183537,  5.62329929],         [ 4.57407171,  5.39765069],         [ 4.37173356,  5.46116549],         [ 4.19169388,  4.95469359],         [ 5.24408518,  4.66148767],         [ 2.8358402 ,  3.76801716],         [ 5.63526969,  6.31211438],         [ 4.68632968,  5.6652411 ],         [ 2.85051337,  4.62645627],         [ 5.1101573 ,  7.36319662],         [ 5.18256377,  4.64650909],         [ 5.70732809,  6.68103995],         [ 3.57968458,  4.80278074],         [ 5.63937773,  6.12043594],         [ 4.26346851,  4.68942896],         [ 2.53651693,  3.88449078],         [ 3.22382902,  4.94255585],         [ 4.92948801,  5.95501971],         [ 5.79295774,  5.10839305],         [ 2.81684824,  4.81895769],         [ 3.88882414,  5.10036564],         [ 3.34323419,  5.89301345],         [ 5.87973414,  5.52141664],         [ 3.10391912,  3.85710242],         [ 5.33150572,  4.68074235],         [ 3.37542687,  4.56537852],         [ 4.77667888,  6.25435039],         [ 2.6757463 ,  3.73096988],         [ 5.50027665,  5.67948113],         [ 1.79709714,  3.24753885],         [ 4.3225147 ,  5.11110472],         [ 4.42100445,  6.02563978],         [ 3.17929886,  4.43686032],         [ 3.03354125,  3.97879278],         [ 4.6093482 ,  5.879792  ],         [ 2.96378859,  3.30024835],         [ 3.97176248,  5.40773735],         [ 1.18023321,  2.87869409],         [ 1.91895045,  5.07107848],         [ 3.95524687,  4.5053271 ],         [ 5.11795499,  6.08507386]]),  '__globals__': [],  '__header__': b'MATLAB 5.0 MAT-file, Platform: PCWIN64, Created on: Mon Nov 14 22:41:44 2011',  '__version__': '1.0'}

```python
X = data['X']

fig, ax = plt.subplots(figsize=(12,8))
ax.scatter(X[:, 0], X[:, 1])
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xab959b0>

PCA的算法相当简单。 在确保数据被归一化之后，输出仅仅是原始数据的协方差矩阵的奇异值分解。

```python
def pca(X):
    # normalize the features
    X = (X - X.mean()) / X.std()
    
    # compute the covariance matrix
    X = np.matrix(X)
    cov = (X.T * X) / X.shape[0]
    
    # perform SVD
    U, S, V = np.linalg.svd(cov)
    
    return U, S, V
```

```python
U, S, V = pca(X)
U, S, V
```

> 输出：
> (matrix([[-0.01640988, -0.04222849, -0.0421747 , ...,  0.00078787,            0.00059301,  0.00069988],          [-0.01692408, -0.04109658, -0.04413594, ..., -0.0014743 ,           -0.00159743, -0.00183183],          [-0.01714767, -0.03963341, -0.04577663, ...,  0.00796443,            0.00053733,  0.00152458],          ...,           [-0.0085838 , -0.05826306,  0.04851035, ..., -0.00294466,            0.00394326,  0.00497121],          [-0.00680308, -0.06081527,  0.04664601, ...,  0.00038729,           -0.00186067, -0.00185365],          [-0.005765  , -0.06173977,  0.04483153, ...,  0.00228049,            0.00058499,  0.00071138]]),  array([  2.62189504e+02,   1.86275072e+02,   1.17780320e+02, ...,           1.76409446e-04,   1.66475262e-04,   1.60785895e-04]),  matrix([[-0.01640988, -0.01692408, -0.01714767, ..., -0.0085838 ,           -0.00680308, -0.005765  ],          [-0.04222849, -0.04109658, -0.03963341, ..., -0.05826306,           -0.06081527, -0.06173977],          [-0.0421747 , -0.04413594, -0.04577663, ...,  0.04851035,            0.04664601,  0.04483153],          ...,           [ 0.00078787, -0.0014743 ,  0.00796443, ..., -0.00294466,            0.00038729,  0.00228049],          [ 0.00059301, -0.00159743,  0.00053733, ...,  0.00394326,           -0.00186067,  0.00058499],          [ 0.00069988, -0.00183183,  0.00152458, ...,  0.00497121,           -0.00185365,  0.00071138]]))

现在我们有主成分（矩阵U），我们可以用这些来将原始数据投影到一个较低维的空间中。 对于这个任务，我们将实现一个计算投影并且仅选择顶部K个分量的函数，有效地减少了维数。

```python
def project_data(X, U, k):
    U_reduced = U[:,:k]
    return np.dot(X, U_reduced)
```

```python
Z = project_data(X, U, 1)
Z
```

> 输出：
> matrix([[  526.09608833],         [  304.5906028 ],         [ -389.99893833],         ...,          [  487.55926046],         [ 1358.99575656],         [  372.01599145]])

我们也可以通过反向转换步骤来恢复原始数据。

```python
def recover_data(Z, U, k):
    U_reduced = U[:,:k]
    return np.dot(Z, U_reduced.T)
```

```python
X_recovered = recover_data(Z, U, 1)
X_recovered
```

> 输出：
> matrix([[ -8.6331713 ,  -8.903694  ,  -9.02132266, ...,  -4.51590133,           -3.57907304,  -3.0329432 ],         [ -4.99829386,  -5.15491672,  -5.22301946, ...,  -2.6145435 ,           -2.07215381,  -1.75596439],         [  6.39983401,   6.6003745 ,   6.6875735 , ...,   3.3476712 ,            2.65319343,   2.24834333],         ...,          [ -8.00078675,  -8.25149351,  -8.36050581, ...,  -4.18510907,           -3.31690397,  -2.81077844],         [-22.30095114, -22.99975732, -23.30361218, ..., -11.66534191,           -9.24535495,  -7.83460861],         [ -6.10473609,  -6.29602961,  -6.37920784, ...,  -3.19330926,           -2.53085403,  -2.14467166]])

```python
fig, ax = plt.subplots(figsize=(12,8))
ax.scatter(list(X_recovered[:, 0]), list(X_recovered[:, 1]))
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0x6854438>

请注意，第一主成分的投影轴基本上是数据集中的对角线。 当我们将数据减少到一个维度时，我们失去了该对角线周围的变化，所以在我们的再现中，一切都沿着该对角线。

我们在此练习中的最后一个任务是将PCA应用于脸部图像。 通过使用相同的降维技术，我们可以使用比原始图像少得多的数据来捕获图像的“本质”。

```python
faces = loadmat('data/ex7faces.mat')
X = faces['X']
X.shape
```

> 输出：
> (5000, 1024)

```python
def plot_n_image(X, n):
    """ plot first n images
    n has to be a square number
    """
    pic_size = int(np.sqrt(X.shape[1]))
    grid_size = int(np.sqrt(n))

    first_n_images = X[:n, :]

    fig, ax_array = plt.subplots(nrows=grid_size, ncols=grid_size,
                                    sharey=True, sharex=True, figsize=(8, 8))

    for r in range(grid_size):
        for c in range(grid_size):
            ax_array[r, c].imshow(first_n_images[grid_size * r + c].reshape((pic_size, pic_size)))
            plt.xticks(np.array([]))
            plt.yticks(np.array([]))
```

练习代码包括一个将渲染数据集中的前100张脸的函数。 而不是尝试在这里重新生成，您可以在练习文本中查看他们的样子。 我们至少可以很容易地渲染一个图像。

```python
face = np.reshape(X[3,:], (32, 32))
```

```python
plt.imshow(face)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xae31b38>

看起来很糟糕。 这些只有32 x 32灰度的图像（它也是侧面渲染，但我们现在可以忽略）。 我们的下一步是在面数据集上运行PCA，并取得前100个主要特征。

```python
U, S, V = pca(X)
Z = project_data(X, U, 100)
```

现在我们可以尝试恢复原来的结构并再次渲染。

```python
X_recovered = recover_data(Z, U, 100)
face = np.reshape(X_recovered[3,:], (32, 32))
plt.imshow(face)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xc183be0>

请注意，我们失去了一些细节，尽管没有像您预期的维度数量减少10倍。

最后练习7.在最后的练习中，我们将实现异常检测算法，并使用协同过滤构建推荐系统。

```python

```
