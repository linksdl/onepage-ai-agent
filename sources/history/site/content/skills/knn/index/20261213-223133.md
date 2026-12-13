+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "K 近邻"
skill_id = "knn"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 3
description = "K 近邻：距离度量、K 值与投票权重、决策边界、维度灾难、索引加速与样本不平衡处理。"
math = false
+++

# K 近邻

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`knn`

## 技能概述

K 近邻（KNN）是一种“懒学习”方法：训练阶段只保存样本，推理时计算新样本与训练集的距离，取最近的 K 个邻居进行分类或回归。它无需显式训练、决策边界灵活，但推理成本随数据量增长，对尺度、距离度量和维度非常敏感。

主线是：**样本存储 → 距离度量 → 邻居选择 → 投票/平均 → 评估与加速**。

```mermaid
flowchart TD
    X[新样本] --> D[计算与训练样本距离]
    D --> S[选 K 个最近邻]
    S --> V{分类 or 回归?}
    V -->|分类| C[多数投票/加权投票]
    V -->|回归| R[均值/加权均值]
    C --> O[预测结果]
    R --> O
```

## 核心要素

### 距离度量

| 距离 | 公式直觉 | 适用场景 |
| --- | --- | --- |
| 欧氏距离 | 直线距离 | 连续特征且量纲一致 |
| 曼哈顿距离 | 坐标差绝对值之和 | 网格路径、稀疏特征 |
| 余弦距离 | 夹角相似度 | 文本向量、方向比长度重要 |
| 马氏距离 | 考虑协方差与相关性 | 特征相关、尺度不同 |
| 汉明距离 | 不同维度数量 | 分类/二值特征 |

KNN 必须先做特征缩放，否则大尺度特征会主导距离。

### K 的选择

- K 小：边界复杂、方差大、易受噪声影响；
- K 大：边界平滑、偏差大、可能欠拟合；
- 分类任务常用奇数 K 减少平票；
- 用交叉验证选择 K，而不是凭经验固定；
- 邻居数接近样本数时模型趋向全局多数类/均值。

### 投票权重

默认每个邻居一票，也可按距离加权：

`weight_i = 1 / (d_i + ε)`

距离越近影响越大。加权投票能缓解 K 较大时远邻噪声的问题，但对异常近邻也更敏感。

## 决策边界

KNN 的决策边界是局部的、非线性的：

- K=1 时边界碎片化，训练点附近区域几乎由该点决定；
- K 增大后边界更平滑；
- 类别分布不均时边界会向少数类偏移；
- 高维空间中距离集中，边界区分度下降。

可视化二维决策边界是理解 K 与权重影响最直接的方法。

## 维度灾难

高维下，任意两点距离趋于相似，“最近邻”不再显著近。表现：

- 距离排序不稳定；
- 需要指数级样本才能覆盖空间；
- KNN 效果随维度下降；
- 噪声维度会稀释有效距离信号。

处理：特征选择、PCA/降维、度量学习、领域专用嵌入，或改用更适合高维的模型。

## 工程加速

| 方法 | 思路 | 注意点 |
| --- | --- | --- |
| k-d tree | 低维空间划分 | 高维退化 |
| Ball tree | 球形层次划分 | 构建成本较高 |
| LSH | 哈希近似近邻 | 近似结果 |
| HNSW | 图结构近似搜索 | 内存较大 |
| 向量数据库 | 工程化索引与过滤 | 需关注召回率评测 |

精确 KNN 在小数据上简单可靠；大规模高维Retrieval 场景通常使用近似最近邻（ANN），并用 recall@k 评估索引质量。

## 样本不平衡与缺失值

- 类别不平衡时，多数类容易主导投票；可用距离加权、类别权重或重采样（见 `imbalanced`）。
- 缺失值需要明确填补策略，否则距离计算不可靠。
- 异常点会显著影响小 K 结果，可用 K 较大或剔除异常。
- 回归任务中极端邻居会拉动均值，可考虑中位数或截尾均值。

## 工程要点

- 推理时复杂度约 O(N·D)，大数据场景必须建索引；
- 训练/推理使用相同特征缩放参数，避免泄漏；
- 保存训练样本与标签版本，确保预测可复现；
- 对高维语义向量使用余弦相似度和 ANN；
- 监控邻居距离分布，距离普遍很近或很远都提示数据问题；
- 与推荐/检索系统结合时，KNN 是基础召回手段之一。

## 面试追问链

1. **Q**：KNN 为什么叫懒学习？
   **A**：训练阶段不学习参数，只是存储样本；真正计算发生在推理时，因此训练快、推理慢，模型大小接近训练集。

2. **Q**：K 太大或太小分别有什么问题？
   **A**：K 太小方差大、对噪声敏感；K 太大偏差大、边界过于平滑。应通过交叉验证选择。

3. **Q**：为什么 KNN 需要特征缩放？
   **A**：距离由各维度共同决定，尺度大的特征会主导距离。标准化或归一化后，各特征贡献才更合理。

4. **Q**：什么是维度灾难？
   **A**：高维空间中样本稀疏、距离集中，最近邻与最远邻差距变小，KNN 的局部假设失效。需降维、特征选择或度量学习。

5. **Q**：大规模 KNN 如何加速？
   **A**：低维用 k-d tree/Ball tree，高维用 LSH/HNSW/向量索引等 ANN 方法，并在召回率、延迟和内存之间权衡。

<!-- course-full-migration:hands-on-ml:start -->
## 第3章 k 近邻算法

```python
import matplotlib.pyplot as plt
import numpy as np
import os

# 读入mnist数据集
m_x = np.loadtxt('mnist_x', delimiter=' ')
m_y = np.loadtxt('mnist_y')

# 数据集可视化
data = np.reshape(np.array(m_x[0], dtype=int), [28, 28])
plt.figure()
plt.imshow(data, cmap='gray')

# 将数据集分为训练集和测试集
ratio = 0.8
split = int(len(m_x) * ratio)
# 打乱数据
np.random.seed(0)
idx = np.random.permutation(np.arange(len(m_x)))
m_x = m_x[idx]
m_y = m_y[idx]
x_train, x_test = m_x[:split], m_x[split:]
y_train, y_test = m_y[:split], m_y[split:]
```

```python
def distance(a, b):
    return np.sqrt(np.sum(np.square(a - b)))
```

```python
class KNN:
    def __init__(self, k, label_num):
        self.k = k
        self.label_num = label_num # 类别的数量

    def fit(self, x_train, y_train):
        # 在类中保存训练数据
        self.x_train = x_train
        self.y_train = y_train

    def get_knn_indices(self, x):
        # 获取距离目标样本点最近的K个样本点的标签
        # 计算已知样本的距离
        dis = list(map(lambda a: distance(a, x), self.x_train)) 
        # 按距离从小到大排序，并得到对应的下标
        knn_indices = np.argsort(dis) 
        # 取最近的K个
        knn_indices = knn_indices[:self.k] 
        return knn_indices

    def get_label(self, x):
        # 对KNN方法的具体实现，观察K个近邻并使用np.argmax获取其中数量最多的类别
        knn_indices = self.get_knn_indices(x)
        # 类别计数
        label_statistic = np.zeros(shape=[self.label_num]) 
        for index in knn_indices:
            label = int(self.y_train[index])
            label_statistic[label] += 1
        # 返回数量最多的类别
        return np.argmax(label_statistic) 

    def predict(self, x_test): 
        # 预测样本 test_x 的类别
        predicted_test_labels = np.zeros(shape=[len(x_test)], dtype=int)
        for i, x in enumerate(x_test):
            predicted_test_labels[i] = self.get_label(x)
        return predicted_test_labels
```

```python
for k in range(1, 10):
    knn = KNN(k, label_num=10)
    knn.fit(x_train, y_train)
    predicted_labels = knn.predict(x_test)

    accuracy = np.mean(predicted_labels == y_test)
    print(f'K的取值为 {k}, 预测准确率为 {accuracy * 100:.1f}%')
```

```text
K的取值为 1, 预测准确率为 88.5%
K的取值为 2, 预测准确率为 88.0%
K的取值为 3, 预测准确率为 87.5%
K的取值为 4, 预测准确率为 87.5%
K的取值为 5, 预测准确率为 88.5%
K的取值为 6, 预测准确率为 88.5%
K的取值为 7, 预测准确率为 88.0%
K的取值为 8, 预测准确率为 87.0%
K的取值为 9, 预测准确率为 87.0%
```

```python
from sklearn.neighbors import KNeighborsClassifier # sklearn中的KNN分类器
from matplotlib.colors import ListedColormap

# 读入高斯数据集
data = np.loadtxt('gauss.csv', delimiter=',')
x_train = data[:, :2]
y_train = data[:, 2]
print('数据集大小：', len(x_train))

# 可视化
plt.figure()
plt.scatter(x_train[y_train == 0, 0], x_train[y_train == 0, 1], c='blue', marker='o')
plt.scatter(x_train[y_train == 1, 0], x_train[y_train == 1, 1], c='red', marker='x')
plt.xlabel('X axis')
plt.ylabel('Y axis')
plt.show()
```

```text
数据集大小： 200
```

```python
# 设置步长
step = 0.02 
# 设置网格边界
x_min, x_max = np.min(x_train[:, 0]) - 1, np.max(x_train[:, 0]) + 1 
y_min, y_max = np.min(x_train[:, 1]) - 1, np.max(x_train[:, 1]) + 1
# 构造网格
xx, yy = np.meshgrid(np.arange(x_min, x_max, step), np.arange(y_min, y_max, step))
grid_data = np.concatenate([xx.reshape(-1, 1), yy.reshape(-1, 1)], axis=1)
```

```python
fig = plt.figure(figsize=(16,4.5))
# K值，读者可以自行调整，观察分类结果的变化
ks = [1, 3, 10] 
cmap_light = ListedColormap(['royalblue', 'lightcoral'])

for i, k in enumerate(ks):
    # 定义KNN分类器
    knn = KNeighborsClassifier(n_neighbors=k) 
    knn.fit(x_train, y_train)
    z = knn.predict(grid_data)

    # 画出分类结果
    ax = fig.add_subplot(1, 3, i + 1)
    ax.pcolormesh(xx, yy, z.reshape(xx.shape), cmap=cmap_light, alpha=0.7)
    ax.scatter(x_train[y_train == 0, 0], x_train[y_train == 0, 1], c='blue', marker='o')
    ax.scatter(x_train[y_train == 1, 0], x_train[y_train == 1, 1], c='red', marker='x')

    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_title(f'K = {k}')
plt.show()
```

```python
!pip install scikit-image
from skimage import io # 图像输入输出
from skimage.color import rgb2lab, lab2rgb # 图像通道转换
from sklearn.neighbors import KNeighborsRegressor # KNN 回归器
import os

path = 'style_transfer'
```

```python
data_dir = os.path.join(path, 'vangogh')
fig = plt.figure(figsize=(16, 5))
for i, file in enumerate(np.sort(os.listdir(data_dir))[:3]):
    img = io.imread(os.path.join(data_dir, file))
    ax = fig.add_subplot(1, 3, i + 1)
    ax.imshow(img)
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_title(file)
plt.show()
```

```python
# block_size表示向外扩展的层数，扩展1层即3*3
block_size = 1 

def read_style_image(file_name, size=block_size):
    # 读入风格图像, 得到映射 X->Y
    # 其中X储存3*3像素格的灰度值，Y储存中心像素格的色彩值
    # 读取图像文件，设图像宽为W，高为H，得到W*H*3的RGB矩阵
    img = io.imread(file_name) 
    fig = plt.figure()
    plt.imshow(img)
    plt.xlabel('X axis')
    plt.ylabel('Y axis')
    plt.show()

    # 将RGB矩阵转换成LAB表示法的矩阵，大小仍然是W*H*3，三维分别是L、A、B
    img = rgb2lab(img) 
    # 取出图像的宽度和高度
    w, h = img.shape[:2] 
    
    X = []
    Y = []
    # 枚举全部可能的中心点
    for x in range(size, w - size): 
        for y in range(size, h - size):
            # 保存所有窗口
            X.append(img[x - size: x + size + 1, \
                y - size: y + size + 1, 0].flatten())
            # 保存窗口对应的色彩值a和b
            Y.append(img[x, y, 1:])
    return X, Y
```

```python
X, Y = read_style_image(os.path.join(path, 'style.jpg')) # 建立映射

# weights='distance'表示邻居的权重与其到样本的距离成反比
knn = KNeighborsRegressor(n_neighbors=4, weights='distance')
knn.fit(X, Y)
```

```text
KNeighborsRegressor(n_neighbors=4, weights='distance')
```

```python
def rebuild(img, size=block_size):
    # 打印内容图像
    fig = plt.figure()
    plt.imshow(img)
    plt.xlabel('X axis')
    plt.ylabel('Y axis')
    plt.show()
    
    # 将内容图像转为LAB表示
    img = rgb2lab(img) 
    w, h = img.shape[:2]
    
    # 初始化输出图像对应的矩阵
    photo = np.zeros([w, h, 3])
    # 枚举内容图像的中心点，保存所有窗口
    print('Constructing window...')
    X = []
    for x in range(size, w - size):
        for y in range(size, h - size):
            # 得到中心点对应的窗口
            window = img[x - size: x + size + 1, \
                y - size: y + size + 1, 0].flatten()
            X.append(window)
    X = np.array(X)

    # 用KNN回归器预测颜色
    print('Predicting...')
    pred_ab = knn.predict(X).reshape(w - 2 * size, h - 2 * size, -1)
    # 设置输出图像
    photo[:, :, 0] = img[:, :, 0]
    photo[size: w - size, size: h - size, 1:] = pred_ab
    
    # 由于最外面size层无法构造窗口，简单起见，我们直接把这些像素裁剪掉
    photo = photo[size: w - size, size: h - size, :]
    return photo
```

```python
content = io.imread(os.path.join(path, 'input.jpg'))
new_photo = rebuild(content)
# 为了展示图像，我们将其再转换为RGB表示
new_photo = lab2rgb(new_photo)

fig = plt.figure()
plt.imshow(new_photo)
plt.xlabel('X axis')
plt.ylabel('Y axis')
plt.show()
```

```text
Constructing window...
Predicting...
```

<!-- course-full-migration:hands-on-ml:end -->

## 推荐学习资源

- [Stanford CS229 机器学习](https://cs229.stanford.edu/)
- [scikit-learn KNN 文档](https://scikit-learn.org/stable/modules/neighbors.html)
- [HNSW 论文 (arXiv:1603.09320)](https://arxiv.org/abs/1603.09320)
- [Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)
- [Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)

## 关联技能点

→ `algo-search`、`geo-compute`、`imbalanced`、`eval-ml`、`rec-system`、`embodied-data`

