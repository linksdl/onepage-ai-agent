+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "推荐系统"
skill_id = "rec-system"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:50"
version = 7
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

<!-- course-full-migration:hands-on-ml:start -->
## 第7章 双线性模型

```python
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm # 进度条工具

data = np.loadtxt('movielens_100k.csv', delimiter=',', dtype=int)
print('数据集大小：', len(data))
# 用户和电影都是从1开始编号的，我们将其转化为从0开始
data[:, :2] = data[:, :2] - 1

# 计算用户和电影数量
users = set()
items = set()
for i, j, k in data:
    users.add(i)
    items.add(j)
user_num = len(users)
item_num = len(items)
print(f'用户数：{user_num}，电影数：{item_num}')

# 设置随机种子，划分训练集与测试集
np.random.seed(0)

ratio = 0.8
split = int(len(data) * ratio)
np.random.shuffle(data)
train = data[:split]
test = data[split:]

# 统计训练集中每个用户和电影出现的数量，作为正则化的权重
user_cnt = np.bincount(train[:, 0], minlength=user_num)
item_cnt = np.bincount(train[:, 1], minlength=item_num)
print(user_cnt[:10])
print(item_cnt[:10])

# 用户和电影的编号要作为下标，必须保存为整数
user_train, user_test = train[:, 0], test[:, 0]
item_train, item_test = train[:, 1], test[:, 1]
y_train, y_test = train[:, 2], test[:, 2]
```

```text
数据集大小： 100000
用户数：943，电影数：1682
[215  47  42  19 139 170 320  47  18 156]
[371 109  70 172  70  21 308 158 240  68]
```

```python
class MF:
    
    def __init__(self, N, M, d):
        # N是用户数量，M是电影数量，d是特征维度
        # 定义模型参数
        self.user_params = np.ones((N, d))
        self.item_params = np.ones((M, d))
        
    def pred(self, user_id, item_id):
        # 预测用户user_id对电影item_id的打分
        # 获得用户偏好和电影特征
        user_param = self.user_params[user_id]
        item_param = self.item_params[item_id]
        # 返回预测的评分
        rating_pred = np.sum(user_param * item_param, axis=1)
        return rating_pred
    
    def update(self, user_grad, item_grad, lr):
        # 根据参数的梯度更新参数
        self.user_params -= lr * user_grad
        self.item_params -= lr * item_grad
```

```python
def train(model, learning_rate, lbd, max_training_step, batch_size):
    train_losses = []
    test_losses = []
    batch_num = int(np.ceil(len(user_train) / batch_size))
    with tqdm(range(max_training_step * batch_num)) as pbar:
        for epoch in range(max_training_step):
            # 随机梯度下降
            train_rmse = 0
            for i in range(batch_num):
                # 获取当前批量
                st = i * batch_size
                ed = min(len(user_train), st + batch_size)
                user_batch = user_train[st: ed]
                item_batch = item_train[st: ed]
                y_batch = y_train[st: ed]
                # 计算模型预测
                y_pred = model.pred(user_batch, item_batch)
                # 计算梯度
                P = model.user_params
                Q = model.item_params
                errs = y_batch - y_pred
                P_grad = np.zeros_like(P)
                Q_grad = np.zeros_like(Q)
                for user, item, err in zip(user_batch, item_batch, errs):
                    P_grad[user] = P_grad[user] - err * Q[item] + lbd * P[user]
                    Q_grad[item] = Q_grad[item] - err * P[user] + lbd * Q[item]
                model.update(P_grad / len(user_batch), Q_grad / len(user_batch), learning_rate)
                
                train_rmse += np.mean(errs ** 2)
                # 更新进度条
                pbar.set_postfix({
                    'Epoch': epoch,
                    'Train RMSE': f'{np.sqrt(train_rmse / (i + 1)):.4f}',
                    'Test RMSE': f'{test_losses[-1]:.4f}' if test_losses else None
                })
                pbar.update(1)

            # 计算 RMSE 损失
            train_rmse = np.sqrt(train_rmse / len(user_train))
            train_losses.append(train_rmse)
            y_test_pred = model.pred(user_test, item_test)
            test_rmse = np.sqrt(np.mean((y_test - y_test_pred) ** 2))
            test_losses.append(test_rmse)
    
    return train_losses, test_losses
```

```python
# 超参数
feature_num = 16 # 特征数
learning_rate = 0.1 # 学习率
lbd = 1e-4 # 正则化强度
max_training_step = 30
batch_size = 64 # 批量大小

# 建立模型
model = MF(user_num, item_num, feature_num)
# 训练部分
train_losses, test_losses = train(model, learning_rate, lbd, 
    max_training_step, batch_size)

plt.figure()
x = np.arange(max_training_step) + 1
plt.plot(x, train_losses, color='blue', label='train loss')
plt.plot(x, test_losses, color='red', ls='--', label='test loss')
plt.xlabel('Epoch')
plt.ylabel('RMSE')
plt.legend()
plt.show()
```

```python
y_test_pred = model.pred(user_test, item_test)
print(y_test_pred[:10]) # 把张量转换为numpy数组
print(y_test[:10])
```

```text
[2.57712395 3.48622005 3.76150216 3.58604004 4.8058418  3.47284112
 3.37246031 4.0917956  3.02605747 3.45742155]
[2 4 4 4 5 2 3 1 4 4]
```

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics # sklearn中的评价指标函数库
from tqdm import tqdm

# 导入数据集
data = np.loadtxt('fm_dataset.csv', delimiter=',')

# 划分数据集
np.random.seed(0)
ratio = 0.8
split = int(ratio * len(data))
x_train = data[:split, :-1]
y_train = data[:split, -1]
x_test = data[split:, :-1]
y_test = data[split:, -1]
# 特征数
feature_num = x_train.shape[1]
print('训练集大小：', len(x_train))
print('测试集大小：', len(x_test))
print('特征数：', feature_num)
```

```text
训练集大小： 800
测试集大小： 200
特征数： 24
```

```python
class FM:

    def __init__(self, feature_num, vector_dim):
        # vector_dim代表公式中的k，为向量v的维度
        self.theta0 = 0.0 # 常数项
        self.theta = np.zeros(feature_num) # 线性参数
        self.v = np.random.normal(size=(feature_num, vector_dim)) # 双线性参数
        self.eps = 1e-6 # 精度参数
        
    def _logistic(self, x):
        # 工具函数，用于将预测转化为概率
        return 1 / (1 + np.exp(-x))

    def pred(self, x):
        # 线性部分
        linear_term = self.theta0 + x @ self.theta
        # 双线性部分
        square_of_sum = np.square(x @ self.v)
        sum_of_square = np.square(x) @ np.square(self.v)
        # 最终预测
        y_pred = self._logistic(linear_term \
            + 0.5 * np.sum(square_of_sum - sum_of_square, axis=1))
        # 为了防止后续梯度过大，对预测值进行裁剪，将其限制在某一范围内
        y_pred = np.clip(y_pred, self.eps, 1 - self.eps)
        return y_pred
    
    def update(self, grad0, grad_theta, grad_v, lr):
        self.theta0 -= lr * grad0
        self.theta -= lr * grad_theta
        self.v -= lr * grad_v
```

```python
# 超参数设置，包括学习率、训练轮数等
vector_dim = 16
learning_rate = 0.01
lbd = 0.05
max_training_step = 200
batch_size = 32

# 初始化模型
np.random.seed(0)
model = FM(feature_num, vector_dim)

train_acc = []
test_acc = []
train_auc = []
test_auc = []

with tqdm(range(max_training_step)) as pbar:
    for epoch in pbar:
        st = 0
        while st < len(x_train):
            ed = min(st + batch_size, len(x_train))
            X = x_train[st: ed]
            Y = y_train[st: ed]
            st += batch_size
            # 计算模型预测
            y_pred = model.pred(X)
            # 计算交叉熵损失
            cross_entropy = -Y * np.log(y_pred) \
                - (1 - Y) * np.log(1 - y_pred)
            loss = np.sum(cross_entropy)
            # 计算损失函数对y的梯度，再根据链式法则得到总梯度
            grad_y = (y_pred - Y).reshape(-1, 1)
            # 计算y对参数的梯度
            # 常数项
            grad0 = np.sum(grad_y * (1 / len(X) + lbd))
            # 线性项
            grad_theta = np.sum(grad_y * (X / len(X) \
                + lbd * model.theta), axis=0)
            # 双线性项
            grad_v = np.zeros((feature_num, vector_dim))
            for i, x in enumerate(X):
                # 先计算sum(x_i * v_i)
                xv = x @ model.v
                grad_vi = np.zeros((feature_num, vector_dim))
                for s in range(feature_num):
                    grad_vi[s] += x[s] * xv - (x[s] ** 2) * model.v[s]
                grad_v += grad_y[i] * grad_vi
            grad_v = grad_v / len(X) + lbd * model.v
            model.update(grad0, grad_theta, grad_v, learning_rate)

            pbar.set_postfix({
                '训练轮数': epoch,
                '训练损失': f'{loss:.4f}',
                '训练集准确率': train_acc[-1] if train_acc else None,
                '测试集准确率': test_acc[-1] if test_acc else None
            })
        # 计算模型预测的准确率和AUC
        # 预测准确率，阈值设置为0.5
        y_train_pred = (model.pred(x_train) >= 0.5)
        acc = np.mean(y_train_pred == y_train)
        train_acc.append(acc)
        auc = metrics.roc_auc_score(y_train, y_train_pred) # sklearn中的AUC函数
        train_auc.append(auc)

        y_test_pred = (model.pred(x_test) >= 0.5)
        acc = np.mean(y_test_pred == y_test)
        test_acc.append(acc)
        auc = metrics.roc_auc_score(y_test, y_test_pred) 
        test_auc.append(auc)
            
print(f'测试集准确率：{test_acc[-1]}，\t测试集AUC：{test_auc[-1]}')
```

```text
测试集准确率：0.79，	测试集AUC：0.7201320910484726
```

```python
# 绘制训练曲线            
plt.figure(figsize=(13, 5))
x_plot = np.arange(len(train_acc)) + 1

plt.subplot(121)
plt.plot(x_plot, train_acc, color='blue', label='train acc')
plt.plot(x_plot, test_acc, color='red', ls='--', label='test acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(122)
plt.plot(x_plot, train_auc, color='blue', label='train AUC')
plt.plot(x_plot, test_auc, color='red', ls='--', label='test AUC')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.legend()
plt.show()
```

<!-- course-full-migration:hands-on-ml:end -->

<!-- course-full-migration:d2l:rec-movielens -->
## MovieLens数据集

用于推荐系统研究的数据集有很多，而其中[MovieLens](https://movielens.org/)数据集可能是最受欢迎的一个。1997年，为了收集评分数据用于研究目的，明尼苏达大学的GroupLens研究实验室创建了本数据集。MovieLens数据集在包括个性化推荐和社会心理学在内的多个研究领域起到了关键作用。

### 获取数据

MovieLens数据集托管在了[GroupLens](https://grouplens.org/datasets/movielens/)网站上。它包括多个可用版本。此处我们将使用其中的100K版本Herlocker 等（1999）。该数据集的10万条评分（从一星到五星）来自于943名用户对于1682部电影的评价。该数据集已经经过清洗处理，每个用户都至少有二十条评分数据。该数据集还提供了简单的人口统计信息，例如年龄、性别、风格和物品等。下载压缩包[ml-100k.zip](http://files.grouplens.org/datasets/movielens/ml-100k.zip)后解压得到`u.data`文件，其中包含了csv格式的10万条评分。文件夹中还有许多其他的文件，关于这些文件的详细说明可以在数据集的[README](http://files.grouplens.org/datasets/movielens/ml-100k-README.txt)中找到。

在开始之前，让我们先导入运行本节试验所必须的模块。

```python
from d2l import mxnet as d2l
from mxnet import gluon, np
import os
import pandas as pd
```

之后，我们下载MovieLens-100k数据集，以`DataFrame`格式加载交互数据。

```python
#@save
d2l.DATA_HUB['ml-100k'] = (
    'http://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')

#@save
def read_data_ml100k():
    """读取MovieLens-100k数据集"""
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items
```

### 数据集统计

我们加载一下数据，然后手动检查一下前五条记录。如此一来，我们可以有效地了解数据结构并确保它们已经正确加载。

```python
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))
```

每行数据由四列组成，其中包括用户id（1-943）、物品id（1-1682）、评分（1-5）和时间戳。我们可以据此构造一个大小为$n \times m$的矩阵，$n$和$m$分别代表用户和物品的数量。该数据集仅记录了已有的评分，因此我们可以把它叫作评分矩阵。由于该矩阵的数值可能用于表示精确的评分，因此我们将会互换地使用交互矩阵和评分矩阵。因为用户尚未评价大部分电影，因此评分矩阵中的大部分数值都是未知的。我们将会展示该矩阵的稀疏性。此处稀疏度的定义为`1 - 非零实体的数量 / ( 用户数量 * 物品数量)`。显然，该矩阵非常稀疏（稀疏度为93.695%）。现实世界中的系数矩阵可能会面临更严重的稀疏问题，该问题也一直是构建推荐系统所面临的长期挑战。一个可行的解决方案是，使用额外的辅助信息，例如用户和物品特征，来消除这种稀疏性。

接下来，我们绘制评分计数的分布情况。正如预期的一样，该分布看起来像是一个正态分布，大部分评分数据都集中在3-4之间。

```python
d2l.plt.hist(data['rating'], bins=5, ec='black')
d2l.plt.xlabel('Rating')
d2l.plt.ylabel('Count')
d2l.plt.title('Distribution of Ratings in MovieLens 100K')
d2l.plt.show()
```

### 分割数据集

我们将数据集切分为训练集和测试集两部分。下面的函数提供了`随机`和`序列感知`两种分割模式。在`随机`模式下，该函数将忽略时间戳，然后随机切分100k的交互数据。在默认情况下，其中90%的数据将作为训练样本，剩余的10%用作测试样本。在`序列感知`模式下，我们利用时间戳排序用户的历史评分，然后将用户的最新评分用于测试，将其余的评分用作训练集。这一模式会用在序列感知推荐的小节中。

```python
#@save
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    """以随机模式或者序列感知模式分割数据集"""
    if split_mode == 'seq-aware':
        train_items, test_items, train_list = {}, {}, []
        for line in data.itertuples():
            u, i, rating, time = line[1], line[2], line[3], line[4]
            train_items.setdefault(u, []).append((u, i, rating, time))
            if u not in test_items or test_items[u][-1] < time:
                test_items[u] = (i, rating, time) # 最新的评分
        for u in range(1, num_users + 1):
            train_list.extend(sorted(train_items[u], key=lambda k: k[3]))
        test_data = [(key, *value) for key, value in test_items.items()] 
        train_data = [item for item in train_list if item not in test_data] # 移除测试数据集中已有的评分
        train_data = pd.DataFrame(train_data)
        test_data = pd.DataFrame(test_data)
    else:
        mask = [True if x == 1 else False for x in np.random.uniform(
            0, 1, (len(data))) < 1 - test_ratio] # np.random.uniform(0,1,len(data)<1-test_ratio).tolist()
        neg_mask = [not x for x in mask]
        train_data, test_data = data[mask], data[neg_mask]
    return train_data, test_data
```

请注意，在日常实践中，除了测试集最好还要有验证集。但是简洁起见，我们在这里忽略了验证集。在这种情况下，我们的测试集可以视作保留的验证集。

### 加载数据

分割数据集后，为了方面使用，我们将训练集和测试集转化为了列表和字典（或者矩阵）。下面的函数按行读取dataframe中数据，并且从0开始枚举用户和物品的索引。该函数的返回值为用户、物品和评分列表，以及一个记录了交互数据的字典或者矩阵。我们可以将返回的类型指定为`显式`或者`隐式`。

```python
#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    """加载MovieLens-100k数据集"""
    users, items, scores = [], [], []
    inter = np.zeros((num_items, num_users)) if feedback == 'explicit' else {}
    for line in data.itertuples():
        user_index, item_index = int(line[1] - 1), int(line[2] - 1)
        score = int(line[3]) if feedback == 'explicit' else 1
        users.append(user_index)
        items.append(item_index)
        scores.append(score)
        if feedback == 'implicit':
            inter.setdefault(user_index, []).append(item_index)
        else:
            inter[item_index, user_index] = score
    return users, items, scores, inter
```

接下来，为了在之后的章节使用数据集，我们整合上述步骤。这里得到的结果将会封装到`Dataset`和`DataLoader`之中。请注意，训练数据的`DataLoader`的`last_batch`选项被设置为了`rollover`（剩余样本将滚动到下一周期），而且数据的顺序也是打乱的。

```python
#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    """分割并加载MovieLens-100k数据集"""
    data, num_users, num_items = read_data_ml100k()
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)
    train_u, train_i, train_r, _ = load_data_ml100k(
        train_data, num_users, num_items, feedback)
    test_u, test_i, test_r, _ = load_data_ml100k(
        test_data, num_users, num_items, feedback)
    train_set = gluon.data.ArrayDataset(
        np.array(train_u), np.array(train_i), np.array(train_r))
    test_set = gluon.data.ArrayDataset(
        np.array(test_u), np.array(test_i), np.array(test_r))
    train_iter = gluon.data.DataLoader(
        train_set, shuffle=True, last_batch='rollover',
        batch_size=batch_size)
    test_iter = gluon.data.DataLoader(
        test_set, batch_size=batch_size)
    return num_users, num_items, train_iter, test_iter
```

### 小结

* MovieLens广泛用于推荐系统研究。它是免费且公开可用的。
* 为了能在后续章节中使用，我们定义了一些函数用来下载和预处理MovieLens-100k数据集。

### 练习

* 你可以找到其他类似的推荐数据集吗？
* 你可以在[https://movielens.org/](https://movielens.org/)上浏览到关于MovieLens数据集更多的信息。

[Discussions](https://discuss.d2l.ai/t/399)

<!-- course-full-migration:d2l:rec-mf -->
## 矩阵分解

矩阵分解（Matrix Factorization，MF）是推荐系统文献中公认的一种算法。最初版本的矩阵分解模型由Simon Funk发表在一篇非常知名的[博文](https://sifter.org/~simon/journal/20061211.html)中，他在这篇博文描述了分解矩阵的想法。随后，由于2006年举办的Netflix竞赛，该模型变得广为人知。那时，流媒体和视频租赁公司Netflix为了增进其推荐系统的性能而举办了一项比赛。如果最佳团队（例如Cinematch）能够将Netflix的基线提高10%，那么他们将赢得100万美元的奖励。这一比赛在推荐系统领域引起了广泛的关注。随后，BellKor's Pragmatic Chaos团队（一个由BellKor、Pragmatic Theory和BigChaos混合组成的团队）赢得了这一大奖。尽管他们的最终评分来自一个集成解决方案，矩阵分解算法仍在其中起到了关键作用。Netflix Grand Prize的技术报告Toscher 等（2009）详细解释了该方案所采用的模型。本节将深入研究矩阵分解模型的细节和实现过程。

### 矩阵分解模型

矩阵分解是一种协同过滤模型。具体来说，该模型将用户-物品交互矩阵（例如评分矩阵）分解为两个低秩矩阵的乘积，从而得到用户和物品的低秩架构。

使用$\mathbf{R} \in \mathbb{R}^{m \times n}$表示具有$m$个用户和$n$个物品的交互矩阵，矩阵$\mathbf{R}$的数值表示显式评分。用户-物品交互矩阵将被分解成用户潜矩阵$\mathbf{P} \in \mathbb{R}^{m \times k}$和物品潜矩阵$\mathbf{Q} \in \mathbb{R}^{n \times k}$。其中，表示潜因子尺寸的$k \ll m, n$。使用$\mathbf{p}_u$表示矩阵$\mathbf{P}$的第$u$行，同时使用$\mathbf{q}_i$表示矩阵$\mathbf{Q}$的第$i$行。对于某一物品$i$，$\mathbf{q}_i$中的数值衡量了特征（例如电影风格和语言等）的大小。对于某一用户$u$，$\mathbf{p}_u$中的数值衡量他对物品相应特征的感兴趣程度。这些潜因子可能代表了之前提到的一些维度，但同时它们也可能是完全无法理解的。 用户对物品的预测评分可以通过下式计算：

$$\hat{\mathbf{R}} = \mathbf{PQ}^\top$$

上式中的$\hat{\mathbf{R}}\in \mathbb{R}^{m \times n}$表示预测评分矩阵，它的形状和真实评分矩阵$\mathbf{R}$是一致的。这种预测方式的主要问题是无法建模表示用户和物品的偏置。例如，有一些用户倾向于给出较高的评分，而有一些物品由于质量较差得到的评分普遍较低。这类偏置在实际应用中很常见。为了表示这种偏置，我们在此处引入了用户偏置和物品偏置。具体来说，用户$u$对物品$i$的评分由下式计算得到。

$$
\hat{\mathbf{R}}_{ui} = \mathbf{p}_u\mathbf{q}^\top_i + b_u + b_i
$$

然后，我们通过减少预测评分和实际评分的均方误差来训练矩阵分解模型。目标函数如下所示：

$$
\underset{\mathbf{P}, \mathbf{Q}, b}{\mathrm{argmin}} \sum_{(u, i) \in \mathcal{K}} \| \mathbf{R}_{ui} -
\hat{\mathbf{R}}_{ui} \|^2 + \lambda (\| \mathbf{P} \|^2_F + \| \mathbf{Q}
\|^2_F + b_u^2 + b_i^2 )
$$

上式中的$\lambda$表示正则化率。通过惩罚参数大小，正则化公式$\lambda (\| \mathbf{P} \|^2_F + \| \mathbf{Q}
\|^2_F + b_u^2 + b_i^2 )$被用来规避过拟合问题。已知$\mathbf{R}_{ui}$的$(u, i)$对储存在集合$\mathcal{K}=\{(u, i) \mid \mathbf{R}_{ui} \text{ is known}\}$当中。模型参数可以通过优化算法（例如随机梯度下降法和Adam）学习得到。

矩阵分解模型的直观示意图如下所示：

![矩阵分解模型的图示](https://zh.d2l.ai/img/rec-mf.svg)

在本节的最后，我们将解释矩阵分解模型的实现过程，并使用MovieLens数据集训练模型。

```python
from d2l import mxnet as d2l
from mxnet import autograd, gluon, np, npx
from mxnet.gluon import nn
import mxnet as mx
npx.set_np()
```

### 模型实现

首先，我们按照上述描述实现矩阵分解模型。用户和物品的潜因子可以通过`nn.Embedding`构造。`input_dim`为用户和物品的数量，而`output_dim`为潜因子$k$的维度。将`output_dim`设置为1后，我们也可以使用`nn.Embedding`构造用户和物品的偏置量。在`forward`函数中，用户和物品的id被用于索引嵌入向量。

```python
class MF(nn.Block):
    def __init__(self, num_factors, num_users, num_items, **kwargs):
        super(MF, self).__init__(**kwargs)
        self.P = nn.Embedding(input_dim=num_users, output_dim=num_factors)
        self.Q = nn.Embedding(input_dim=num_items, output_dim=num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)
        outputs = (P_u * Q_i).sum(axis=1) + np.squeeze(b_u) + np.squeeze(b_i)
        return outputs.flatten()
```

### 评估方法

接下来，我们使用均方根误差（root-mean-square error，RMSE）作为度量。该度量方式常用于测量模型的预测评分和实际评分（真值）之间的差异Gunawardana 等（2015）。RMSE定义如下：

$$
\mathrm{RMSE} = \sqrt{\frac{1}{|\mathcal{T}|}\sum_{(u, i) \in \mathcal{T}}(\mathbf{R}_{ui} -\hat{\mathbf{R}}_{ui})^2}
$$

其中，$\mathcal{T}$为包含了用户-物品对的待评估集合，$|\mathcal{T}|$为集合的大小。我们可以使用`mx.metric`提供的RMSE函数。

```python
def evaluator(net, test_iter, ctx):
    rmse = mx.metric.RMSE()  # Get the RMSE
    rmse_list = []
    for idx, (users, items, ratings) in enumerate(test_iter):
        u = gluon.utils.split_and_load(users, ctx, even_split=False)
        i = gluon.utils.split_and_load(items, ctx, even_split=False)
        r_ui = gluon.utils.split_and_load(ratings, ctx, even_split=False)
        r_hat = [net(u, i) for u, i in zip(u, i)]
        rmse.update(labels=r_ui, preds=r_hat)
        rmse_list.append(rmse.get()[1])
    return float(np.mean(np.array(rmse_list)))
```

### 训练和评估模型

在训练函数中，我们采用了$L_2$损失作为权重衰减函数。该权重衰减机制和$L_2$正则化具有相同的效果。

```python
#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        ctx_list=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            timer.start()
            input_data = []
            values = values if isinstance(values, list) else [values]
            for v in values:
                input_data.append(gluon.utils.split_and_load(v, ctx_list))
            train_feat = input_data[0:-1] if len(values) > 1 else input_data
            train_label = input_data[-1]
            with autograd.record():
                preds = [net(*t) for t in zip(*train_feat)]
                ls = [loss(p, s) for p, s in zip(preds, train_label)]
            [l.backward() for l in ls]
            l += sum([l.asnumpy() for l in ls]).mean() / len(ctx_list)
            trainer.step(values[0].shape[0])
            metric.add(l, values[0].shape[0], values[0].size)
            timer.stop()
        if len(kwargs) > 0:  # It will be used in section AutoRec
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'],
                                  ctx_list)
        else:
            test_rmse = evaluator(net, test_iter, ctx_list)
        train_l = l / (i + 1)
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(ctx_list)}')
```

最后，把所有的东西全都结合起来然后开始训练模型。此处，我们将潜因子的维度设置为30。

```python
ctx = d2l.try_all_gpus()
num_users, num_items, train_iter, test_iter = d2l.split_and_load_ml100k(
    test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items)
net.initialize(ctx=ctx, force_reinit=True, init=mx.init.Normal(0.01))
lr, num_epochs, wd, optimizer = 0.002, 20, 1e-5, 'adam'
loss = gluon.loss.L2Loss()
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                    ctx, evaluator)
```

下面，我们使用训练过的模型来预测ID为20的用户对ID为30的物品的评分。

```python
scores = net(np.array([20], dtype='int', ctx=d2l.try_gpu()),
             np.array([30], dtype='int', ctx=d2l.try_gpu()))
scores
```

### 小结

* 矩阵分解模型在推荐系统中有着广泛的应用。它可以用于预测用户对物品的评分。
* 我们可以为推荐系统实现和训练一个矩阵分解模型。

### 练习

* 修改潜因子的维度。潜因子的维度将怎样影响模型的性能呢？
* 尝试不同的优化器、学习率和权重衰减率。
* 检查其他用户对某一电影的评分。

[Discussions](https://discuss.d2l.ai/t/)

<!-- course-full-migration:d2l:rec-autorec -->
## AutoRec：使用自动编码器预测评分

尽管矩阵分解模型在评分预测任务上取得了不错的表现，但是它本质上仍然只是一个线性模型。因此，这类模型无法描述能够预测用户偏好的非线性复杂关系。在本节，我们介绍一个基于非线性神经网络的协同过滤模型AutoRecSedhain 等（2015）。AutoRec是一个基于显式评分和自动编码器架构，并将非线性变换集成到协同过滤（collaborative filtering，CF）中的模型。神经网络已经被证明能够逼近任意连续函数，因此它能够解决矩阵分解的不足，增强矩阵分解的表示能力。

一方面，AutoRec和自动编码器拥有一样的架构：输入层、隐含层、重构层（输出层）。自动编码器是一种可以将输入复制到输出的神经网络，它能够将输入编码成隐含层（通常维度更低）表示。AutoRec没有显式地将用户和物品嵌入到低维空间。它使用交互矩阵的行或着列作为输入，然后在输出层重构交互矩阵。

另一方面，AutoRec和常规的自动编码器也有所不同。AutoRec专注于学习重构层输出，而不是隐含层表示。它使用一个只有部分数据的交互矩阵作为输入，然后试图重构一个完整的评分矩阵。同时，出于推荐的目的，重构过程在输出层中将输入层中缺失的条目补齐。

AutoRec有基于用户的和基于物品的两种变体。们在这里只介绍基于物品的AutoRec，基于用户的AutoRec可以据此导出。

### 模型

$\mathbf{R}_{*i}$表示评分矩阵的第$i$列，其中未知评分在默认情况下设置为0。神经网络的定义如下所示：

$$
h(\mathbf{R}_{*i}) = f(\mathbf{W} \cdot g(\mathbf{V} \mathbf{R}_{*i} + \mu) + b)
$$

其中，$f(\cdot)$和$g(\cdot)$表示激活函数，$\mathbf{W}$和$\mathbf{V}$表示权重矩阵，$\mu$和$b$表示偏置。使用$h( \cdot )$表示AutoRec的整个网络，因此$h(\mathbf{R}_{*i})$表示评分矩阵第$i$列的重构结果。

下面的目标函数旨在降低重构误差。

$$
\underset{\mathbf{W},\mathbf{V},\mu, b}{\mathrm{argmin}} \sum_{i=1}^M{\parallel \mathbf{R}_{*i} - h(\mathbf{R}_{*i})\parallel_{\mathcal{O}}^2} +\lambda(\| \mathbf{W} \|_F^2 + \| \mathbf{V}\|_F^2)
$$

其中，$\| \cdot \|_{\mathcal{O}}$表示在训练过程中只考虑已知评分。这也就是说，只有和已知输入相关联的权重矩阵才会在反向传播的过程中得到更新。

```python
from d2l import mxnet as d2l
from mxnet import autograd, gluon, np, npx
from mxnet.gluon import nn
import mxnet as mx
import sys
npx.set_np()
```

### 模型实现

一个典型的自动编码器由编码器和解码器两部分组成。编码器将输入映射为隐含层表示，解码器则将隐含层表示映射到重构层。按照这一做法，我们使用全连接层构建编码器和解码器。在默认情况下，编码器的激活函数为`sigmoid`，而解码器不使用激活函数。为了减轻过拟合，在编码器后添加了dropout层。通过掩码屏蔽未定输入值的梯度，如此一来，只有已确定的评分才能帮助到模型的学习。

```python
class AutoRec(nn.Block):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super(AutoRec, self).__init__()
        self.encoder = nn.Dense(num_hidden, activation='sigmoid',
                                use_bias=True)
        self.decoder = nn.Dense(num_users, use_bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(self.encoder(input))
        pred = self.decoder(hidden)
        if autograd.is_training():  # Mask the gradient during training
            return pred * np.sign(input)
        else:
            return pred
```

### 重新实现评估器

由于输入和输出均已改变，为了能继续使用RMSE作为评估指标，我们需要重新实现评估函数。

```python
def evaluator(network, inter_matrix, test_data, ctx):
    scores = []
    for values in inter_matrix:
        feat = gluon.utils.split_and_load(values, ctx, even_split=False)
        scores.extend([network(i).asnumpy() for i in feat])
    recons = np.array([item for sublist in scores for item in sublist])
    # Calculate the test RMSE
    rmse = np.sqrt(np.sum(np.square(test_data - np.sign(test_data) * recons))
                   / np.sum(np.sign(test_data)))
    return float(rmse)
```

### 训练和评估模型

现在，让我们使用MovieLens数据集训练和评估一下AutoRec模型。我们可以清楚地看到，测试集的RMSE低于矩阵分解模型，这表明神经网络在评分预测任务上的有效性。

```python
ctx = d2l.try_all_gpus()
# Load the MovieLens 100K dataset
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items)
_, _, _, train_inter_mat = d2l.load_data_ml100k(train_data, num_users,
                                                num_items)
_, _, _, test_inter_mat = d2l.load_data_ml100k(test_data, num_users,
                                               num_items)
train_iter = gluon.data.DataLoader(train_inter_mat, shuffle=True,
                                   last_batch="rollover", batch_size=256,
                                   num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(np.array(train_inter_mat), shuffle=False,
                                  last_batch="keep", batch_size=1024,
                                  num_workers=d2l.get_dataloader_workers())
# Model initialization, training, and evaluation
net = AutoRec(500, num_users)
net.initialize(ctx=ctx, force_reinit=True, init=mx.init.Normal(0.01))
lr, num_epochs, wd, optimizer = 0.002, 25, 1e-5, 'adam'
loss = gluon.loss.L2Loss()
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
d2l.train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        ctx, evaluator, inter_mat=test_inter_mat)
```

### 小结

* 我们可以使用自动编码器构建矩阵分解算法，同时还可以在其中整合非线性层和dropout正则化层。
* MovieLens-100K数据集上的实验表明，自动编码器的性能优于矩阵分解模型。

### 练习

* 修改自动编码器的隐含层维度，观察模型性能的变化。
* 尝试添加更多的隐含层。这对提高模型的性能有帮助吗？
* 可以找到更好的编码器激活函数和解码器激活函数吗？

[讨论](https://discuss.d2l.ai/t/401)

<!-- course-full-migration:d2l:rec-fm -->
## 因子分解机

由Steffen Rendle发表于2010年的因子分解机（Factorization machines，FM）模型Rendle（2010）是一种监督学习算法，它可以用于分类、回归和排序等任务。它很快就引起了人们的注意，而后成为一个流行的、有影响的，可以用于预测和推荐的方法。具体而言，它是线性回归模型和矩阵分解模型的推广。此外，它还让人想起具有多项式核函数的支持向量机。和线性回归以及矩阵分解相比，因子分解机的优势在于：一，它可以建模$\chi$路变量交互，其中$\chi$为多项式阶数，通常为二；二、与因子分解机相关联的快速优化算法可以将计算时间从多项式复杂度降低为线性复杂度，如此一来，对于高维度稀疏输入，它的计算效率会非常高。基于以上这些原因，因子分解机广泛应用于现代广告和产品推荐之中。技术细节和实现如下所示。

### 双路因子分解机

使用$x \in \mathbb{R}^d$表示样本的特征向量，使用$y$表示样本标签。这里的标签$y$可以是实数值，也可以是二分类任务的类别标签，例如点击/不点击。二阶的因子分解机模型可以定义为：

$$
\hat{y}(x) = \mathbf{w}_0 + \sum_{i=1}^d \mathbf{w}_i x_i + \sum_{i=1}^d\sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j
$$

其中，$\mathbf{w}_0 \in \mathbb{R}$为全局偏置，$\mathbf{w} \in \mathbb{R}^d$为第i个变量的权重，$\mathbf{V} \in \mathbb{R}^{d\times k}$为特征嵌入，$\mathbf{v}_i$为$\mathbf{V}$的第i行，$k$为隐向量的维度，$\langle\cdot, \cdot \rangle$为两个向量的内积。$\langle \mathbf{v}_i, \mathbf{v}_j \rangle$对第i个特征和第j个特征的交互进行建模。有一些特征交互很容易理解，因此它们可以由专家设计得到。但是，其他大多数特征交互都隐藏在了数据之中，很难被识别出来。因此，自动化地建模特征交互可以极大地减轻特征工程的工作量。显然，公式的前两项对应了线性回归，而最后一项则对应了因子分解机。如果特征$i$表示物品，而特征$j$代表用户，那么第三项则恰好是用户和物品嵌入向量的内积。需要注意的是，因子分解机可以推广到更高的阶数（阶数大于2）。不过，数值稳定性可能会削弱模型的泛化性能。

### 高效的优化标准

直接对因子分解机进行优化的复杂度为$\mathcal{O}(kd^2)$，因为每一对交互作用都需要计算。为了解决效率低下的问题，我们可以重组第三项。重组后计算时间复杂度为$\mathcal{O}(kd)$)，计算成本大大降低。逐对交互项重组后的公式如下所示：

$$
\begin{aligned}
&\sum_{i=1}^d \sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j \\
 &= \frac{1}{2} \sum_{i=1}^d \sum_{j=1}^d\langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j - \frac{1}{2}\sum_{i=1}^d \langle\mathbf{v}_i, \mathbf{v}_i\rangle x_i x_i \\
 &= \frac{1}{2} \big (\sum_{i=1}^d \sum_{j=1}^d \sum_{l=1}^k\mathbf{v}_{i, l} \mathbf{v}_{j, l} x_i x_j - \sum_{i=1}^d \sum_{l=1}^k \mathbf{v}_{i, l} \mathbf{v}_{i, l} x_i x_i \big)\\
 &=  \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i) (\sum_{j=1}^d \mathbf{v}_{j, l}x_j) - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2 \big ) \\
 &= \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i)^2 - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2)
 \end{aligned}
$$

重组后，模型的（优化）复杂度大大降低。此外，对于稀疏特征，只有非零元素才需要计算，因此整体复杂度与非零特征的数量呈线性关系。

为了学习因子分解机模型，我们在回归任务中使用MSE损失，在分类任务中使用交叉熵损失，在排序任务中使用贝叶斯个性化排序损失。标准优化器（如SGD和Adam等）均可用于参数优化过程。

```python
from d2l import mxnet as d2l
from mxnet import init, gluon, np, npx
from mxnet.gluon import nn
import os
import sys
npx.set_np()
```

### 模型实现

下面的代码实现了因子分解机。可以清楚地从中看到，因子分解机包含了一个线性回归模块和一个高效的特征交互模块。由于点击率预测是一个分类任务，所以我们在最后的得分上应用了sigmoid函数。

```python
class FM(nn.Block):
    def __init__(self, field_dims, num_factors):
        super(FM, self).__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Dense(1, use_bias=True)
        
    def forward(self, x):
        square_of_sum = np.sum(self.embedding(x), axis=1) ** 2 # self.embedding(x).shape == (b, num_inputs, num_factors)
        sum_of_square = np.sum(self.embedding(x) ** 2, axis=1)
        x = self.linear_layer(self.fc(x).sum(1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(1, keepdims=True) # self.fc(x).shape == (b, num_inputs, 1)
        x = npx.sigmoid(x)
        return x
```

### 加载广告数据集

我们使用上一节定义的数据装饰器加载在线广告数据集。

```python
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
train_iter = gluon.data.DataLoader(
    train_data, shuffle=True, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(
    test_data, shuffle=False, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
```

### 训练模型

之后，我们使用`Adam`优化器和`SigmoidBinaryCrossEntropyLoss`损失训练模型。默认的学习率为0.01，而嵌入尺寸则设置为20。

```python
ctx = d2l.try_all_gpus()
net = FM(train_data.field_dims, num_factors=20)
net.initialize(init.Xavier(), ctx=ctx)
lr, num_epochs, optimizer = 0.02, 30, 'adam'
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {'learning_rate': lr})
loss = gluon.loss.SigmoidBinaryCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, ctx)
```

### 小结

* 因子分解机是一种通用框架，它可以应用在回归、分类和排序等一系列不同的任务上。
* 对于预测任务来说，特征交互/交叉非常重要，而使用因子分解机可以高效地建模双路特征交互。

### 练习

* 你可以在Avazu、MovieLens和Criteo数据集上测试因子分级机吗？
* 改变嵌入尺寸，观察它对模型性能的影响。你能观察到和矩阵分解模型相似的模式吗？

[讨论](https://discuss.d2l.ai/t/406)

<!-- course-full-migration:d2l:rec-ctr -->
## 特征丰富的推荐系统

交互数据是表明用户偏好和兴趣的最基本指标。它在之前介绍的模型中起到了关键性作用。但是，交互数据通常比较稀疏，有时也会包含一些噪音。为了解决这一问题，我们可以将物品特征、用户资料和交互发生时的上下文等辅助信息集成到推荐模型中。利用这些特征可以帮助做出更好的推荐，这是因为，当交互数据较为匮乏时，这些特征能够很好地预测用户的兴趣。因此，推荐模型需要具备处理这类特征的能力，并且能够捕捉到内容和上下文中的信息。为了演示这一模型的原理，我们将介绍一个在线广告点击率（click-through rate，CTR）预测任务McMahan 等（2013），并给出一个匿名的广告数据集。定向广告服务已在业界引起了广泛关注，它通常被设计成推荐引擎的形式。对于提高点击率来说，推荐匹配用户品味和兴趣的广告非常重要。

数字营销人员利用在线广告向客户展示广告信息。点击率是一种测量指标，它用于衡量客户的广告被点击的比例大小。点击率由以下公式计算得到：

$$ \text{CTR} = \frac{\#\text{Clicks}} {\#\text{Impressions}} \times 100 \% .$$

点击率是预示算法有效性的重要指标，而点击率预测则是计算网站上的某些内容的点击概率的任务。点击率预测模型不仅能够用在定向广告系统中，它也能用在常规物品（电影、新闻和产品等）推荐系统、电子邮件广告系统和搜索引擎中。它还和用户满意度以及转化率有着紧密的关系。在设定营销目标时它也能有所帮助，因为它可以让广告商的预期切合实际。

```python
from collections import defaultdict
from d2l import mxnet as d2l
from mxnet import gluon, np
import os
```

### 在线广告数据集

由于互联网和移动计算技术的巨大进步，在线广告已经成为互联网行业的一项重要收入来源，并为其带来了绝大部分营收。所以，展示相关广告或者激发用户兴趣的广告，进而将普通用户转化为付费用户就变得非常重要。接下来我们将介绍一个在线广告数据集。它由34个字段组成，其中第一列表示广告是否被点击（1表示点击，0表示未点击）的目标变量。其他列都是标签化特征。这些列可能表示广告ID、站点ID、应用ID、设备ID、时间戳和用户信息等等。出于匿名和隐私保护的目的，这些列的真实语义并未公布。

下面的代码将从我们的服务器上下载该数据集，然后保存到本地文件夹中。

```python
#@save
d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip',
                       'e18327c48c8e8e5c23da714dd614e390d369843f')

data_dir = d2l.download_extract('ctr')
```

训练集和测试集中分别包含了15000条和3000条数据。

### 数据集包装器

为了方便地从csv文件中加载广告数据，我们实现了一个名为`CTRDataset`的类，它可以被`DataLoader`调用。

```python
#@save
class CTRDataset(gluon.data.Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        self.NUM_FEATS, self.count, self.data = num_feat, 0, {}
        feat_cnts = defaultdict(lambda: defaultdict(int))
        self.feat_mapper, self.defaults = feat_mapper, defaults
        self.field_dims = np.zeros(self.NUM_FEATS, dtype=np.int64)
        with open(data_path) as f:
            for line in f:
                instance = {}
                values = line.rstrip('\n').split('\t')
                if len(values) != self.NUM_FEATS + 1:
                    continue
                label = np.float32([0, 0])
                label[int(values[0])] = 1
                instance['y'] = [np.float32(values[0])]
                for i in range(1, self.NUM_FEATS + 1):
                    feat_cnts[i][values[i]] += 1 # feature_cnts[feature_dim]->{value1:cnts1,...}
                    instance.setdefault('x', []).append(values[i])
                self.data[self.count] = instance
                self.count = self.count + 1
        if self.feat_mapper is None and self.defaults is None:
            feat_mapper = {i: {feat for feat, c in cnt.items() if c >=
                               min_threshold} for i, cnt in feat_cnts.items()} # feat_mapper[feature_dim]-> set(v1,...)
            self.feat_mapper = {i: {feat: idx for idx, feat in enumerate(cnt)} # feat_map[feature_dim]-> {v1:idx1,...}
                                for i, cnt in feat_mapper.items()}
            self.defaults = {i: len(cnt) for i, cnt in feat_mapper.items()} # default index for feature[dim][value]
        for i, fm in self.feat_mapper.items():
            self.field_dims[i - 1] = len(fm) + 1
        self.offsets = np.array((0, *np.cumsum(self.field_dims).asnumpy() # offset for feature in dim with value X
                                 [:-1]))
        
    def __len__(self):
        return self.count
    
    def __getitem__(self, idx):
        feat = np.array([self.feat_mapper[i + 1].get(v, self.defaults[i + 1])
                         for i, v in enumerate(self.data[idx]['x'])])
        return feat + self.offsets, self.data[idx]['y']
```

下面的例子将会加载训练数据，然后输出第一条记录。

```python
train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
train_data[0]
```

如你所见，这34个字段都是分类特征。每个数值都代表了对应条目的独热索引，标签$0$表示没有被点击。这里的`CTRDataset`也可以用来加载其他的数据集，例如Criteo展示广告挑战赛[数据集](https://labs.criteo.com/2014/02/kaggle-display-advertising-challenge-dataset/)和Avazu点击率预测[数据集](https://www.kaggle.com/c/avazu-ctr-prediction) 。

### 小结

* 点击率是一项很重要的指标，它能用于评估广告系统和推荐系统的性能。
* 点击率预测经常被转化为二分类问题。该问题的目标是，在给定特征后，预测广告或物品是否会被点击。

### 练习

* 你能使用`CTRDataset`加载Criteo和Avazu数据集吗？需要注意的是，Criteo包含了实数值特征，因此你可能需要稍微修改一下代码。

[讨论](https://discuss.d2l.ai/t/405)

## 公开资源

- 动手学深度学习（Dive into Deep Learning）推荐系统章节：<https://d2l.ai/chapter_recommender-systems/index.html>
- Factorization Machines 原论文（Rendle 2010）：<https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf>
- Netflix Prize 技术报告：<https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf>
- DeepFM（华为，CTR 预估经典工作）：<https://arxiv.org/abs/1703.04247>

## 关联技能点

→ `embedding`、`ml-linear`、`loss-func`、`feat-eng`、`contrastive`

