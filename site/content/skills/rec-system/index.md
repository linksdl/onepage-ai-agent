+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "推荐系统"
skill_id = "rec-system"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 18:38"
version = 2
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

## 公开资源

- 动手学深度学习（Dive into Deep Learning）推荐系统章节：<https://d2l.ai/chapter_recommender-systems/index.html>
- Factorization Machines 原论文（Rendle 2010）：<https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf>
- Netflix Prize 技术报告：<https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf>
- DeepFM（华为，CTR 预估经典工作）：<https://arxiv.org/abs/1703.04247>

## 关联技能点

→ `embedding`、`ml-linear`、`loss-func`、`feat-eng`、`contrastive`

