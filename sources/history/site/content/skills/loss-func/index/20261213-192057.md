+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "损失函数"
skill_id = "loss-func"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 4
description = "损失函数：损失/代价/目标函数的概念区分，回归损失（MSE/MAE/Huber）、分类损失（交叉熵/BCE/Focal）、分布损失（KL）、对比损失（InfoNCE），以及 Label Smoothing 等技巧与选型指南。以算法岗面试宝典损失函数知识点为基础，含公式、对比表与面试追问链。"
math = true
+++

# 损失函数

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`loss-func`

## 技能概述

损失函数衡量模型预测与真实值的差距，是训练目标的载体——选对损失函数往往比调模型结构更重要。先分清三个易混概念：**损失函数（Loss）**针对单个样本、**代价函数（Cost）**是整个训练集损失的平均、**目标函数（Objective）**是最终要优化的量（代价 + 正则项）。面试常在这里设陷阱。

```mermaid
flowchart TD
    A[损失函数选型] --> B{任务类型}
    B -->|回归| C[MSE / MAE / Huber]
    B -->|二分类| D[BCE 二元交叉熵]
    B -->|多分类| E[交叉熵 CE<br/>+Softmax]
    B -->|分布匹配| F[KL 散度]
    B -->|对比学习| G[InfoNCE]
    C --> H[类别不平衡?]
    D --> H
    E --> H
    H -->|是| I[Focal Loss]
    E --> J[过拟合/过度自信?]
    J -->|是| K[Label Smoothing]
```

## 概念辨析

- **损失函数** $L_i(\theta)=L(h_\theta(x_i),y_i)$：单样本的误差。
- **代价函数** $J(\theta)=\frac{1}{n}\sum_i L_i(\theta)$：全训练集平均损失。
- **目标函数**：$J(\theta)+\lambda\Omega(\theta)$，代价加正则项，是优化算法真正最小化的对象。

## 回归损失

**MSE（均方误差）** $L=(y-\hat y)^2$：处处可导、对大误差惩罚重（平方），但对**异常值敏感**。

**MAE（平均绝对误差）** $L=|y-\hat y|$：对异常值鲁棒，但在 0 处不可导、梯度恒定。

**Huber Loss**：二者折中，误差小时用 MSE（平滑）、误差大时用 MAE（抗噪）：

$$L_\delta(e)=\begin{cases}\frac{1}{2}e^2 & |e|\le\delta\\ \delta(|e|-\frac{1}{2}\delta) & |e|>\delta\end{cases}$$

## 分类损失

**二元交叉熵 BCE** $L=-[y\log\hat y+(1-y)\log(1-\hat y)]$，配 sigmoid 用于二分类/多标签。

**交叉熵 CE（多分类）** $L=-\sum_k y_k\log\hat y_k$，配 softmax。它等价于最大似然（见 `ml-linear`/`math-prob`），且 softmax+CE 的梯度 $\hat y-y$ 简洁、避免单独 sigmoid 的饱和问题。

**Focal Loss**：解决类别极度不平衡（如目标检测前景/背景 1:1000）：

$$L=-\alpha(1-\hat y_t)^\gamma\log\hat y_t$$

$\gamma>0$ 降低易分样本的权重，让模型聚焦难分样本。

## 分布与对比损失

**KL 散度** $D_{KL}(P\|Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}$：衡量两个概率分布差异，非对称。VAE、知识蒸馏、RL（KL 惩罚）大量使用。交叉熵 = 熵 + KL，故最小化 CE 等价于让预测分布逼近真实分布。

**InfoNCE（对比损失）**：对比学习/自监督的核心（如 MoCo/SimCLR/CLIP）：

$$L=-\log\frac{\exp(q\cdot k_+/\tau)}{\sum_{i}\exp(q\cdot k_i/\tau)}$$

温度系数 $\tau$ 调节分布锐度，把正样本对拉近、负样本对推远（见 `contrastive`）。

## Label Smoothing

把 one-hot 硬标签软化：$y_k'=(1-\epsilon)y_k+\epsilon/K$。防止模型对训练标签过度自信，改善泛化与校准，Transformer 训练常用。

## 选型速查表

| 场景 | 推荐损失 |
|---|---|
| 回归、无异常值 | MSE |
| 回归、有异常值 | MAE / Huber |
| 二分类 | BCE |
| 多分类 | CE + softmax |
| 类别不平衡 | Focal / 加权 CE |
| 分布匹配/蒸馏 | KL |
| 对比/检索 | InfoNCE / Triplet |
| 防止过度自信 | Label Smoothing |

## 面试追问链

- **Q：损失/代价/目标函数区别？** → 单样本 / 全样本平均 / 代价+正则。
- **Q：MSE 和 MAE 怎么选？** → MSE 平滑但对异常值敏感；MAE 鲁棒但 0 处不可导。Huber 折中。
- **Q：分类为什么用交叉熵不用 MSE？** → CE 对应最大似然，配 softmax 梯度简洁、避免饱和；MSE 配 sigmoid 学习慢。
- **Q：Focal Loss 解决什么？** → 类别极不平衡，降低易分样本权重、聚焦难样本。
- **Q：KL 散度对称吗？** → 不对称，$D_{KL}(P\|Q)\ne D_{KL}(Q\|P)$；JSD 是对称版本。
- **Q：InfoNCE 中温度的作用？** → $\tau$ 越小分布越尖锐、更关注难负样本；过大则区分度下降。
- **Q：Label Smoothing 为什么有效？** → 软化硬标签、防止过度自信、提升泛化与概率校准。

<!-- course-full-migration:hands-on-ml:start -->
## 第4章 线性回归

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import StandardScaler

# 从源文件加载数据，并输出查看数据的各项特征
lines = np.loadtxt('USA_Housing.csv', delimiter=',', dtype='str')
header = lines[0]
lines = lines[1:].astype(float)
print('数据特征：', ', '.join(header[:-1]))
print('数据标签：', header[-1])
print('数据总条数：', len(lines))

# 划分训练集与测试集
ratio = 0.8
split = int(len(lines) * ratio)
np.random.seed(0)
lines = np.random.permutation(lines)
train, test = lines[:split], lines[split:]

# 数据归一化
scaler = StandardScaler()
scaler.fit(train) # 只使用训练集的数据计算均值和方差
train = scaler.transform(train)
test = scaler.transform(test)

# 划分输入和标签
x_train, y_train = train[:, :-1], train[:, -1].flatten()
x_test, y_test = test[:, :-1], test[:, -1].flatten()
```

```text
数据特征： Avg. Area Income, Avg. Area House Age, Avg. Area Number of Rooms, Avg. Area Number of Bedrooms, Area Population
数据标签： Price
数据总条数： 5000
```

```python
# 在X矩阵最后添加一列1，代表常数项
X = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=-1)
# @ 表示矩阵相乘，X.T表示矩阵X的转置，np.linalg.inv函数可以计算矩阵的逆
theta = np.linalg.inv(X.T @ X) @ X.T @ y_train
print('回归系数：', theta)

# 在测试集上使用回归系数进行预测
X_test = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=-1)
y_pred = X_test @ theta

# 计算预测值和真实值之间的RMSE
rmse_loss = np.sqrt(np.square(y_test - y_pred).mean())
print('RMSE：', rmse_loss)
```

```text
回归系数： [ 6.50881254e-01  4.67222833e-01  3.38466198e-01  6.17275856e-03
  4.26857089e-01 -1.46033359e-14]
RMSE： 0.28791834247503534
```

```python
from sklearn.linear_model import LinearRegression

# 初始化线性模型
linreg = LinearRegression()
# LinearRegression的方法中已经考虑了线性回归的常数项，所以无须再拼接1
linreg.fit(x_train, y_train)

# coef_是训练得到的回归系数，intercept_是常数项
print('回归系数：', linreg.coef_, linreg.intercept_)
y_pred = linreg.predict(x_test)

# 计算预测值和真实值之间的RMSE
rmse_loss = np.sqrt(np.square(y_test - y_pred).mean())
print('RMSE：', rmse_loss)
```

```text
回归系数： [0.65088125 0.46722283 0.3384662  0.00617276 0.42685709] -1.4635041882766192e-14
RMSE： 0.2879183424750354
```

```python
# 该函数每次返回大小为batch_size的批量
# x和y分别为输入和标签
# 若shuffle = True，则每次遍历时会将数据重新随机划分
def batch_generator(x, y, batch_size, shuffle=True):
    # 批量计数器
    batch_count = 0
    if shuffle:
        # 随机生成0到len(x)-1的下标
        idx = np.random.permutation(len(x))
        x = x[idx]
        y = y[idx]
    while True:
        start = batch_count * batch_size
        end = min(start + batch_size, len(x))
        if start >= end:
            # 已经遍历一遍，结束生成
            break
        batch_count += 1
        yield x[start: end], y[start: end]
```

```python
def SGD(num_epoch, learning_rate, batch_size):
    # 拼接原始矩阵
    X = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=-1)
    X_test = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=-1)
    # 随机初始化参数
    theta = np.random.normal(size=X.shape[1])

    # 随机梯度下降
    # 为了观察迭代过程，我们记录每一次迭代后在训练集和测试集上的均方根误差
    train_losses = []
    test_losses = []
    for i in range(num_epoch):
        # 初始化批量生成器
        batch_g = batch_generator(X, y_train, batch_size, shuffle=True)
        train_loss = 0
        for x_batch, y_batch in batch_g:
            # 计算梯度
            grad = x_batch.T @ (x_batch @ theta - y_batch)
            # 更新参数
            theta = theta - learning_rate * grad / len(x_batch)
            # 累加平方误差
            train_loss += np.square(x_batch @ theta - y_batch).sum()
        # 计算训练和测试误差
        train_loss = np.sqrt(train_loss / len(X))
        train_losses.append(train_loss)
        test_loss = np.sqrt(np.square(X_test @ theta - y_test).mean())
        test_losses.append(test_loss)

    # 输出结果，绘制训练曲线
    print('回归系数：', theta)
    return theta, train_losses, test_losses

# 设置迭代次数，学习率与批量大小
num_epoch = 20
learning_rate = 0.01
batch_size = 32
# 设置随机种子
np.random.seed(0)

_, train_losses, test_losses = SGD(num_epoch, learning_rate, batch_size)
    
# 将损失函数关于运行次数的关系制图，可以看到损失函数先一直保持下降，之后趋于平稳
plt.plot(np.arange(num_epoch), train_losses, color='blue', 
    label='train loss')
plt.plot(np.arange(num_epoch), test_losses, color='red', 
    ls='--', label='test loss')
# 由于epoch是整数，这里把图中的横坐标也设置为整数
# 该步骤也可以省略
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel('Epoch')
plt.ylabel('RMSE')
plt.legend()
plt.show()
```

```text
回归系数： [ 0.65357756  0.46682964  0.33885411  0.00720843  0.42751035 -0.00273407]
```

```python
_, loss1, _ = SGD(num_epoch=num_epoch, learning_rate=0.1, 
    batch_size=batch_size)
_, loss2, _ = SGD(num_epoch=num_epoch, learning_rate=0.001, 
    batch_size=batch_size)
plt.plot(np.arange(num_epoch), loss1, color='blue', 
    label='lr=0.1')
plt.plot(np.arange(num_epoch), train_losses, color='red', 
    ls='--', label='lr=0.01')
plt.plot(np.arange(num_epoch), loss2, color='green',
    ls='-.', label='lr=0.001')
plt.xlabel('Epoch')
plt.ylabel('RMSE')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.legend()
plt.show()
```

```text
回归系数： [0.64542258 0.47047873 0.33188398 0.00325404 0.42479699 0.00237965]
回归系数： [0.59247915 0.58561574 0.26554358 0.10173112 0.49435997 0.13108641]
```

```python
_, loss3, _ = SGD(num_epoch=num_epoch, learning_rate=1.5, batch_size=batch_size)
print('最终损失：', loss3[-1])
plt.plot(np.arange(num_epoch), np.log(loss3), color='blue', label='lr=1.5')
plt.xlabel('Epoch')
plt.ylabel('log RMSE')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.legend()
plt.show()
```

```text
回归系数： [ 1.02026986e+76 -1.13520942e+76  9.19402885e+75  5.66309332e+75
 -4.91083973e+75  5.35399839e+75]
最终损失： 5.336762494108163e+77
```

<!-- course-full-migration:hands-on-ml:end -->

<!-- course-full-migration:ml-books:start -->

## 推荐学习资源

- [《Deep Learning》Goodfellow 等](https://www.deeplearningbook.org/)
- [PyTorch 官方文档 —— Loss functions](https://pytorch.org/docs/stable/nn.html#loss-functions)
- [Focal Loss 论文 (arXiv:1708.02002)](https://arxiv.org/abs/1708.02002)
- [SimCLR 论文 (arXiv:2002.05709)](https://arxiv.org/abs/2002.05709)

## 关联技能点

→ `ml-linear`、`math-prob`、`contrastive`、`dl-cnn`、`dl-rnn`、`transformer`
