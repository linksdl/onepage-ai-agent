+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "线性与逻辑回归"
skill_id = "ml-linear"
level = "入门"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 18:38"
version = 3
description = "线性与逻辑回归：线性回归的模型/平方损失/闭式解/SGD、矢量化，softmax 回归做多分类、softmax 与交叉熵、交叉熵等价于最大似然，以及 L1/L2 正则化。以动手学深度学习线性网络章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 线性与逻辑回归

> **等级**：入门 ｜ **子领域**：机器学习 ｜ **技能 ID**：`ml-linear`

## 技能概述

线性回归与逻辑回归（含其多分类推广 softmax 回归）是机器学习的" hello world "，也是理解现代神经网络的钥匙：一个全连接层不加激活就是线性回归，加 sigmoid 就是逻辑回归，加 softmax 就是多分类。动手学深度学习用房价预测讲线性回归、用图像分类讲 softmax 回归，串起了从模型、损失函数、解析解到优化算法的完整闭环。

主线：**定义模型 → 定义损失 → 求解析解或用 SGD 数值求解 → 从回归推广到分类（softmax + 交叉熵）**。

```mermaid
flowchart TD
    A[线性模型 ŷ=Xw+b] -->|回归任务| B[平方损失 MSE]
    B --> C{怎么求 w?}
    C -->|解析解| D[正规方程 w=X⁺y]
    C -->|数值解| E[小批量随机梯度下降 SGD]
    D --> F[线性回归]
    E --> F
    A -->|分类任务: 输出过 softmax| G[ŷ=softmax Xw]
    G --> H[交叉熵损失]
    H --> I[softmax 回归<br/>=多类逻辑回归]
    F --> J[加非线性激活→多层感知机]
    I --> J
```

## 线性回归：模型与损失

设样本特征 $\mathbf{x}\in\mathbb{R}^d$，线性回归假设输出是输入的加权和：

$$\hat y = \mathbf{w}^\top\mathbf{x} + b$$

把 $n$ 个样本堆成设计矩阵 $\mathbf{X}\in\mathbb{R}^{n\times d}$，则 $\hat{\mathbf{y}}=\mathbf{X}\mathbf{w}+b$。衡量预测好坏用**平方损失**：

$$\ell(\mathbf{w},b)=\frac{1}{2n}\sum_{i=1}^n(\hat y^{(i)}-y^{(i)})^2=\frac{1}{2n}\|\hat{\mathbf{y}}-\mathbf{y}\|^2$$

为何用平方损失？从概率视角，若假设噪声服从正态分布 $y=\mathbf{w}^\top\mathbf{x}+b+\epsilon,\ \epsilon\sim N(0,\sigma^2)$，则最大化似然等价于最小化平方误差（文档"正态分布与平方损失"一节）——这把"损失函数的来源"讲清楚了。

## 闭式解与 SGD

**解析解（正规方程）**：平方损失是凸的，令梯度为零可得闭式解 $\mathbf{w}^*=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$（伪逆形式 $\mathbf{X}^+\mathbf{y}$）。但矩阵求逆是 $O(d^3)$，特征维度大或数据在线到来时不实用。

**小批量随机梯度下降（minibatch SGD）**：深度学习的主力优化器。每次抽一个小批量，按梯度反方向更新：

$$\mathbf{w}\gets\mathbf{w}-\eta\frac{1}{|B|}\sum_{i\in B}\nabla_{\mathbf{w}}\ell^{(i)},\qquad b\gets b-\eta\frac{1}{|B|}\sum_{i\in B}\nabla_b\ell^{(i)}$$

$\eta$ 是学习率（超参数，需调），批量大小也是超参数。SGD 每步只算一个批次，代价小、可在线，是训练深度网络的默认方法。文档强调**矢量化**——把整个批量的计算写成一次矩阵运算而非 Python 循环，速度快几个数量级。

## 从回归到分类：softmax 回归

回归预测连续值，分类预测离散类别。多分类用 softmax 回归：每个类别一个线性打分 $o_k=\mathbf{w}_k^\top\mathbf{x}+b_k$，再用 **softmax** 转成概率分布：

$$\hat y_k=\mathrm{softmax}(\mathbf{o})_k=\frac{e^{o_k}}{\sum_j e^{o_j}}$$

softmax 保证输出非负且和为 1，可解释为"属于第 k 类的概率"。数值实现要减最大值 $e^{o_k-\max_j o_j}$ 防止指数溢出。softmax 不改变打分的大小顺序，只是把 logits 压成概率。

## softmax 与交叉熵

分类不用平方损失，而用**交叉熵**：

$$\ell(\mathbf{y},\hat{\mathbf{y}})=-\sum_k y_k\log\hat y_k$$

（one-hot 标签下等于 $-\log\hat y_{y_{\text{true}}}$，即正确类别的负对数概率）。**关键结论：最小化交叉熵 ≡ 最大化模型的最大似然**。推导：似然 $\prod_i \hat y_{y^{(i)}}$，取负对数就是交叉熵——所以分类用交叉熵不是拍脑袋，而是最大似然的必然结果。文档"信息论基础"一节进一步指出交叉熵衡量两个分布差异，$\hat y$ 与真实分布越接近交叉熵越小。

softmax + 交叉熵联立求导有个极优雅的结果：$\partial\ell/\partial o_k=\hat y_k-y_k$（预测概率减真实标签），这也是框架把二者融合成一个算子以获得更好数值稳定性的原因。

## 正则化（补充）

过拟合时给损失加正则项：**L2（岭回归）** $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 让权重整体变小、平滑；**L1（Lasso）** $\lambda\|\mathbf{w}\|_1$ 产生稀疏解、可做特征选择。从贝叶斯看，L2 对应高斯先验、L1 对应拉普拉斯先验（见技能 `math-prob` 的 MAP）。

## 代码

```python
import numpy as np

# 线性回归闭式解
X = np.random.randn(100, 3)
y = X @ np.array([2., -1., 0.5]) + 0.3 + 0.1*np.random.randn(100)
w_closed = np.linalg.pinv(X) @ y      # 解析解

# SGD 数值解
w = np.zeros(3); b = 0.0; lr = 0.05
for _ in range(200):
    idx = np.random.choice(len(X), 16, replace=False)   # 小批量
    Xb, yb = X[idx], y[idx]
    err = Xb @ w + b - yb
    w -= lr * Xb.T @ err / len(idx)
    b -= lr * err.mean()
print(np.allclose(w, w_closed, atol=0.1))   # 接近解析解

# softmax 与交叉熵（稳定版）
def softmax(o):
    e = np.exp(o - o.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
logits = np.array([[2., 1., 0.1]])
p = softmax(logits)
label = 0
loss = -np.log(p[0, label])
```

## 面试追问链

- **Q：线性回归为什么用平方损失？** → 假设高斯噪声时，最大似然 ≡ 最小平方误差。
- **Q：闭式解为什么实践里少用？** → 求逆 $O(d^3)$ 代价大、大规模/在线数据不现实，故用 SGD。
- **Q：学习率和批量大小怎么选？** → 都是超参数，靠验证集调；lr 太大会震荡发散，太小收敛慢。
- **Q：softmax 为什么要减最大值？** → 防止 $e^{o_k}$ 指数溢出，减去 max 不改变结果（分子分母同除）。
- **Q：分类为什么用交叉熵不用 MSE？** → 交叉熵对应最大似然，梯度 $\hat y-y$ 简洁；MSE 配 sigmoid 会出现梯度饱和、学习慢。
- **Q：softmax 回归和逻辑回归关系？** → 逻辑回归是二分类（K=2 的 softmax），softmax 回归是多类推广。
- **Q：L1 和 L2 正则区别？** → L2 平滑收缩、L1 稀疏选择；贝叶斯视角分别是高斯/拉普拉斯先验。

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

## 第6章 逻辑斯谛回归

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 从源文件中读入数据并处理
lines = np.loadtxt('lr_dataset.csv', delimiter=',', dtype=float)
x_total = lines[:, 0:2]
y_total = lines[:, 2]
print('数据集大小：', len(x_total))

# 将得到的数据在二维平面上制图，不同的类别染上不同的颜色以便于观察样本点的分布
pos_index = np.where(y_total == 1)
neg_index = np.where(y_total == 0)
plt.scatter(x_total[pos_index, 0], x_total[pos_index, 1], 
    marker='o', color='coral', s=10)
plt.scatter(x_total[neg_index, 0], x_total[neg_index, 1], 
    marker='x', color='blue', s=10)
plt.xlabel('X1 axis')
plt.ylabel('X2 axis')
plt.show()

# 划分训练集与测试集
np.random.seed(0)
ratio = 0.7
split = int(len(x_total) * ratio)
idx = np.random.permutation(len(x_total))
x_total = x_total[idx]
y_total = y_total[idx]
x_train, y_train = x_total[:split], y_total[:split]
x_test, y_test = x_total[split:], y_total[split:]
```

```text
数据集大小： 1000
```

```python
def acc(y_true, y_pred):
    return np.mean(y_true == y_pred)

def auc(y_true, y_pred):
    # 按预测值从大到小排序，越靠前的样本预测正类概率越大
    idx = np.argsort(y_pred)[::-1]
    y_true = y_true[idx]
    y_pred = y_pred[idx]
    # 把y_pred中不重复的值当作阈值，依次计算FP样本和TP样本数量
    # 由于两个数组已经排序且位置对应，直接从前向后累加即可
    tp = np.cumsum(y_true) 
    fp = np.cumsum(1 - y_true)
    tpr = tp / tp[-1]
    fpr = fp / fp[-1]
    # 依次枚举FPR，计算曲线下的面积
    # 方便起见，给FPR和TPR最开始添加(0,0)
    s = 0.0
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])
    for i in range(1, len(fpr)):
        s += (fpr[i] - fpr[i - 1]) * tpr[i]
    return s
```

```python
# 逻辑斯谛函数
def logistic(z):
    return 1 / (1 + np.exp(-z))

def GD(num_steps, learning_rate, l2_coef):
    # 初始化模型参数
    theta = np.random.normal(size=(X.shape[1],))
    train_losses = []
    test_losses = []
    train_acc = []
    test_acc = []
    train_auc = []
    test_auc = []
    for i in range(num_steps):
        pred = logistic(X @ theta)
        grad = -X.T @ (y_train - pred) + l2_coef * theta
        theta -= learning_rate * grad
        # 记录损失函数
        train_loss = - y_train.T @ np.log(pred) \
                     - (1 - y_train).T @ np.log(1 - pred) \
                     + l2_coef * np.linalg.norm(theta) ** 2 / 2
        train_losses.append(train_loss / len(X))
        test_pred = logistic(X_test @ theta)
        test_loss = - y_test.T @ np.log(test_pred) \
                    - (1 - y_test).T @ np.log(1 - test_pred)
        test_losses.append(test_loss / len(X_test))
        # 记录各个评价指标，阈值采用0.5
        train_acc.append(acc(y_train, pred >= 0.5))
        test_acc.append(acc(y_test, test_pred >= 0.5))
        train_auc.append(auc(y_train, pred))
        test_auc.append(auc(y_test, test_pred))
        
    return theta, train_losses, test_losses, \
    train_acc, test_acc, train_auc, test_auc
```

```python
# 定义梯度下降迭代的次数，学习率，以及L2正则系数
num_steps = 250
learning_rate = 0.002
l2_coef = 1.0
np.random.seed(0)

# 在x矩阵上拼接1
X = np.concatenate([x_train, np.ones((x_train.shape[0], 1))], axis=1)
X_test = np.concatenate([x_test, np.ones((x_test.shape[0], 1))], axis=1) 

theta, train_losses, test_losses, train_acc, test_acc, \
    train_auc, test_auc = GD(num_steps, learning_rate, l2_coef)

# 计算测试集上的预测准确率
y_pred = np.where(logistic(X_test @ theta) >= 0.5, 1, 0)
final_acc = acc(y_test, y_pred)
print('预测准确率：', final_acc)
print('回归系数：', theta)

plt.figure(figsize=(13, 9))
xticks = np.arange(num_steps) + 1
# 绘制训练曲线
plt.subplot(221)
plt.plot(xticks, train_losses, color='blue', label='train loss')
plt.plot(xticks, test_losses, color='red', ls='--', label='test loss')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# 绘制准确率
plt.subplot(222)
plt.plot(xticks, train_acc, color='blue', label='train accuracy')
plt.plot(xticks, test_acc, color='red', ls='--', label='test accuracy')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# 绘制AUC
plt.subplot(223)
plt.plot(xticks, train_auc, color='blue', label='train AUC')
plt.plot(xticks, test_auc, color='red', ls='--', label='test AUC')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel('Epochs')
plt.ylabel('AUC')
plt.legend()

# 绘制模型学到的分隔直线
plt.subplot(224)
plot_x = np.linspace(-1.1, 1.1, 100)
# 直线方程：theta_0 * x_1 + theta_1 * x_2 + theta_2 = 0
plot_y = -(theta[0] * plot_x + theta[2]) / theta[1]
pos_index = np.where(y_total == 1)
neg_index = np.where(y_total == 0)
plt.scatter(x_total[pos_index, 0], x_total[pos_index, 1], 
    marker='o', color='coral', s=10)
plt.scatter(x_total[neg_index, 0], x_total[neg_index, 1], 
    marker='x', color='blue', s=10)
plt.plot(plot_x, plot_y, ls='-.', color='green')
plt.xlim(-1.1, 1.1)
plt.ylim(-1.1, 1.1)
plt.xlabel('X1 axis')
plt.ylabel('X2 axis')
plt.savefig('output_16_1.png')
plt.savefig('output_16_1.pdf')
plt.show()
```

```text
预测准确率： 0.8766666666666667
回归系数： [3.13501827 2.90998799 0.55095127]
```

```python
from sklearn.linear_model import LogisticRegression

# 使用线性模型中的逻辑回归模型在数据集上训练
# 其提供的liblinear优化算法适合在较小数据集上使用
# 默认使用系数为1.0的L2正则化约束
# 其他可选参数请参考官方文档
lr_clf = LogisticRegression(solver='liblinear')
lr_clf.fit(x_train, y_train)
print('回归系数：', lr_clf.coef_[0], lr_clf.intercept_)

# 在数据集上用计算得到的逻辑回归模型进行预测并计算准确度
y_pred = lr_clf.predict(x_test)
print('准确率为：',np.mean(y_pred == y_test))
```

```text
回归系数： [3.14129907 2.91620111] [0.5518978]
准确率为： 0.8766666666666667
```

<!-- course-full-migration:hands-on-ml:end -->

## 推荐学习资源

- [动手学深度学习：线性回归（在线版）](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html)
- [动手学深度学习：softmax 回归（在线版）](https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html)
- [Stanford CS229 机器学习](https://cs229.stanford.edu/)
- [scikit-learn 官方文档](https://scikit-learn.org/stable/)

## 关联技能点

→ `math-prob`、`ml-svm`、`ml-tree`、`ml-cluster`、`metrics`
