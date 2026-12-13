+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "线性与逻辑回归"
skill_id = "ml-linear"
level = "入门"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [动手学深度学习：线性回归（在线版）](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html)
- [动手学深度学习：softmax 回归（在线版）](https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html)
- [Stanford CS229 机器学习](https://cs229.stanford.edu/)
- [scikit-learn 官方文档](https://scikit-learn.org/stable/)

## 关联技能点

→ `math-prob`、`ml-svm`、`ml-tree`、`ml-cluster`、`metrics`
