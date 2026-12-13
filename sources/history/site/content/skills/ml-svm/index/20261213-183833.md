+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "支持向量机"
skill_id = "ml-svm"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 18:38"
version = 3
description = "支持向量机：最大间隔与硬/软间隔、对偶问题与拉格朗日、核技巧与常见核函数、SMO 求解、SVR 回归，含完整推导、对比表、代码与面试追问链。"
math = true
+++

# 支持向量机

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`ml-svm`

## 技能概述

支持向量机（SVM）是深度学习流行之前最强的"浅层"分类器之一，至今在小样本、高维、清晰间隔的场景仍有优势。它的核心思想不是"找一个分开两类的超平面"（这样的平面有无穷多个），而是**找间隔最大的那个超平面**——只对少数几个"支撑向量"敏感，因此泛化能力强、不怕维度高。

主线：**最大间隔 → 拉格朗日对偶 → 核技巧处理非线性 → 软间隔容忍噪声 → SMO 高效求解**。

```mermaid
flowchart TD
    A[线性可分<br/>最大间隔超平面] --> B[原始问题<br/>min ½‖w‖² s.t. yᵢwxᵢ+b≥1]
    B -->|拉格朗日对偶| C[对偶问题<br/>只含内积 xᵢ·xⱼ]
    C -->|非线性: 映射到高维| D[核技巧 K xᵢ,xⱼ<br/>隐式高维无需算 φ]
    C -->|有噪声/不可分| E[软间隔 + 松弛变量 ξ<br/>惩罚参数 C]
    D --> F[SMO 求解 α]
    E --> F
    F --> G[分类: sign ΣαᵢyᵢK+b]
    F --> H[SVR: 回归版 ε-不敏感损失]
```

## 最大间隔与原始问题

设训练集 $(\mathbf{x}_i,y_i)$，$y_i\in\{-1,+1\}$。超平面为 $\mathbf{w}^\top\mathbf{x}+b=0$。点到平面的距离为 $|\mathbf{w}^\top\mathbf{x}+b|/\|\mathbf{w}\|$。若要求正确分类的点满足 $y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1$（把两条边界超平面归一化到 ±1），则两类之间的**间隔（margin）**为 $2/\|\mathbf{w}\|$。最大化间隔等价于最小化 $\|\mathbf{w}\|^2$：

$$\min_{\mathbf{w},b}\ \frac{1}{2}\|\mathbf{w}\|^2 \quad \text{s.t.}\quad y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1,\ \forall i$$

这是凸二次规划。注意：间隔只由离超平面最近的几个点决定——这些点就是**支持向量**（对应约束取等号），移动其他点只要不越过边界，解就不变。这解释了 SVM 为何"稀疏"且鲁棒。

## 对偶问题与核技巧

引入拉格朗日乘子 $\alpha_i\ge 0$，对 $\mathbf{w},b$ 求极小、再对 $\alpha$ 求极大，得到对偶问题：

$$\max_{\boldsymbol\alpha}\ \sum_{i=1}^n\alpha_i-\frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j\,\mathbf{x}_i^\top\mathbf{x}_j \quad \text{s.t.}\quad \sum_i\alpha_i y_i=0,\ \alpha_i\ge 0$$

最终分类器 $\hat y=\mathrm{sign}\big(\sum_i \alpha_i y_i\,\mathbf{x}_i^\top\mathbf{x}+b\big)$。**关键观察：数据和算法只通过内积 $\mathbf{x}_i^\top\mathbf{x}_j$ 打交道。** 于是把内积换成核函数 $K(\mathbf{x}_i,\mathbf{x}_j)=\phi(\mathbf{x}_i)^\top\phi(\mathbf{x}_j)$，就等价于先把数据映射到高维特征空间 $\phi$ 再线性分类，却**不用显式计算高维坐标**——这就是核技巧。常用核：

| 核函数 | 形式 | 特点 |
| --- | --- | --- |
| 线性核 | $\mathbf{x}_i^\top\mathbf{x}_j$ | 特征数多、线性可分首选，最快 |
| 多项式核 | $(\gamma\,\mathbf{x}_i^\top\mathbf{x}_j+r)^d$ | 显式阶数 $d$，易过拟合 |
| RBF / 高斯核 | $\exp(-\gamma\|\mathbf{x}_i-\mathbf{x}_j\|^2)$ | 最常用，无穷维映射，$\gamma$ 控制宽度 |
| Sigmoid 核 | $\tanh(\gamma\mathbf{x}_i^\top\mathbf{x}_j+r)$ | 类似神经网络激活，未必正定 |

## 软间隔与正则化

现实数据有噪声、可能线性不可分。引入松弛变量 $\xi_i\ge 0$ 允许个别点违反间隔：

$$\min_{\mathbf{w},b,\boldsymbol\xi}\ \frac{1}{2}\|\mathbf{w}\|^2+C\sum_i\xi_i \quad \text{s.t.}\ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge 1-\xi_i$$

惩罚参数 $C$ 控制"间隔宽度"与"错分容忍"的权衡：**$C$ 大 → 几乎不容错、间隔窄、易过拟合；$C$ 小 → 容忍更多错分、间隔宽、易欠拟合**。这个 $\frac{1}{2}\|\mathbf{w}\|^2$ 项本质就是 L2 正则（见技能 `norm`）。对偶约束相应变为 $0\le\alpha_i\le C$（这就是"盒约束"）。

## SVR：回归版本

SVM 也能做回归（SVR）：目标是在 $\varepsilon$ 容差内拟合，只有预测误差超过 $\varepsilon$ 的点才计损失（$\varepsilon$-不敏感损失），同样用核技巧和对偶求解。它和分类 SVM 的区别只是损失函数与约束形式。

## 代码

```python
from sklearn.svm import SVC, SVR
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=500, n_features=20, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

# RBF 核分类；C 越大越不容错，gamma 越大单样本影响范围越小
clf = SVC(kernel="rbf", C=1.0, gamma="scale")
clf.fit(Xtr, ytr)
print(clf.score(Xte, yte))
print("支持向量数:", clf.n_support_)   # 只有支持向量决定分界面

# SVR 回归
# reg = SVR(kernel="rbf", C=1.0, epsilon=0.1).fit(Xtr, ytr)
```

## 面试追问链

- **Q：SVM 为什么用最大间隔？** → 间隔越大，对训练扰动的容忍越强，泛化界越好（结构风险最小化）。
- **Q：为什么支持向量机叫"向量"机？** → 决策函数只依赖少数支持向量的内积，其他样本不影响结果。
- **Q：为什么要推导对偶问题？** → 对偶把问题变成只含内积的形式，才能自然引入核技巧；且约束更简洁便于 SMO 求解。
- **Q：核技巧的本质是什么？** → 用核函数替代高维特征空间里的内积，隐式升维、避免维度灾难下的显式计算。
- **Q：RBF 核的 $\gamma$ 和 $C$ 怎么调？** → 网格搜索 + 交叉验证；$\gamma$ 大/$C$ 大易过拟合，反之欠拟合。
- **Q：软间隔的 $C$ 是什么含义？** → 错分惩罚，等价于正则强度的倒数；$C\to\infty$ 退化为硬间隔。
- **Q：SVM 和逻辑回归区别？** → LR 输出概率、对所有点敏感、用交叉熵；SVM 只关心支持向量与间隔、输出决策边界。
- **Q：SVM 缺点？** → 大规模样本训练慢（$O(n^2)$ 级）、对缺失值和尺度敏感（需标准化）、概率输出需额外校准。

<!-- course-full-migration:hands-on-ml:start -->
## 第11章 支持向量机

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from tqdm import tqdm, trange

data = np.loadtxt('linear.csv', delimiter=',')
print('数据集大小：', len(data))
x = data[:, :2]
y = data[:, 2]

# 数据集可视化
plt.figure()
plt.scatter(x[y == -1, 0], x[y == -1, 1], color='red', label='y=-1')
plt.scatter(x[y == 1, 0], x[y == 1, 1], color='blue', marker='x', label='y=1')
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.legend()
plt.show()
```

```text
数据集大小： 200
```

```python
def SMO(x, y, ker, C, max_iter):
    '''
    SMO算法
    x，y：样本的值和类别
    ker：核函数，与线性回归中核函数的含义相同
    C：惩罚系数
    max_iter：最大迭代次数
    '''
    # 初始化参数
    m = x.shape[0]
    alpha = np.zeros(m)
        
    # 预先计算所有向量的两两内积，减少重复计算
    K = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            K[i, j] = ker(x[i], x[j])
    
    for l in trange(max_iter):
        # 开始迭代
        for i in range(m):
            # 有m个参数，每一轮迭代中依次更新
            # 固定参数alpha_i与另一个随机参数alpha_j，并且保证i与j不相等
            j = np.random.choice([l for l in range(m) if l != i])
            
            # 用-b/2a更新alpha_i的值
            eta = K[j, j] + K[i, i] - 2 * K[i, j] # 分母
            e_i = np.sum(y * alpha * K[:, i]) - y[i] # 分子
            e_j = np.sum(y * alpha * K[:, j]) - y[j]
            alpha_i = alpha[i] + y[i] * (e_j - e_i) / (eta + 1e-5) # 防止除以0
            zeta = alpha[i] * y[i] + alpha[j] * y[j]

            # 将alpha_i和对应的alpha_j保持在[0,C]区间
            # 0 <= (zeta - y_j * alpha_j) / y_i <= C
            if y[i] == y[j]:
                lower = max(0, zeta / y[i] - C)
                upper = min(C, zeta / y[i])
            else:
                lower = max(0, zeta / y[i])
                upper = min(C, zeta / y[i] + C)
            alpha_i = np.clip(alpha_i, lower, upper)
            alpha_j = (zeta - y[i] * alpha_i) / y[j]
            
            # 更新参数
            alpha[i], alpha[j] = alpha_i, alpha_j

    return alpha
```

```python
# 设置超参数
C = 1e8 # 由于数据集完全线性可分，我们不引入松弛变量
max_iter = 1000
np.random.seed(0)

alpha = SMO(x, y, ker=np.inner, C=C, max_iter=max_iter)
```

```python
# 用alpha计算w，b和支持向量
sup_idx = alpha > 1e-5 # 支持向量的系数不为零
print('支持向量个数：', np.sum(sup_idx))
w = np.sum((alpha[sup_idx] * y[sup_idx]).reshape(-1, 1) * x[sup_idx], axis=0)
wx = x @ w.reshape(-1, 1)
b = -0.5 * (np.max(wx[y == -1]) + np.min(wx[y == 1]))
print('参数：', w, b)

# 绘图
X = np.linspace(np.min(x[:, 0]), np.max(x[:, 0]), 100)
Y = -(w[0] * X + b) / (w[1] + 1e-5)
plt.figure()
plt.scatter(x[y == -1, 0], x[y == -1, 1], color='red', label='y=-1')
plt.scatter(x[y == 1, 0], x[y == 1, 1], marker='x', color='blue', label='y=1')
plt.plot(X, Y, color='black')
# 用圆圈标记出支持向量
plt.scatter(x[sup_idx, 0], x[sup_idx, 1], marker='o', color='none', 
    edgecolor='purple', s=150, label='support vectors')
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.legend()
plt.show()
```

```text
支持向量个数： 6
参数： [-1.0211867   1.66445549] -1.312702097039547
```

```python
data = np.loadtxt('spiral.csv', delimiter=',')
print('数据集大小：', len(data))
x = data[:, :2]
y = data[:, 2]

# 数据集可视化
plt.figure()
plt.scatter(x[y == -1, 0], x[y == -1, 1], color='red', label='y=-1')
plt.scatter(x[y == 1, 0], x[y == 1, 1], marker='x', color='blue', label='y=1')
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.legend()
plt.axis('square')
plt.show()
```

```text
数据集大小： 194
```

```python
# 简单多项式核
def simple_poly_kernel(d):
    def k(x, y): 
        return np.inner(x, y) ** d
    return k

# RBF核
def rbf_kernel(sigma):
    def k(x, y):
        return np.exp(-np.inner(x - y, x - y) / (2.0 * sigma ** 2))
    return k

# 余弦相似度核
def cos_kernel(x, y):
    return np.inner(x, y) / np.linalg.norm(x, 2) / np.linalg.norm(y, 2)

# sigmoid核
def sigmoid_kernel(beta, c):
    def k(x, y):
        return np.tanh(beta * np.inner(x, y) + c)
    return k
```

```python
kernels = [
    simple_poly_kernel(3), 
    rbf_kernel(0.1), 
    cos_kernel, 
    sigmoid_kernel(1, -1)
]
ker_names = ['Poly(3)', 'RBF(0.1)', 'Cos', 'Sigmoid(1,-1)']
C = 1e8
max_iter = 500

# 绘图准备，构造网格
plt.figure()
fig, axs = plt.subplots(2, 2, figsize=(10, 10))
axs = axs.flatten()
cmap = ListedColormap(['coral', 'royalblue'])

# 开始求解 SVM
for i in range(len(kernels)):
    print('核函数：', ker_names[i])
    alpha = SMO(x, y, kernels[i], C=C, max_iter=max_iter)
    sup_idx = alpha > 1e-5 # 支持向量的系数不为零
    sup_x = x[sup_idx] # 支持向量
    sup_y = y[sup_idx]
    sup_alpha = alpha[sup_idx]

    # 用支持向量计算 w^T*x
    def wx(x_new):
        s = 0
        for xi, yi, ai in zip(sup_x, sup_y, sup_alpha):
            s += yi * ai * kernels[i](xi, x_new)
        return s

    # 计算b*
    neg = [wx(xi) for xi in sup_x[sup_y == -1]]
    pos = [wx(xi) for xi in sup_x[sup_y == 1]]
    b = -0.5 * (np.max(neg) + np.min(pos))

    # 构造网格并用 SVM 预测分类
    G = np.linspace(-1.5, 1.5, 100)
    G = np.meshgrid(G, G)
    X = np.array([G[0].flatten(), G[1].flatten()]).T # 转换为每行一个向量的形式
    Y = np.array([wx(xi) + b for xi in X])
    Y[Y < 0] = -1
    Y[Y >= 0] = 1
    Y = Y.reshape(G[0].shape)
    axs[i].contourf(G[0], G[1], Y, cmap=cmap, alpha=0.5)
    # 绘制原数据集的点
    axs[i].scatter(x[y == -1, 0], x[y == -1, 1], color='red', label='y=-1')
    axs[i].scatter(x[y == 1, 0], x[y == 1, 1], marker='x', color='blue', label='y=1')
    axs[i].set_title(ker_names[i])
    axs[i].set_xlabel(r'$x_1$')
    axs[i].set_ylabel(r'$x_2$')
    axs[i].legend()

plt.show()
```

```text
核函数： Poly(3)
```

```text
核函数： RBF(0.1)
```

```text
核函数： Cos
```

```text
核函数： Sigmoid(1,-1)
```

```python
# 从sklearn.svm中导入SVM分类器
from sklearn.svm import SVC

# 定义SVM模型，包括定义使用的核函数与参数信息
model = SVC(kernel='rbf', gamma=50, tol=1e-6)
model.fit(x, y)

# 绘制结果
fig = plt.figure(figsize=(6,6))
G = np.linspace(-1.5, 1.5, 100)
G = np.meshgrid(G, G)
X = np.array([G[0].flatten(), G[1].flatten()]).T # 转换为每行一个向量的形式
Y = model.predict(X)
Y = Y.reshape(G[0].shape)
plt.contourf(G[0], G[1], Y, cmap=cmap, alpha=0.5)
# 绘制原数据集的点
plt.scatter(x[y == -1, 0], x[y == -1, 1], color='red', label='y=-1')
plt.scatter(x[y == 1, 0], x[y == 1, 1], marker='x', color='blue', label='y=1')
plt.xlabel(r'$x_1$')
plt.ylabel(r'$x_2$')
plt.legend()
plt.show()
```

<!-- course-full-migration:hands-on-ml:end -->

## 推荐学习资源

- [斯坦福 CS229 讲义：SVM](https://cs229.stanford.edu/notes2022fall/cs229-notes3.pdf)
- [scikit-learn：支持向量机](https://scikit-learn.org/stable/modules/svm.html)
- [周志华《机器学习》第 6 章 支持向量机](https://book.douban.com/subject/26708119/)

## 关联技能点

→ `ml-linear`、`norm`、`feat-eng`、`ml-tree`

