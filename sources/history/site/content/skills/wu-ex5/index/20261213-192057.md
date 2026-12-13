+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "编程作业5 偏差与方差"
skill_id = "wu-ex5"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "吴恩达机器学习编程作业：编程作业5 偏差与方差，含完整源码与执行输出。"
math = true
+++

# 编程作业5 偏差与方差

# 机器学习练习 5 - 偏差和方差

本章代码涵盖了基于Python的解决方案，用于Coursera机器学习课程的第五个编程练习。 请参考[练习文本](ex5.pdf)了解详细的说明和公式。

代码修改并注释：黄海广，haiguang2000@qq.com

```python
import numpy as np
import scipy.io as sio
import scipy.optimize as opt
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```

```python
def load_data():
    """for ex5
    d['X'] shape = (12, 1)
    pandas has trouble taking this 2d ndarray to construct a dataframe, so I ravel
    the results
    """
    d = sio.loadmat('ex5data1.mat')
    return map(np.ravel, [d['X'], d['y'], d['Xval'], d['yval'], d['Xtest'], d['ytest']])
```

```python
X, y, Xval, yval, Xtest, ytest = load_data()
```

```python
df = pd.DataFrame({'water_level':X, 'flow':y})

sns.lmplot('water_level', 'flow', data=df, fit_reg=False, size=7)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xb896898>

```python
X, Xval, Xtest = [np.insert(x.reshape(x.shape[0], 1), 0, np.ones(x.shape[0]), axis=1) for x in (X, Xval, Xtest)]
```

# 代价函数
<img style="float: left;" src="../img/linear_cost.png">

```python
def cost(theta, X, y):
    """
    X: R(m*n), m records, n features
    y: R(m)
    theta : R(n), linear regression parameters
    """
    m = X.shape[0]

    inner = X @ theta - y  # R(m*1)

    # 1*m @ m*1 = 1*1 in matrix multiplication
    # but you know numpy didn't do transpose in 1d array, so here is just a
    # vector inner product to itselves
    square_sum = inner.T @ inner
    cost = square_sum / (2 * m)

    return cost
```

```python
theta = np.ones(X.shape[1])
cost(theta, X, y)
```

> 输出：
> 303.95152555359761

# 梯度
<img style="float: left;" src="../img/linear_gradient.png">

```python
def gradient(theta, X, y):
    m = X.shape[0]

    inner = X.T @ (X @ theta - y)  # (m,n).T @ (m, 1) -> (n, 1)

    return inner / m
```

```python
gradient(theta, X, y)
```

> 输出：
> array([ -15.30301567,  598.16741084])

# 正则化梯度
<img style="float: left;" src="../img/linear_reg_gradient.png">

```python
def regularized_gradient(theta, X, y, l=1):
    m = X.shape[0]

    regularized_term = theta.copy()  # same shape as theta
    regularized_term[0] = 0  # don't regularize intercept theta

    regularized_term = (l / m) * regularized_term

    return gradient(theta, X, y) + regularized_term
```

```python
regularized_gradient(theta, X, y)
```

> 输出：
> array([ -15.30301567,  598.25074417])

# 拟合数据
> 正则化项 $\lambda=0$

```python
def linear_regression_np(X, y, l=1):
    """linear regression
    args:
        X: feature matrix, (m, n+1) # with incercept x0=1
        y: target vector, (m, )
        l: lambda constant for regularization

    return: trained parameters
    """
    # init theta
    theta = np.ones(X.shape[1])

    # train it
    res = opt.minimize(fun=regularized_cost,
                       x0=theta,
                       args=(X, y, l),
                       method='TNC',
                       jac=regularized_gradient,
                       options={'disp': True})
    return res
```

```python
def regularized_cost(theta, X, y, l=1):
    m = X.shape[0]

    regularized_term = (l / (2 * m)) * np.power(theta[1:], 2).sum()

    return cost(theta, X, y) + regularized_term
```

```python
theta = np.ones(X.shape[0])

final_theta = linear_regression_np(X, y, l=0).get('x')
```

```python
b = final_theta[0] # intercept
m = final_theta[1] # slope

plt.scatter(X[:,1], y, label="Training data")
plt.plot(X[:, 1], X[:, 1]*m + b, label="Prediction")
plt.legend(loc=2)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xb8894e0>

```python
training_cost, cv_cost = [], []
```

1.使用训练集的子集来拟合应模型

2.在计算训练代价和交叉验证代价时，没有用正则化

3.记住使用相同的训练集子集来计算训练代价

```python
m = X.shape[0]
for i in range(1, m+1):
#     print('i={}'.format(i))
    res = linear_regression_np(X[:i, :], y[:i], l=0)
    
    tc = regularized_cost(res.x, X[:i, :], y[:i], l=0)
    cv = regularized_cost(res.x, Xval, yval, l=0)
#     print('tc={}, cv={}'.format(tc, cv))
    
    training_cost.append(tc)
    cv_cost.append(cv)
```

```python
plt.plot(np.arange(1, m+1), training_cost, label='training cost')
plt.plot(np.arange(1, m+1), cv_cost, label='cv cost')
plt.legend(loc=1)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xb9faa20>

这个模型拟合不太好, **欠拟合了**

# 创建多项式特征

```python
def prepare_poly_data(*args, power):
    """
    args: keep feeding in X, Xval, or Xtest
        will return in the same order
    """
    def prepare(x):
        # expand feature
        df = poly_features(x, power=power)

        # normalization
        ndarr = normalize_feature(df).as_matrix()

        # add intercept term
        return np.insert(ndarr, 0, np.ones(ndarr.shape[0]), axis=1)

    return [prepare(x) for x in args]
```

```python
def poly_features(x, power, as_ndarray=False):
    data = {'f{}'.format(i): np.power(x, i) for i in range(1, power + 1)}
    df = pd.DataFrame(data)

    return df.as_matrix() if as_ndarray else df
```

```python
X, y, Xval, yval, Xtest, ytest = load_data()
```

```python
poly_features(X, power=3)
```

> 输出：
>            f1           f2             f3 0  -15.936758   253.980260   -4047.621971 1  -29.152979   849.896197  -24777.006175 2   36.189549  1309.683430   47396.852168 3   37.492187  1405.664111   52701.422173 4  -48.058829  2309.651088 -110999.127750 5   -8.941458    79.949670    -714.866612 6   15.307793   234.328523    3587.052500 7  -34.706266  1204.524887  -41804.560890 8    1.389154     1.929750       2.680720 9  -44.383760  1969.918139  -87432.373590 10   7.013502    49.189211     344.988637 11  22.762749   518.142738   11794.353058

# 准备多项式回归数据
1. 扩展特征到 8阶,或者你需要的阶数
2. 使用 **归一化** 来合并 $x^n$ 
3. don't forget intercept term

```python
def normalize_feature(df):
    """Applies function along input axis(default 0) of DataFrame."""
    return df.apply(lambda column: (column - column.mean()) / column.std())
```

```python
X_poly, Xval_poly, Xtest_poly= prepare_poly_data(X, Xval, Xtest, power=8)
X_poly[:3, :]
```

> 输出：
> array([[  1.00000000e+00,  -3.62140776e-01,  -7.55086688e-01,           1.82225876e-01,  -7.06189908e-01,   3.06617917e-01,          -5.90877673e-01,   3.44515797e-01,  -5.08481165e-01],        [  1.00000000e+00,  -8.03204845e-01,   1.25825266e-03,          -2.47936991e-01,  -3.27023420e-01,   9.33963187e-02,          -4.35817606e-01,   2.55416116e-01,  -4.48912493e-01],        [  1.00000000e+00,   1.37746700e+00,   5.84826715e-01,           1.24976856e+00,   2.45311974e-01,   9.78359696e-01,          -1.21556976e-02,   7.56568484e-01,  -1.70352114e-01]])

# 画出学习曲线
> 首先，我们没有使用正则化，所以 $\lambda=0$

```python
def plot_learning_curve(X, y, Xval, yval, l=0):
    training_cost, cv_cost = [], []
    m = X.shape[0]

    for i in range(1, m + 1):
        # regularization applies here for fitting parameters
        res = linear_regression_np(X[:i, :], y[:i], l=l)

        # remember, when you compute the cost here, you are computing
        # non-regularized cost. Regularization is used to fit parameters only
        tc = cost(res.x, X[:i, :], y[:i])
        cv = cost(res.x, Xval, yval)

        training_cost.append(tc)
        cv_cost.append(cv)

    plt.plot(np.arange(1, m + 1), training_cost, label='training cost')
    plt.plot(np.arange(1, m + 1), cv_cost, label='cv cost')
    plt.legend(loc=1)
```

```python
plot_learning_curve(X_poly, y, Xval_poly, yval, l=0)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xba54748>

你可以看到训练的代价太低了，不真实. 这是 **过拟合**了

# try $\lambda=1$

```python
plot_learning_curve(X_poly, y, Xval_poly, yval, l=1)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xba546d8>


训练代价增加了些，不再是0了。
也就是说我们减轻**过拟合**

# try $\lambda=100$

```python
plot_learning_curve(X_poly, y, Xval_poly, yval, l=100)
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xbb302b0>

太多正则化了.  
变成 **欠拟合**状态

# 找到最佳的 $\lambda$

```python
l_candidate = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
training_cost, cv_cost = [], []
```

```python
for l in l_candidate:
    res = linear_regression_np(X_poly, y, l)
    
    tc = cost(res.x, X_poly, y)
    cv = cost(res.x, Xval_poly, yval)
    
    training_cost.append(tc)
    cv_cost.append(cv)
```

```python
plt.plot(l_candidate, training_cost, label='training')
plt.plot(l_candidate, cv_cost, label='cross validation')
plt.legend(loc=2)

plt.xlabel('lambda')

plt.ylabel('cost')
plt.show()
```

> 输出：
> <matplotlib.figure.Figure at 0xbc4f7f0>

```python
# best cv I got from all those candidates
l_candidate[np.argmin(cv_cost)]
```

> 输出：
> 1

```python
# use test data to compute the cost
for l in l_candidate:
    theta = linear_regression_np(X_poly, y, l).x
    print('test cost(l={}) = {}'.format(l, cost(theta, Xtest_poly, ytest)))
```

> 输出：
> test cost(l=0) = 9.799399498688892 test cost(l=0.001) = 11.054987989655938 test cost(l=0.003) = 11.249198861537238 test cost(l=0.01) = 10.879605199670008 test cost(l=0.03) = 10.022734920552129 test cost(l=0.1) = 8.632060998872074 test cost(l=0.3) = 7.336602384055533 test cost(l=1) = 7.46630349664086 test cost(l=3) = 11.643928200535115 test cost(l=10) = 27.715080216719304

调参后， $\lambda = 0.3$ 是最优选择，这个时候测试代价最小

```python

```
