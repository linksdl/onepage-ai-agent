+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多元微积分"
skill_id = "math-calc"
level = "入门"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:20"
version = 3
description = "深度学习的微积分地基：导数与数值微分、偏导、梯度向量与常用求导公式、链式法则（反向传播的数学本质）。含梯度下降方向、Taylor/Hessian 延伸与面试追问链。"
math = true
+++

# 多元微积分（深度学习视角）

> **等级**：入门 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-calc`

## 技能概述

微积分有两支：**微分**研究"变化率"，**积分**研究"累积量"。深度学习几乎只用到微分这一支——因为训练模型的本质就是**优化**：调整参数去最小化一个衡量"模型有多糟"的损失函数。导数告诉我们"参数动一点点，损失会变多少"，这是所有优化算法的地基。

需要在心里把两件事分开：

- **优化（optimization）**：让模型拟合已观察到的数据，这是一个可以用微积分求解的数值问题。
- **泛化（generalization）**：让模型在未见过的数据上也表现好，靠的是数学原理 + 工程经验，不是单纯求导能解决的。

一句话串起本节的知识链：**单变量求导 → 多变量偏导 → 把偏导打包成梯度 → 用链式法则拆解复合函数**，最后一步正是神经网络反向传播的数学本质。

```mermaid
flowchart LR
  A[导数 f′ x<br/>瞬时变化率/切线斜率] --> B[偏导数 ∂f/∂xi<br/>固定其他变量]
  B --> C[梯度 ∇f<br/>所有偏导组成的向量]
  C --> D[链式法则<br/>复合函数求导]
  D --> E[反向传播<br/>链式法则在计算图上反复应用]
  C --> F[梯度下降<br/>沿负梯度更新参数]
```

## 导数：从变化率到切线斜率

设 $f:\mathbb{R}\to\mathbb{R}$，若极限存在，$f$ 在 $x$ 处的**导数**定义为

$$
f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
$$

导数存在就称 $f$ 在该点**可微**。它有两个等价的直观解释：

- **瞬时变化率**：把 $h$ 取得极小，差分商 $\frac{f(x+h)-f(x)}{h}$ 趋近的那个数。
- **切线斜率**：$f'(x)$ 是曲线 $y=f(x)$ 在点 $x$ 处切线的斜率。

导数的符号体系很多，它们是同一个东西：

$$
f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx}f(x) = Df(x)
$$

几个常用的求导规则和四则运算法则（$C$ 为常数，$f,g$ 可微）：

| 类别 | 公式 |
| --- | --- |
| 常数 | $D C = 0$ |
| 幂律 | $D x^n = n x^{n-1}$ |
| 指数 / 对数 | $D e^x = e^x$，$D\ln x = 1/x$ |
| 常数相乘 | $(Cf)' = C f'$ |
| 加法 | $(f+g)' = f' + g'$ |
| 乘法 | $(fg)' = f'g + fg'$ |
| 除法 | $\left(\dfrac{f}{g}\right)' = \dfrac{f'g - fg'}{g^2}$ |

例子：对 $f(x)=3x^2-4x$，用幂律和加法法则得 $f'(x)=6x-4$；在 $x=1$ 处导数为 $2$，正是曲线在该点切线的斜率。

## 数值微分：用有限差分逼近导数

当解析导数不好写时，可以用**有限差分**近似定义里的极限。前向差分就是直接套定义：

$$
f'(x) \approx \frac{f(x+h) - f(x)}{h},\quad h \text{ 取一个小正数}
$$

但 $h$ 不是越小越好：$h$ 太大，截断误差大；$h$ 小到接近机器精度，分子 $f(x+h)-f(x)$ 的**舍入误差**会被除以 $h$ 放大。工程上更稳的是**中心差分**，误差从 $O(h)$ 降到 $O(h^2)$：

$$
f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}
$$

这个"数值微分 vs 解析导数"的对照，正是 PyTorch 等框架做**梯度检验（gradient checking）**的原理：用有限差分去验证反向传播算出来的梯度对不对。

## 偏导数：把多元函数降成一元

深度学习里的函数几乎都依赖成千上万个变量。对 $y=f(x_1,\dots,x_n)$，把除 $x_i$ 外的所有变量**临时当作常数**，就得到关于 $x_i$ 的偏导数：

$$
\frac{\partial y}{\partial x_i} = \lim_{h\to 0}\frac{f(x_1,\dots,x_i+h,\dots,x_n) - f(x_1,\dots,x_i,\dots,x_n)}{h}
$$

偏导的记法同样等价：$\dfrac{\partial y}{\partial x_i} = \dfrac{\partial f}{\partial x_i} = f_{x_i} = f_i = D_i f$。计算上的唯一技巧就是"固定其他变量，只对一个变量求导"。

## 梯度：把偏导打包成一个向量

对输入输出为标量的函数 $f:\mathbb{R}^n\to\mathbb{R}$，把它对**所有**变量的偏导拼成一个向量，就是**梯度**：

$$
\nabla_{\mathbf{x}} f(\mathbf{x}) = \left[\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n}\right]^\top
$$

几何意义：梯度指向函数**增长最快**的方向，其模长是那个方向的斜率。所以梯度下降要沿**负梯度**走——这就是参数更新式 $\theta \gets \theta - \eta \nabla_\theta L$ 的来源（$\eta$ 为学习率）。

几个在深度学习里反复出现的向量求导公式（$\mathbf{A}$ 为相应维度的矩阵）：

| 表达式 | 对 $\mathbf{x}$ 的梯度 |
| --- | --- |
| $\mathbf{A}\mathbf{x}$ | $\mathbf{A}^\top$ |
| $\mathbf{x}^\top\mathbf{A}$ | $\mathbf{A}$ |
| $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$（$\mathbf{A}$ 对称时为 $2\mathbf{A}\mathbf{x}$） |
| $\\|\mathbf{x}\\|^2 = \mathbf{x}^\top\mathbf{x}$ | $2\mathbf{x}$ |

对矩阵还有 $\nabla_{\mathbf{X}}\\|\mathbf{X}\\|_F^2 = 2\mathbf{X}$。二次型求导（第三行）在最小二乘、正则项推导里随处可见，值得单独记牢。

## 链式法则：复合函数与反向传播

深层网络是层层复合的函数，直接展开求梯度几乎不可能。**链式法则**让我们把它拆成局部导数的乘积。单变量情形，若 $y=f(u),\ u=g(x)$：

$$
\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}
$$

多元复合函数（$y$ 依赖 $u_1,\dots,u_m$，每个 $u_i$ 又依赖 $x_1,\dots,x_n$）则把各条路径的贡献**求和**：

$$
\frac{\partial y}{\partial x_i} = \sum_{j=1}^{m} \frac{\partial y}{\partial u_j}\frac{\partial u_j}{\partial x_i}
$$

这一条就是**反向传播的数学本质**：神经网络是一张计算图，每个节点只知道自己的局部导数；反向传播从损失出发，沿着图逆向把局部导数按链式法则乘起来、按路径求和，逐层得到每个参数的梯度。理解了链式法则，就理解了"为什么梯度可以高效地从输出反推回每一层"。

## 代码示例：自己实现数值微分与梯度检验

下面用 NumPy 验证上面三条：前向/中心差分求近似导数、解析梯度对照、向量二次型求导。不依赖任何自动微分框架，纯粹把定义写成代码。

```python
import numpy as np

def f(x):                      # 标量函数 f(x)=3x^2-4x
    return 3 * x**2 - 4 * x

def f_prime(x):                # 解析导数 6x-4
    return 6 * x - 4

def numerical_derivative(fn, x, h=1e-4, center=True):
    """中心差分：误差 O(h^2)，比前向差分更稳。"""
    if center:
        return (fn(x + h) - fn(x - h)) / (2 * h)
    return (fn(x + h) - fn(x)) / h

x = 1.0
print(numerical_derivative(f, x), f_prime(x))      # ≈2.0, 2.0

# 梯度检验：比较数值梯度与解析梯度是否接近
def quad(x):                   # f(x)=x^T A x，解析梯度=(A+A^T)x
    return x @ A @ x
A = np.array([[2.0, 1.0], [1.0, 3.0]])
x = np.array([1.0, 2.0])
num_grad = np.array([
    (quad(x + np.eye(2)[i]*1e-5) - quad(x - np.eye(2)[i]*1e-5)) / (2e-5)
    for i in range(2)
])
ana_grad = (A + A.T) @ x
print(np.allclose(num_grad, ana_grad, atol=1e-4))  # True
```

梯度检验的判据就是两者足够接近（$\|\text{数值}-\text{解析}\|$ 极小）。这个技巧在调试自己手写的反向传播时极其好用。

## 概念辨析：导数 / 偏导 / 梯度 / 微分算子

| 概念 | 对象 | 结果 | 一句话 |
| --- | --- | --- | --- |
| 导数 $f'(x)$ | 单变量标量函数 | 标量 | 一维变化率 / 切线斜率 |
| 偏导 $\partial f/\partial x_i$ | 多变量函数 | 标量 | 固定其余变量，只看一个方向 |
| 梯度 $\nabla f$ | 多变量标量函数 | 向量 | 所有偏导打包，指向最速上升 |
| Jacobian | 向量值函数 | 矩阵 | 梯度的推广，逐分量求导 |
| 链式法则 | 复合函数 | 局部导数的乘积/求和 | 反向传播的数学骨架 |

注意：**梯度只对标量输出定义**；当输出也是向量时，导数的推广是 Jacobian 矩阵。这也解释了为什么反向传播常对标量损失调用 `backward()`。

## 面试追问链

- **第一步·定义**：导数的极限定义是什么？几何意义？（瞬时变化率、切线斜率；$h\to0$ 的差分商）
- **第二步·数值**：数值微分 $h$ 是不是越小越好？（不是，太大截断误差大，太小舍入误差被放大；用中心差分 $O(h^2)$）
- **第三步·推广**：多元函数怎么求导？（偏导→固定其他变量；梯度→偏导向量，指向最速上升，故梯度下降走负方向）
- **第四步·核心**：链式法则为什么是反向传播的本质？（复合函数拆成局部导数乘积，多路径求和；计算图上逆向累积）
- **第五步·辨析**：梯度和 Jacobian 区别？（标量输出→梯度向量；向量输出→Jacobian 矩阵）
- **第六步·陷阱**：$f(x)=\|x\|_2$ 在 $x=0$ 处的梯度存在吗？（不存在，范数在原点不可微——这是 L1 正则/稀疏性带来的非光滑性的根源）
- **第七步·延伸**：为什么二阶导数比一阶导数开销大？（Hessian 是 $n\times n$ 矩阵，存储 $O(n^2)$、计算与求逆更贵，故大规模优化多用一阶或拟牛顿近似）

## 常见陷阱

- **梯度方向记反**：梯度是上升方向，下降要取负号；写更新式时符号错了模型直接发散。
- **二次型求导漏项**：$\nabla\, \mathbf{x}^\top\mathbf{A}\mathbf{x}=(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$，只有 $\mathbf{A}$ 对称才能写成 $2\mathbf{A}\mathbf{x}$，别直接写 $2\mathbf{A}\mathbf{x}$。
- **数值微分步长乱选**：用前向差分且 $h$ 极小，舍入误差会毁掉梯度检验；优先中心差分 + 合理 $h$（约 $10^{-4}\sim10^{-5}$）。
- **把非光滑点当光滑**：$\|x\|_1$、$\|x\|_2$、$\max$ 在转折/原点不可微，实际用的是次梯度（subgradient）。

## 延伸：Taylor 展开与 Hessian

把导数继续往上推：一阶 Taylor 展开 $f(x+\Delta)\approx f(x)+f'(x)\Delta$ 是"用切线局部近似函数"；多元情形的一阶梯度下降、二阶的 Hessian 矩阵 $H=\nabla^2 f$（元素为二阶偏导 $H_{ij}=\partial^2 f/\partial x_i\partial x_j$）支撑牛顿法这类二阶优化。拉格朗日乘子与 KKT 条件则处理带约束的优化。这些是后续优化理论的入口，本篇聚焦一阶微积分地基。

<!-- course-full-migration:d2l:calculus -->
## 微积分

在2500年前，古希腊人把一个多边形分成三角形，并把它们的面积相加，才找到计算多边形面积的方法。
为了求出曲线形状（比如圆）的面积，古希腊人在这样的形状上刻内接多边形。
如 下图所示，内接多边形的等长边越多，就越接近圆。
这个过程也被称为*逼近法*（method of exhaustion）。

![用逼近法求圆的面积](https://zh.d2l.ai/img/polygon-circle.svg)

事实上，逼近法就是*积分*（integral calculus）的起源。
2000多年后，微积分的另一支，*微分*（differential calculus）被发明出来。
在微分学最重要的应用是优化问题，即考虑如何把事情做到最好。
正如在 相关章节中讨论的那样，
这种问题在深度学习中是无处不在的。

在深度学习中，我们“训练”模型，不断更新它们，使它们在看到越来越多的数据时变得越来越好。
通常情况下，变得更好意味着最小化一个*损失函数*（loss function），
即一个衡量“模型有多糟糕”这个问题的分数。
最终，我们真正关心的是生成一个模型，它能够在从未见过的数据上表现良好。
但“训练”模型只能将模型与我们实际能看到的数据相拟合。
因此，我们可以将拟合模型的任务分解为两个关键问题：

* *优化*（optimization）：用模型拟合观测数据的过程；
* *泛化*（generalization）：数学原理和实践者的智慧，能够指导我们生成出有效性超出用于训练的数据集本身的模型。

为了帮助读者在后面的章节中更好地理解优化问题和方法，
本节提供了一个非常简短的入门教程，帮助读者快速掌握深度学习中常用的微分知识。

### 导数和微分

我们首先讨论导数的计算，这是几乎所有深度学习优化算法的关键步骤。
在深度学习中，我们通常选择对于模型参数可微的损失函数。
简而言之，对于每个参数，
如果我们把这个参数*增加*或*减少*一个无穷小的量，可以知道损失会以多快的速度增加或减少，

假设我们有一个函数$f: \mathbb{R} \rightarrow \mathbb{R}$，其输入和输出都是标量。
(**如果$f$的*导数*存在，这个极限被定义为**)

(**$$f'(x) = \lim_{h \rightarrow 0} \frac{f(x+h) - f(x)}{h}.$$**)

如果$f'(a)$存在，则称$f$在$a$处是*可微*（differentiable）的。
如果$f$在一个区间内的每个数上都是可微的，则此函数在此区间中是可微的。
我们可以将 上式中的导数$f'(x)$解释为$f(x)$相对于$x$的*瞬时*（instantaneous）变化率。
所谓的瞬时变化率是基于$x$中的变化$h$，且$h$接近$0$。

为了更好地解释导数，让我们做一个实验。
(**定义$u=f(x)=3x^2-4x$**)如下：

```python
%matplotlib inline
from d2l import mxnet as d2l
from matplotlib_inline import backend_inline
from mxnet import np, npx
npx.set_np()

def f(x):
    return 3 * x ** 2 - 4 * x
```

```python
#@tab pytorch
%matplotlib inline
from d2l import torch as d2l
from matplotlib_inline import backend_inline
import numpy as np

def f(x):
    return 3 * x ** 2 - 4 * x
```

```python
#@tab tensorflow
%matplotlib inline
from d2l import tensorflow as d2l
from matplotlib_inline import backend_inline
import numpy as np

def f(x):
    return 3 * x ** 2 - 4 * x
```

```python
#@tab paddle
%matplotlib inline
from d2l import paddle as d2l
from matplotlib_inline import backend_inline
import numpy as np

def f(x):
    return 3 * x ** 2 - 4 * x
```

[**通过令$x=1$并让$h$接近$0$，**] 上式中(**$\frac{f(x+h)-f(x)}{h}$的数值结果接近$2$**)。
虽然这个实验不是一个数学证明，但稍后会看到，当$x=1$时，导数$u'$是$2$。

```python
#@tab all
def numerical_lim(f, x, h):
    return (f(x + h) - f(x)) / h

h = 0.1
for i in range(5):
    print(f'h={h:.5f}, numerical limit={numerical_lim(f, 1, h):.5f}')
    h *= 0.1
```

让我们熟悉一下导数的几个等价符号。
给定$y=f(x)$，其中$x$和$y$分别是函数$f$的自变量和因变量。以下表达式是等价的：

$$f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x) = D_x f(x),$$

其中符号$\frac{d}{dx}$和$D$是*微分运算符*，表示*微分*操作。
我们可以使用以下规则来对常见函数求微分：

* $DC = 0$（$C$是一个常数）
* $Dx^n = nx^{n-1}$（*幂律*（power rule），$n$是任意实数）
* $De^x = e^x$
* $D\ln(x) = 1/x$

为了微分一个由一些常见函数组成的函数，下面的一些法则方便使用。
假设函数$f$和$g$都是可微的，$C$是一个常数，则：

*常数相乘法则*
$$\frac{d}{dx} [Cf(x)] = C \frac{d}{dx} f(x),$$

*加法法则*

$$\frac{d}{dx} [f(x) + g(x)] = \frac{d}{dx} f(x) + \frac{d}{dx} g(x),$$

*乘法法则*

$$\frac{d}{dx} [f(x)g(x)] = f(x) \frac{d}{dx} [g(x)] + g(x) \frac{d}{dx} [f(x)],$$

*除法法则*

$$\frac{d}{dx} \left[\frac{f(x)}{g(x)}\right] = \frac{g(x) \frac{d}{dx} [f(x)] - f(x) \frac{d}{dx} [g(x)]}{[g(x)]^2}.$$

现在我们可以应用上述几个法则来计算$u'=f'(x)=3\frac{d}{dx}x^2-4\frac{d}{dx}x=6x-4$。
令$x=1$，我们有$u'=2$：在这个实验中，数值结果接近$2$，
这一点得到了在本节前面的实验的支持。
当$x=1$时，此导数也是曲线$u=f(x)$切线的斜率。

[**为了对导数的这种解释进行可视化，我们将使用`matplotlib`**]，
这是一个Python中流行的绘图库。
要配置`matplotlib`生成图形的属性，我们需要(**定义几个函数**)。
在下面，`use_svg_display`函数指定`matplotlib`软件包输出svg图表以获得更清晰的图像。

注意，注释`#@save`是一个特殊的标记，会将对应的函数、类或语句保存在`d2l`包中。
因此，以后无须重新定义就可以直接调用它们（例如，`d2l.use_svg_display()`）。

```python
#@tab all
def use_svg_display():  #@save
    """使用svg格式在Jupyter中显示绘图"""
    backend_inline.set_matplotlib_formats('svg')
```

我们定义`set_figsize`函数来设置图表大小。
注意，这里可以直接使用`d2l.plt`，因为导入语句
`from matplotlib import pyplot as plt`已标记为保存到`d2l`包中。

```python
#@tab all
def set_figsize(figsize=(3.5, 2.5)):  #@save
    """设置matplotlib的图表大小"""
    use_svg_display()
    d2l.plt.rcParams['figure.figsize'] = figsize
```

下面的`set_axes`函数用于设置由`matplotlib`生成图表的轴的属性。

```python
#@tab all
#@save
def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend):
    """设置matplotlib的轴"""
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.set_xscale(xscale)
    axes.set_yscale(yscale)
    axes.set_xlim(xlim)
    axes.set_ylim(ylim)
    if legend:
        axes.legend(legend)
    axes.grid()
```

通过这三个用于图形配置的函数，定义一个`plot`函数来简洁地绘制多条曲线，
因为我们需要在整个书中可视化许多曲线。

```python
#@tab all
#@save
def plot(X, Y=None, xlabel=None, ylabel=None, legend=None, xlim=None,
         ylim=None, xscale='linear', yscale='linear',
         fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None):
    """绘制数据点"""
    if legend is None:
        legend = []

    set_figsize(figsize)
    axes = axes if axes else d2l.plt.gca()

    # 如果X有一个轴，输出True
    def has_one_axis(X):
        return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
                and not hasattr(X[0], "__len__"))

    if has_one_axis(X):
        X = [X]
    if Y is None:
        X, Y = [[]] * len(X), X
    elif has_one_axis(Y):
        Y = [Y]
    if len(X) != len(Y):
        X = X * len(Y)
    axes.cla()
    for x, y, fmt in zip(X, Y, fmts):
        if len(x):
            axes.plot(x, y, fmt)
        else:
            axes.plot(y, fmt)
    set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
```

现在我们可以[**绘制函数$u=f(x)$及其在$x=1$处的切线$y=2x-3$**]，
其中系数$2$是切线的斜率。

```python
#@tab all
x = np.arange(0, 3, 0.1)
plot(x, [f(x), 2 * x - 3], 'x', 'f(x)', legend=['f(x)', 'Tangent line (x=1)'])
```

### 偏导数

到目前为止，我们只讨论了仅含一个变量的函数的微分。
在深度学习中，函数通常依赖于许多变量。
因此，我们需要将微分的思想推广到*多元函数*（multivariate function）上。

设$y = f(x_1, x_2, \ldots, x_n)$是一个具有$n$个变量的函数。
$y$关于第$i$个参数$x_i$的*偏导数*（partial derivative）为：

$$ \frac{\partial y}{\partial x_i} = \lim_{h \rightarrow 0} \frac{f(x_1, \ldots, x_{i-1}, x_i+h, x_{i+1}, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}.$$

为了计算$\frac{\partial y}{\partial x_i}$，
我们可以简单地将$x_1, \ldots, x_{i-1}, x_{i+1}, \ldots, x_n$看作常数，
并计算$y$关于$x_i$的导数。
对于偏导数的表示，以下是等价的：

$$\frac{\partial y}{\partial x_i} = \frac{\partial f}{\partial x_i} = f_{x_i} = f_i = D_i f = D_{x_i} f.$$

### 梯度

我们可以连结一个多元函数对其所有变量的偏导数，以得到该函数的*梯度*（gradient）向量。
具体而言，设函数$f:\mathbb{R}^n\rightarrow\mathbb{R}$的输入是
一个$n$维向量$\mathbf{x}=[x_1,x_2,\ldots,x_n]^\top$，并且输出是一个标量。
函数$f(\mathbf{x})$相对于$\mathbf{x}$的梯度是一个包含$n$个偏导数的向量:

$$\nabla_{\mathbf{x}} f(\mathbf{x}) = \bigg[\frac{\partial f(\mathbf{x})}{\partial x_1}, \frac{\partial f(\mathbf{x})}{\partial x_2}, \ldots, \frac{\partial f(\mathbf{x})}{\partial x_n}\bigg]^\top,$$

其中$\nabla_{\mathbf{x}} f(\mathbf{x})$通常在没有歧义时被$\nabla f(\mathbf{x})$取代。

假设$\mathbf{x}$为$n$维向量，在微分多元函数时经常使用以下规则:

* 对于所有$\mathbf{A} \in \mathbb{R}^{m \times n}$，都有$\nabla_{\mathbf{x}} \mathbf{A} \mathbf{x} = \mathbf{A}^\top$
* 对于所有$\mathbf{A} \in \mathbb{R}^{n \times m}$，都有$\nabla_{\mathbf{x}} \mathbf{x}^\top \mathbf{A}  = \mathbf{A}$
* 对于所有$\mathbf{A} \in \mathbb{R}^{n \times n}$，都有$\nabla_{\mathbf{x}} \mathbf{x}^\top \mathbf{A} \mathbf{x}  = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$
* $\nabla_{\mathbf{x}} \|\mathbf{x} \|^2 = \nabla_{\mathbf{x}} \mathbf{x}^\top \mathbf{x} = 2\mathbf{x}$

同样，对于任何矩阵$\mathbf{X}$，都有$\nabla_{\mathbf{X}} \|\mathbf{X} \|_F^2 = 2\mathbf{X}$。
正如我们之后将看到的，梯度对于设计深度学习中的优化算法有很大用处。

### 链式法则

然而，上面方法可能很难找到梯度。
这是因为在深度学习中，多元函数通常是*复合*（composite）的，
所以难以应用上述任何规则来微分这些函数。
幸运的是，链式法则可以被用来微分复合函数。

让我们先考虑单变量函数。假设函数$y=f(u)$和$u=g(x)$都是可微的，根据链式法则：

$$\frac{dy}{dx} = \frac{dy}{du} \frac{du}{dx}.$$

现在考虑一个更一般的场景，即函数具有任意数量的变量的情况。
假设可微分函数$y$有变量$u_1, u_2, \ldots, u_m$，其中每个可微分函数$u_i$都有变量$x_1, x_2, \ldots, x_n$。
注意，$y$是$x_1, x_2， \ldots, x_n$的函数。
对于任意$i = 1, 2, \ldots, n$，链式法则给出：

$$\frac{\partial y}{\partial x_i} = \frac{\partial y}{\partial u_1} \frac{\partial u_1}{\partial x_i} + \frac{\partial y}{\partial u_2} \frac{\partial u_2}{\partial x_i} + \cdots + \frac{\partial y}{\partial u_m} \frac{\partial u_m}{\partial x_i}$$

### 小结

* 微分和积分是微积分的两个分支，前者可以应用于深度学习中的优化问题。
* 导数可以被解释为函数相对于其变量的瞬时变化率，它也是函数曲线的切线的斜率。
* 梯度是一个向量，其分量是多变量函数相对于其所有变量的偏导数。
* 链式法则可以用来微分复合函数。

### 练习

1. 绘制函数$y = f(x) = x^3 - \frac{1}{x}$和其在$x = 1$处切线的图像。
1. 求函数$f(\mathbf{x}) = 3x_1^2 + 5e^{x_2}$的梯度。
1. 函数$f(\mathbf{x}) = \|\mathbf{x}\|_2$的梯度是什么？
1. 尝试写出函数$u = f(x, y, z)$，其中$x = x(a, b)$，$y = y(a, b)$，$z = z(a, b)$的链式法则。

**〔mxnet〕**
[Discussions](https://discuss.d2l.ai/t/1755)

**〔pytorch〕**
[Discussions](https://discuss.d2l.ai/t/1756)

**〔tensorflow〕**
[Discussions](https://discuss.d2l.ai/t/1754)

**〔paddle〕**
[Discussions](https://discuss.d2l.ai/t/11684)

## 推荐学习资源

- [3Blue1Brown：微积分的本质（直观可视化）](https://www.3blue1brown.com/topics/calculus)
- [MIT OCW：多元微积分 18.02](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/)
- [动手学深度学习：微积分（在线版）](https://zh.d2l.ai/chapter_preliminaries/calculus.html)
- [Khan Academy：多元微积分](https://www.khanacademy.org/math/multivariable-calculus)

## 关联技能点

→ `math-linear`、`math-prob`、`math-opt`、`math-info`
