+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多元微积分"
skill_id = "math-calc"
level = "入门"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [3Blue1Brown：微积分的本质（直观可视化）](https://www.3blue1brown.com/topics/calculus)
- [MIT OCW：多元微积分 18.02](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/)
- [动手学深度学习：微积分（在线版）](https://zh.d2l.ai/chapter_preliminaries/calculus.html)
- [Khan Academy：多元微积分](https://www.khanacademy.org/math/multivariable-calculus)

## 关联技能点

→ `math-linear`、`math-prob`、`math-opt`、`math-info`
