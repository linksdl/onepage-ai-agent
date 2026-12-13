+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "矩阵微积分与自动微分"
skill_id = "dl-matrixcalc"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:50"
version = 3
description = "矩阵微积分与自动微分：用 Jacobian 理解向量/矩阵求导，链式法则的矩阵形式，前向模式与反向模式 AD 的计算复杂度差异，为何深度学习偏爱反向模式；VJP 与 PyTorch 非标量 backward 的梯度权重、Hessian 与二阶导开销、HVP 双反向技巧。"
math = true
+++

# 矩阵微积分与自动微分

> **等级**：进阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-matrixcalc`

## 技能概述

矩阵微积分回答一个问题：**当输入、输出不再是标量而是向量/矩阵时，“求导”到底是什么**。答案是——导数变成一个 **Jacobian 矩阵**，链式法则变成**矩阵连乘**。而自动微分（AD）正是把这套矩阵运算交给框架自动完成。

对深度学习而言，关键结论只有一个：**损失函数是标量、参数是海量向量**，所以要用**反向模式 AD**——一次反向遍历就能算出标量对全部参数的偏导。理解“为什么要反向”比会背公式更重要。

```mermaid
flowchart TD
    A[向量函数 y=f x] --> B[Jacobian J: m×n<br/>J_ij = ∂y_i/∂x_j]
    B --> C{输出维度}
    C -->|m=1 标量损失| D[反向模式 AD<br/>一次反传得全部 n 个偏导]
    C -->|n 小 m 大| E[前向模式 AD<br/>一次前传得全部 m 个偏导]
    D --> F[VJP: vᵀJ<br/>backward 的梯度权重]
    F --> G[Hessian / 二阶导<br/>HVP 双反向避免显式 n×n]
```

## Jacobian：向量求导的本质

设 $f:\mathbb{R}^n\to\mathbb{R}^m$，输入 $\mathbf{x}=(x_1,\dots,x_n)$，输出 $\mathbf{y}=(y_1,\dots,y_m)$。它的一阶导数是一个 $m\times n$ 矩阵：

$$
\mathbf{J}=\frac{\partial \mathbf{y}}{\partial \mathbf{x}}=
\begin{bmatrix}
\partial y_1/\partial x_1 & \cdots & \partial y_1/\partial x_n\\
\vdots & \ddots & \vdots\\
\partial y_m/\partial x_1 & \cdots & \partial y_m/\partial x_n
\end{bmatrix},\qquad J_{ij}=\frac{\partial y_i}{\partial x_j}
$$

- **标量对向量**（$m=1$）：Jacobian 退化成 $1\times n$ 的行向量，习惯写成同形的**梯度** $\nabla_{\mathbf{x}}y$。
- **向量对向量**（$m,n>1$）：就是完整的矩阵；再高维（如特征图对图像）则是高阶张量。
- **逐元素函数** $y_i=x_i^2$：Jacobian 是对角阵 $\mathrm{diag}(2x_1,\dots,2x_n)$，非对角元为 0。

一个具体例子：$y=2\mathbf{x}^{\top}\mathbf{x}=2\sum_i x_i^2$ 是标量，$\partial y/\partial x_i=4x_i$，故梯度为 $4\mathbf{x}$——这就是自动微分框架验证反向传播正确性的常用样例。

## 链式法则的矩阵形式

若 $ \mathbf{z}=f(\mathbf{y}),\ \mathbf{y}=g(\mathbf{x})$，则复合函数的 Jacobian 等于两段 Jacobian 相乘（维度必须能对齐）：

$$
\frac{\partial \mathbf{z}}{\partial \mathbf{x}}
=\frac{\partial \mathbf{z}}{\partial \mathbf{y}}\cdot\frac{\partial \mathbf{y}}{\partial \mathbf{x}}
\quad\longleftrightarrow\quad
\mathbf{J}_{zx}^{(p\times n)}=\mathbf{J}_{zy}^{(p\times m)}\,\mathbf{J}_{yx}^{(m\times n)}
$$

深度网络就是几十上百个这样的 Jacobian 连乘。反向传播（backprop）本质就是**从损失端开始，把这条乘法链按结合律从右往左乘**，逐层把上游梯度传下去——所以叫“反向”。

## 前向模式 vs 反向模式：为什么深度学习用反向

设 $f:\mathbb{R}^n\to\mathbb{R}^m$，一次“模式”遍历的代价约等于一次前向计算：

| 模式 | 一次遍历算出 | 求完整 Jacobian 需要 | 适合 |
|---|---|---|---|
| **前向模式**（forward/tangent） | Jacobian **一列**（对一个输入方向求导，$Jv$） | $n$ 次（每个输入分量一遍） | $n$ 小、$m$ 大 |
| **反向模式**（reverse/adjoint） | Jacobian **一行**（对一个输出方向求导，$v^{\top}J$） | $m$ 次（每个输出分量一遍） | $m=1$、$n$ 巨大 |

神经网络里损失 $L$ 是**标量**（$m=1$），参数量 $n$ 可达亿级：反向模式**一遍**就得到全部 $\partial L/\partial\theta$（Jacobian 的唯一一行），前向模式则要跑 $n$ 遍。复杂度从 $O(n)$ 降到 $O(1)$ 次遍历，这是反向传播成为训练基石的根本原因。代价是反向模式要保存前向的中间激活（计算图）以供回溯，内存开销换时间开销。

## VJP：backward 里那个梯度权重是什么

反向传播实际传递的不是整行 Jacobian，而是 **VJP（vector-Jacobian product，向量-Jacobian 积）** $\;v^{\top}\mathbf{J}$。这里 $v$ 就是上游传来的梯度，形状与当前输出一致。

- 对**标量** $L$ 调 `backward()`：默认 $v=1$（等价于 $L.\text{backward}()$），得到 $\partial L/\partial\mathbf{x}$。
- 对**非标量** $\mathbf{y}$ 调 `backward(v)`：必须显式给出 $v$，含义是“每个 $y_i$ 对上游的权重”。若只想要各分量偏导之和，传全 1，即 $\mathbf{1}^{\top}\mathbf{J}$——这正是 `y.sum().backward()` 与 `y.backward(torch.ones_like(y))` 等价的原因：

$$
\frac{\partial \sum_i y_i}{\partial x_j}=\sum_i\frac{\partial y_i}{\partial x_j}
=\big(\mathbf{1}^{\top}\mathbf{J}\big)_j
$$

PyTorch 借此避免材料化 $m\times n$ 的完整 Jacobian，只对标量化的损失做一次反向。

## Hessian 与二阶导：开销为何更大

一阶导 $\nabla L$ 是 $n$ 维向量，二阶导——Hessian $\mathbf{H}=\partial^2 L/\partial\mathbf{x}^2$——是 $n\times n$ 矩阵。教材练习常问“为什么二阶导比一阶导开销大”：

1. **遍历次数**：反向模式对标量一遍得到全部一阶导；要对每个一阶导分量再求一遍导得到 Hessian 的一行， naive 需要 $n$ 次反向遍历。
2. **存储**：Hessian 有 $O(n^2)$ 个元素，亿级参数根本存不下。
3. **建图**：二阶导要在“一阶导的计算图”上再建一次图，图规模和常数因子都显著增加。

实用折中是 **HVP（Hessian-vector product）**：不显式构造 $\mathbf{H}$，用“前向穿越 + 反向”的双反向技巧一次算出 $\mathbf{H}v$（常用于牛顿-共轭梯度、二阶优化近似、对抗鲁棒性）：

$$
\mathbf{H}v=\left.\frac{\partial}{\partial t}\nabla L(\mathbf{x}+t v)\right|_{t=0}
$$

## PyTorch 代码

```python
import torch

x = torch.arange(4.0, requires_grad=True)
y = 2 * torch.dot(x, x)          # 标量：y = 2 xᵀx
y.backward()
print(x.grad)                    # 4x，验证了 ∂(2xᵀx)/∂x = 4x

# 非标量：逐元素平方的 Jacobian 是 diag(2x)，用 VJP 取偏导之和
x.grad.zero_()
y = x * x
y.backward(torch.ones_like(y))   # 等价 y.sum().backward() → 1ᵀ·diag(2x) = 2x
print(x.grad)

# HVP：双反向，避免显式 Hessian
x.grad.zero_()
y = (x ** 3).sum()
g, = torch.autograd.grad(y, x, create_graph=True)   # 一阶导，保留图
v = torch.tensor([1.0, 0.0, 0.0, 0.0])
hvp, = torch.autograd.grad(g.dot(v), x)             # H·v
print(hvp)                       # diag(6x)·v = [6*x0, 0, 0, 0]
```

## 常见陷阱与面试追问链

- **Q：`y.backward()` 为什么只能对标量直接调？** → 默认上游梯度是 1，只有标量才能隐式取 1；非标量要给 shape 一致的 $v$（VJP 的左乘向量）。
- **Q：反向模式为什么比前向模式适合深度学习？** → 损失是标量（$m=1$）、参数极多（$n$ 大），反向一遍得全部偏导，$O(1)$ 次遍历 vs 前向的 $O(n)$。
- **Q：`y.sum().backward()` 与 `y.backward(ones)` 为何等价？** → 都是计算 $\mathbf{1}^{\top}\mathbf{J}$，即各输出分量对输入的偏导之和。
- **Q：链式法则在矩阵形式下是什么？** → Jacobian 连乘 $\mathbf{J}_{zx}=\mathbf{J}_{zy}\mathbf{J}_{yx}$，维度必须匹配。
- **Q：为什么二阶导开销大 / 怎么算 Hessian-vector 积？** → Hessian 是 $n\times n$、需 $n$ 次反向、内存 $O(n^2)$；用双反向的 HVP 避开显式矩阵。
- **Q：反向传播 = 自动微分吗？** → 反向传播是反向模式 AD 在神经网络上的具体实现；AD  subsystem 更一般（还有前向模式、高阶导）。

<!-- course-full-migration:d2l:backprop -->
## 前向传播、反向传播和计算图

我们已经学习了如何用小批量随机梯度下降训练模型。
然而当实现该算法时，我们只考虑了通过*前向传播*（forward propagation）所涉及的计算。
在计算梯度时，我们只调用了深度学习框架提供的反向传播函数，而不知其所以然。

梯度的自动计算（自动微分）大大简化了深度学习算法的实现。
在自动微分之前，即使是对复杂模型的微小调整也需要手工重新计算复杂的导数，
学术论文也不得不分配大量页面来推导更新规则。
本节将通过一些基本的数学和计算图，
深入探讨*反向传播*的细节。
首先，我们将重点放在带权重衰减（$L_2$正则化）的单隐藏层多层感知机上。

### 前向传播

*前向传播*（forward propagation或forward pass）
指的是：按顺序（从输入层到输出层）计算和存储神经网络中每层的结果。

我们将一步步研究单隐藏层神经网络的机制，
为了简单起见，我们假设输入样本是 $\mathbf{x}\in \mathbb{R}^d$，
并且我们的隐藏层不包括偏置项。
这里的中间变量是：

$$\mathbf{z}= \mathbf{W}^{(1)} \mathbf{x},$$

其中$\mathbf{W}^{(1)} \in \mathbb{R}^{h \times d}$
是隐藏层的权重参数。
将中间变量$\mathbf{z}\in \mathbb{R}^h$通过激活函数$\phi$后，
我们得到长度为$h$的隐藏激活向量：

$$\mathbf{h}= \phi (\mathbf{z}).$$

隐藏变量$\mathbf{h}$也是一个中间变量。
假设输出层的参数只有权重$\mathbf{W}^{(2)} \in \mathbb{R}^{q \times h}$，
我们可以得到输出层变量，它是一个长度为$q$的向量：

$$\mathbf{o}= \mathbf{W}^{(2)} \mathbf{h}.$$

假设损失函数为$l$，样本标签为$y$，我们可以计算单个数据样本的损失项，

$$L = l(\mathbf{o}, y).$$

根据$L_2$正则化的定义，给定超参数$\lambda$，正则化项为

$$s = \frac{\lambda}{2} \left(\|\mathbf{W}^{(1)}\|_F^2 + \|\mathbf{W}^{(2)}\|_F^2\right),$$

其中矩阵的Frobenius范数是将矩阵展平为向量后应用的$L_2$范数。
最后，模型在给定数据样本上的正则化损失为：

$$J = L + s.$$

在下面的讨论中，我们将$J$称为*目标函数*（objective function）。

### 前向传播计算图

绘制*计算图*有助于我们可视化计算中操作符和变量的依赖关系。
 下图 是与上述简单网络相对应的计算图，
 其中正方形表示变量，圆圈表示操作符。
 左下角表示输入，右上角表示输出。
 注意显示数据流的箭头方向主要是向右和向上的。

![前向传播的计算图](/img/d2l/forward.svg)

### 反向传播

*反向传播*（backward propagation或backpropagation）指的是计算神经网络参数梯度的方法。
简言之，该方法根据微积分中的*链式规则*，按相反的顺序从输出层到输入层遍历网络。
该算法存储了计算某些参数梯度时所需的任何中间变量（偏导数）。
假设我们有函数$\mathsf{Y}=f(\mathsf{X})$和$\mathsf{Z}=g(\mathsf{Y})$，
其中输入和输出$\mathsf{X}, \mathsf{Y}, \mathsf{Z}$是任意形状的张量。
利用链式法则，我们可以计算$\mathsf{Z}$关于$\mathsf{X}$的导数

$$\frac{\partial \mathsf{Z}}{\partial \mathsf{X}} = \text{prod}\left(\frac{\partial \mathsf{Z}}{\partial \mathsf{Y}}, \frac{\partial \mathsf{Y}}{\partial \mathsf{X}}\right).$$

在这里，我们使用$\text{prod}$运算符在执行必要的操作（如换位和交换输入位置）后将其参数相乘。
对于向量，这很简单，它只是矩阵-矩阵乘法。
对于高维张量，我们使用适当的对应项。
运算符$\text{prod}$指代了所有的这些符号。

回想一下，在计算图 下图中的单隐藏层简单网络的参数是
$\mathbf{W}^{(1)}$和$\mathbf{W}^{(2)}$。
反向传播的目的是计算梯度$\partial J/\partial \mathbf{W}^{(1)}$和
$\partial J/\partial \mathbf{W}^{(2)}$。
为此，我们应用链式法则，依次计算每个中间变量和参数的梯度。
计算的顺序与前向传播中执行的顺序相反，因为我们需要从计算图的结果开始，并朝着参数的方向努力。第一步是计算目标函数$J=L+s$相对于损失项$L$和正则项$s$的梯度。

$$\frac{\partial J}{\partial L} = 1 \; \text{and} \; \frac{\partial J}{\partial s} = 1.$$

接下来，我们根据链式法则计算目标函数关于输出层变量$\mathbf{o}$的梯度：

$$
\frac{\partial J}{\partial \mathbf{o}}
= \text{prod}\left(\frac{\partial J}{\partial L}, \frac{\partial L}{\partial \mathbf{o}}\right)
= \frac{\partial L}{\partial \mathbf{o}}
\in \mathbb{R}^q.
$$

接下来，我们计算正则化项相对于两个参数的梯度：

$$\frac{\partial s}{\partial \mathbf{W}^{(1)}} = \lambda \mathbf{W}^{(1)}
\; \text{and} \;
\frac{\partial s}{\partial \mathbf{W}^{(2)}} = \lambda \mathbf{W}^{(2)}.$$

现在我们可以计算最接近输出层的模型参数的梯度
$\partial J/\partial \mathbf{W}^{(2)} \in \mathbb{R}^{q \times h}$。
使用链式法则得出：

$$\frac{\partial J}{\partial \mathbf{W}^{(2)}}= \text{prod}\left(\frac{\partial J}{\partial \mathbf{o}}, \frac{\partial \mathbf{o}}{\partial \mathbf{W}^{(2)}}\right) + \text{prod}\left(\frac{\partial J}{\partial s}, \frac{\partial s}{\partial \mathbf{W}^{(2)}}\right)= \frac{\partial J}{\partial \mathbf{o}} \mathbf{h}^\top + \lambda \mathbf{W}^{(2)}.$$

为了获得关于$\mathbf{W}^{(1)}$的梯度，我们需要继续沿着输出层到隐藏层反向传播。
关于隐藏层输出的梯度$\partial J/\partial \mathbf{h} \in \mathbb{R}^h$由下式给出：

$$
\frac{\partial J}{\partial \mathbf{h}}
= \text{prod}\left(\frac{\partial J}{\partial \mathbf{o}}, \frac{\partial \mathbf{o}}{\partial \mathbf{h}}\right)
= {\mathbf{W}^{(2)}}^\top \frac{\partial J}{\partial \mathbf{o}}.
$$

由于激活函数$\phi$是按元素计算的，
计算中间变量$\mathbf{z}$的梯度$\partial J/\partial \mathbf{z} \in \mathbb{R}^h$
需要使用按元素乘法运算符，我们用$\odot$表示：

$$
\frac{\partial J}{\partial \mathbf{z}}
= \text{prod}\left(\frac{\partial J}{\partial \mathbf{h}}, \frac{\partial \mathbf{h}}{\partial \mathbf{z}}\right)
= \frac{\partial J}{\partial \mathbf{h}} \odot \phi'\left(\mathbf{z}\right).
$$

最后，我们可以得到最接近输入层的模型参数的梯度
$\partial J/\partial \mathbf{W}^{(1)} \in \mathbb{R}^{h \times d}$。
根据链式法则，我们得到：

$$
\frac{\partial J}{\partial \mathbf{W}^{(1)}}
= \text{prod}\left(\frac{\partial J}{\partial \mathbf{z}}, \frac{\partial \mathbf{z}}{\partial \mathbf{W}^{(1)}}\right) + \text{prod}\left(\frac{\partial J}{\partial s}, \frac{\partial s}{\partial \mathbf{W}^{(1)}}\right)
= \frac{\partial J}{\partial \mathbf{z}} \mathbf{x}^\top + \lambda \mathbf{W}^{(1)}.
$$

### 训练神经网络

在训练神经网络时，前向传播和反向传播相互依赖。
对于前向传播，我们沿着依赖的方向遍历计算图并计算其路径上的所有变量。
然后将这些用于反向传播，其中计算顺序与计算图的相反。

以上述简单网络为例：一方面，在前向传播期间计算正则项
 上式取决于模型参数$\mathbf{W}^{(1)}$和
$\mathbf{W}^{(2)}$的当前值。
它们是由优化算法根据最近迭代的反向传播给出的。
另一方面，反向传播期间参数 上式的梯度计算，
取决于由前向传播给出的隐藏变量$\mathbf{h}$的当前值。

因此，在训练神经网络时，在初始化模型参数后，
我们交替使用前向传播和反向传播，利用反向传播给出的梯度来更新模型参数。
注意，反向传播重复利用前向传播中存储的中间值，以避免重复计算。
带来的影响之一是我们需要保留中间值，直到反向传播完成。
这也是训练比单纯的预测需要更多的内存（显存）的原因之一。
此外，这些中间值的大小与网络层的数量和批量的大小大致成正比。
因此，使用更大的批量来训练更深层次的网络更容易导致*内存不足*（out of memory）错误。

### 小结

* 前向传播在神经网络定义的计算图中按顺序计算和存储中间变量，它的顺序是从输入层到输出层。
* 反向传播按相反的顺序（从输出层到输入层）计算和存储神经网络的中间变量和参数的梯度。
* 在训练深度学习模型时，前向传播和反向传播是相互依赖的。
* 训练比预测需要更多的内存。

### 练习

1. 假设一些标量函数$\mathbf{X}$的输入$\mathbf{X}$是$n \times m$矩阵。$f$相对于$\mathbf{X}$的梯度维数是多少？
1. 向本节中描述的模型的隐藏层添加偏置项（不需要在正则化项中包含偏置项）。
    1. 画出相应的计算图。
    1. 推导正向和反向传播方程。
1. 计算本节所描述的模型，用于训练和预测的内存占用。
1. 假设想计算二阶导数。计算图发生了什么？预计计算需要多长时间？
1. 假设计算图对当前拥有的GPU来说太大了。
    1. 请试着把它划分到多个GPU上。
    1. 与小批量训练相比，有哪些优点和缺点？

[Discussions](https://discuss.d2l.ai/t/5769)

## 推荐学习资源

- [Dive into Deep Learning —— Automatic Differentiation](https://d2l.ai/chapter_preliminaries/autograd.html)
- [PyTorch 官方文档 —— torch.autograd 工作原理](https://pytorch.org/docs/stable/notes/autograd.html)
- [Jax Autodiff Cookbook（前向/反向模式与高阶导）](https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html)

## 关联技能点

→ `math-linear`、`math-prob`、`math-opt`、`math-info`、`math-calc`
