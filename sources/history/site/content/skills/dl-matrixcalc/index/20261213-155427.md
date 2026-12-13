+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "矩阵微积分与自动微分"
skill_id = "dl-matrixcalc"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [Dive into Deep Learning —— Automatic Differentiation](https://d2l.ai/chapter_preliminaries/autograd.html)
- [PyTorch 官方文档 —— torch.autograd 工作原理](https://pytorch.org/docs/stable/notes/autograd.html)
- [Jax Autodiff Cookbook（前向/反向模式与高阶导）](https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html)

## 关联技能点

→ `math-linear`、`math-prob`、`math-opt`、`math-info`、`math-calc`
