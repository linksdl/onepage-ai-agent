+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PyTorch autograd"
skill_id = "pt-autograd"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:21"
version = 3
description = "PyTorch autograd：计算图如何动态构建、requires_grad 与叶子张量、backward 的标量前提与梯度累积、detach 分离子图、no_grad/inference_mode 关梯度、非标量反向传播与钩子。以动手学深度学习的自动微分一节为准，含公式、计算图、代码与面试追问链。"
math = true
+++

# PyTorch autograd

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`pt-autograd`

## 技能概述

`autograd` 是 PyTorch 的**自动微分引擎**。它的核心工作只有两件：**在前向计算的同时动态构建一张计算图**，并在调用 `backward()` 时沿这张图反向遍历，**自动填充每个参数的梯度**。开发者因此只需写前向逻辑，不必手工推导、手写反向传播——这是现代深度学习框架最根本的能力。

理解 autograd 抓住三个关键词：**动态图**（每次前向现搭、可随控制流变化）、**叶子张量**（真正需要梯度、梯度真正落地的变量）、**梯度累积**（默认不清零，反复 backward 会叠加）。

```mermaid
flowchart LR
    subgraph 前向[前向：动态建图]
        X[x 叶子<br/>requires_grad=True] --> MUL1[×]
        W[w 叶子] --> MUL1
        MUL1 --> ADD[+ b]
        B[b 叶子] --> ADD
        ADD --> Y[y 非叶子]
    end
    subgraph 反向[反向：backward]
        ADD -.-> MUL1
        ADD -.-> B
        MUL1 -.-> X
        MUL1 -.-> W
    end
    Y --> L[loss L]
    L -.->|∂L/∂y=1| ADD
    X -.-> GX[x.grad]
    W -.-> GW[w.grad]
    B -.-> GB[b.grad]
    style X fill:#ffe6e6
    style W fill:#ffe6e6
    style B fill:#ffe6e6
```

## 计算图：动态构建

PyTorch 用的是**动态计算图（define-by-run）**：每一次前向运算都会即时在内存里记录一个 `Function` 节点，把输入和输出连起来。图在 `backward()` 之后默认被释放，下一次前向重建。这与早期 TensorFlow 1.x 的静态图（先定义、后 `Session.run`）相反——动态图让 Python 的 `if`/`while` 控制流能直接参与建模，调试也更直观。

只有参与运算的张量 `requires_grad=True` 时，围绕它的子图才会被记录。标量函数对向量的梯度是与该向量同形的向量，存在 `.grad` 里。

## 三个核心操作

**1. requires_grad 与叶子张量**
`x.requires_grad_(True)` 打开梯度追踪（等价于创建时传入 `requires_grad=True`）。模型参数默认就是叶子张量且需要梯度；由运算产生的张量是**非叶子**，它们的梯度默认不保留（`retain_grad()` 才留）。

**2. backward 与梯度累积**
对**标量**调用 `y.backward()`，等价于把上游梯度设为 1 再反向。PyTorch **默认累加梯度而不清零**——因为参数常被反复更新、梯度需叠加。所以训练循环里必须每步 `optimizer.zero_grad()`，否则梯度会越滚越大。这个设计不是 bug，而是为了支持梯度累积（accumulation）这类技巧。

对**非标量**调用 `backward()` 必须显式传 `gradient` 参数（形状与自身一致），告诉引擎"每个元素对上游的贡献权重"。若只想求各分量偏导之和，传全 1（即 `y.sum().backward()`，等价于 `y.backward(torch.ones_like(y))`）。

**3. detach 分离计算**
`u = y.detach()` 返回一个与 `y` 同值、但**从计算图中剥离**的新张量：梯度不再沿 `u` 回传到产生 `y` 的那段图。经典用途是——算 `z = u * x` 对 `x` 的梯度，但把 `y = x²` 当常数处理，此时结果是 `u`（即 `x²`），而不是 `∂(x³)/∂x = 3x²`。迁移学习里冻结特征提取器、实现 stop-gradient 技巧都靠它。

## 梯度模式的数学视角

设前向是复合函数 $y = f(x)$，autograd 用**反向模式自动微分（reverse-mode AD）**高效计算向量-标量函数的梯度。对中间变量 $v_i$，按链式法则累积伴随量：

$$\bar{v}_j = \sum_{i:\,v_j \in \mathrm{parents}(v_i)} \bar{v}_i \cdot \frac{\partial v_i}{\partial v_j}$$

其中 $\bar{v}=\partial L/\partial v$ 就是存在 `.grad` 里的东西。反向模式的威力在于：对 $f:\mathbb{R}^n\to\mathbb{R}$，**一次反向遍历就能算出全部 $n$ 个偏导**，而前向模式要跑 $n$ 遍——这正是神经网络（参数极多、损失是标量）训练偏爱反向模式的原因。数学细节见技能 `dl-matrixcalc`。

## no_grad / inference_mode：关掉图

推理时不需要梯度，构建计算图纯属浪费内存和时间。两种关闭方式：

| 方式 | 行为 | 适用场景 |
|---|---|---|
| `torch.no_grad()` | 停止记录梯度，结果 `requires_grad=False` | 通用推理、评估 |
| `torch.inference_mode()` | 更激进（禁止后续原地写、版本计数优化），更快 | 纯推理，结果不参与训练 |
| `tensor.detach()` | 只把一个张量剥离出图，局部使用 | 冻结某分支、stop-gradient |

## 控制流也能求导

动态图最大的红利：即使函数的计算图依赖 Python 控制流（循环次数、if 分支由输入值决定），autograd 依然能正确求导——因为图是"按实际执行路径"现搭的。例如一个 `while` 循环迭代次数取决于输入范数，反向时会沿着**实际执行的那条路径**回传，这正是静态图难以做到的。

## PyTorch 代码（对应文档示例）

```python
import torch

# 1) 标量求导：y = 2 xᵀx 对 x 的梯度应为 4x
x = torch.arange(4.0, requires_grad=True)
y = 2 * torch.dot(x, x)
y.backward()
print(x.grad)               # tensor([0., 4., 8., 12.]) == 4*x
print(torch.equal(x.grad, 4*x))

# 2) 梯度累积：backward 默认累加，必须手动清零
x.grad.zero_()              # 关键！
y = x.sum()
y.backward()
print(x.grad)               # tensor([1., 1., 1., 1.])

# 3) 非标量反向传播：y=x*x 是向量，需给权重
x.grad.zero_()
y = x * x
y.backward(torch.ones_like(y))   # 等价于 y.sum().backward()
print(x.grad)               # tensor([0., 2., 4., 6.]) == 2x

# 4) detach 分离：把 y=x² 当常数，z=u*x 对 x 求导得 u=x²
x.grad.zero_()
y = x * x
u = y.detach()
z = u * x
z.sum().backward()
print(x.grad)               # x²，而不是 3x²

# 5) 推理时关闭梯度
with torch.no_grad():
    y_eval = model(x)
with torch.inference_mode():
    y_eval = model(x)
```

## 常见陷阱与面试追问链

- **Q：为什么 `backward()` 前要 `zero_grad()`？** → 梯度默认累积不清零，为支持 accumulation；不清会导致梯度叠加、训练发散。
- **Q：对非标量 `backward()` 报错怎么办？** → 传 `gradient` 参数（权重向量），或先 `.sum()` 转成标量——本质都是给每个分量指定上游梯度。
- **Q：`detach()` 和 `no_grad()` 区别？** → detach 局部剥离单个张量出图；no_grad 是上下文，整段计算都不记录图。
- **Q：`x.grad` 为什么默认 None / 非叶子没有 grad？** → 只有 `requires_grad=True` 的叶子张量在 backward 后填充 `.grad`；非叶子默认不保留，需 `retain_grad()`。
- **Q：动态图 vs 静态图？** → 动态图每次前向现搭、支持 Python 控制流、易调试（PyTorch）；静态图先定义后执行、便于优化部署（TF1.x/TensorRT）。
- **Q：梯度检查（gradcheck）怎么做？** → 用有限差分数值梯度对比解析梯度，`torch.autograd.gradcheck`，验证自定义 op 的反向是否正确。

<!-- course-full-migration:d2l:autograd -->
## 自动微分

正如 相关章节中所说，求导是几乎所有深度学习优化算法的关键步骤。
虽然求导的计算很简单，只需要一些基本的微积分。
但对于复杂的模型，手工进行更新是一件很痛苦的事情（而且经常容易出错）。

深度学习框架通过自动计算导数，即*自动微分*（automatic differentiation）来加快求导。
实际中，根据设计好的模型，系统会构建一个*计算图*（computational graph），
来跟踪计算是哪些数据通过哪些操作组合起来产生输出。
自动微分使系统能够随后反向传播梯度。
这里，*反向传播*（backpropagate）意味着跟踪整个计算图，填充关于每个参数的偏导数。

### 一个简单的例子

作为一个演示例子，(**假设我们想对函数$y=2\mathbf{x}^{\top}\mathbf{x}$关于列向量$\mathbf{x}$求导**)。
首先，我们创建变量`x`并为其分配一个初始值。

```python
from mxnet import autograd, np, npx
npx.set_np()

x = np.arange(4.0)
x
```

```python
#@tab pytorch
import torch

x = torch.arange(4.0)
x
```

```python
#@tab tensorflow
import tensorflow as tf

x = tf.range(4, dtype=tf.float32)
x
```

```python
#@tab paddle
import warnings
warnings.filterwarnings(action='ignore')
import paddle

x = paddle.arange(4, dtype='float32')
x
```

[**在我们计算$y$关于$\mathbf{x}$的梯度之前，需要一个地方来存储梯度。**]
重要的是，我们不会在每次对一个参数求导时都分配新的内存。
因为我们经常会成千上万次地更新相同的参数，每次都分配新的内存可能很快就会将内存耗尽。
注意，一个标量函数关于向量$\mathbf{x}$的梯度是向量，并且与$\mathbf{x}$具有相同的形状。

```python
# 通过调用attach_grad来为一个张量的梯度分配内存
x.attach_grad()
# 在计算关于x的梯度后，将能够通过'grad'属性访问它，它的值被初始化为0
x.grad
```

```python
#@tab pytorch
x.requires_grad_(True)  # 等价于x=torch.arange(4.0,requires_grad=True)
x.grad  # 默认值是None
```

```python
#@tab tensorflow
x = tf.Variable(x)
```

```python
#@tab paddle
x = paddle.to_tensor(x, stop_gradient=False)
x.grad  # 默认值是None
```

(**现在计算$y$。**)

```python
# 把代码放到autograd.record内，以建立计算图
with autograd.record():
    y = 2 * np.dot(x, x)
y
```

```python
#@tab pytorch
y = 2 * torch.dot(x, x)
y
```

```python
#@tab tensorflow
# 把所有计算记录在磁带上
with tf.GradientTape() as t:
    y = 2 * tf.tensordot(x, x, axes=1)
y
```

```python
#@tab paddle
y = 2 * paddle.dot(x, x)
y
```

`x`是一个长度为4的向量，计算`x`和`x`的点积，得到了我们赋值给`y`的标量输出。
接下来，[**通过调用反向传播函数来自动计算`y`关于`x`每个分量的梯度**]，并打印这些梯度。

```python
y.backward()
x.grad
```

```python
#@tab pytorch
y.backward()
x.grad
```

```python
#@tab tensorflow
x_grad = t.gradient(y, x)
x_grad
```

```python
#@tab paddle
y.backward()
x.grad
```

函数$y=2\mathbf{x}^{\top}\mathbf{x}$关于$\mathbf{x}$的梯度应为$4\mathbf{x}$。
让我们快速验证这个梯度是否计算正确。

```python
x.grad == 4 * x
```

```python
#@tab pytorch
x.grad == 4 * x
```

```python
#@tab tensorflow
x_grad == 4 * x
```

```python
#@tab paddle
x.grad == 4 * x
```

[**现在计算`x`的另一个函数。**]

```python
with autograd.record():
    y = x.sum()
y.backward()
x.grad  # 被新计算的梯度覆盖
```

```python
#@tab pytorch
# 在默认情况下，PyTorch会累积梯度，我们需要清除之前的值
x.grad.zero_()
y = x.sum()
y.backward()
x.grad
```

```python
#@tab tensorflow
with tf.GradientTape() as t:
    y = tf.reduce_sum(x)
t.gradient(y, x)  # 被新计算的梯度覆盖
```

```python
#@tab paddle
# 在默认情况下，PaddlePaddle会累积梯度，我们需要清除之前的值
x.clear_gradient()
y = paddle.sum(x)
y.backward()
x.grad
```

### 非标量变量的反向传播

当`y`不是标量时，向量`y`关于向量`x`的导数的最自然解释是一个矩阵。
对于高阶和高维的`y`和`x`，求导的结果可以是一个高阶张量。

然而，虽然这些更奇特的对象确实出现在高级机器学习中（包括[**深度学习中**]），
但当调用向量的反向计算时，我们通常会试图计算一批训练样本中每个组成部分的损失函数的导数。
这里(**，我们的目的不是计算微分矩阵，而是单独计算批量中每个样本的偏导数之和。**)

```python
# 当对向量值变量y（关于x的函数）调用backward时，将通过对y中的元素求和来创建
# 一个新的标量变量。然后计算这个标量变量相对于x的梯度
with autograd.record():
    y = x * x  # y是一个向量
y.backward()
x.grad  # 等价于y=sum(x*x)
```

```python
#@tab pytorch
# 对非标量调用backward需要传入一个gradient参数，该参数指定微分函数关于self的梯度。
# 本例只想求偏导数的和，所以传递一个1的梯度是合适的
x.grad.zero_()
y = x * x
# 等价于y.backward(torch.ones(len(x)))
y.sum().backward()
x.grad
```

```python
#@tab tensorflow
with tf.GradientTape() as t:
    y = x * x
t.gradient(y, x)  # 等价于y=tf.reduce_sum(x*x)
```

```python
#@tab paddle
x.clear_gradient()
y = x * x
paddle.sum(y).backward() 
x.grad
```

### 分离计算

有时，我们希望[**将某些计算移动到记录的计算图之外**]。
例如，假设`y`是作为`x`的函数计算的，而`z`则是作为`y`和`x`的函数计算的。
想象一下，我们想计算`z`关于`x`的梯度，但由于某种原因，希望将`y`视为一个常数，
并且只考虑到`x`在`y`被计算后发挥的作用。

这里可以分离`y`来返回一个新变量`u`，该变量与`y`具有相同的值，
但丢弃计算图中如何计算`y`的任何信息。
换句话说，梯度不会向后流经`u`到`x`。
因此，下面的反向传播函数计算`z=u*x`关于`x`的偏导数，同时将`u`作为常数处理，
而不是`z=x*x*x`关于`x`的偏导数。

```python
with autograd.record():
    y = x * x
    u = y.detach()
    z = u * x
z.backward()
x.grad == u
```

```python
#@tab pytorch
x.grad.zero_()
y = x * x
u = y.detach()
z = u * x

z.sum().backward()
x.grad == u
```

```python
#@tab tensorflow
# 设置persistent=True来运行t.gradient多次
with tf.GradientTape(persistent=True) as t:
    y = x * x
    u = tf.stop_gradient(y)
    z = u * x

x_grad = t.gradient(z, x)
x_grad == u
```

```python
#@tab paddle
x.clear_gradient()
y = x * x
u = y.detach()
z = u * x

paddle.sum(z).backward()
x.grad == u
```

由于记录了`y`的计算结果，我们可以随后在`y`上调用反向传播，
得到`y=x*x`关于的`x`的导数，即`2*x`。

```python
y.backward()
x.grad == 2 * x
```

```python
#@tab pytorch
x.grad.zero_()
y.sum().backward()
x.grad == 2 * x
```

```python
#@tab tensorflow
t.gradient(y, x) == 2 * x
```

```python
#@tab paddle
x.clear_gradient()
paddle.sum(y).backward()
x.grad == 2 * x
```

### Python控制流的梯度计算

使用自动微分的一个好处是：
[**即使构建函数的计算图需要通过Python控制流（例如，条件、循环或任意函数调用），我们仍然可以计算得到的变量的梯度**]。
在下面的代码中，`while`循环的迭代次数和`if`语句的结果都取决于输入`a`的值。

```python
def f(a):
    b = a * 2
    while np.linalg.norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```python
#@tab pytorch
def f(a):
    b = a * 2
    while b.norm() < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```python
#@tab tensorflow
def f(a):
    b = a * 2
    while tf.norm(b) < 1000:
        b = b * 2
    if tf.reduce_sum(b) > 0:
        c = b
    else:
        c = 100 * b
    return c
```

```python
#@tab paddle
def f(a):
    b = a * 2
    while paddle.norm(b) < 1000:
        b = b * 2
    if paddle.sum(b) > 0:
        c = b
    else:
        c = 100 * b
    return c
```

让我们计算梯度。

```python
a = np.random.normal()
a.attach_grad()
with autograd.record():
    d = f(a)
d.backward()
```

```python
#@tab pytorch
a = torch.randn(size=(), requires_grad=True)
d = f(a)
d.backward()
```

```python
#@tab tensorflow
a = tf.Variable(tf.random.normal(shape=()))
with tf.GradientTape() as t:
    d = f(a)
d_grad = t.gradient(d, a)
d_grad
```

```python
#@tab paddle
a = paddle.to_tensor(paddle.randn(shape=[1]), stop_gradient=False)
d = f(a)
d.backward()
```

我们现在可以分析上面定义的`f`函数。
请注意，它在其输入`a`中是分段线性的。
换言之，对于任何`a`，存在某个常量标量`k`，使得`f(a)=k*a`，其中`k`的值取决于输入`a`，因此可以用`d/a`验证梯度是否正确。

```python
a.grad == d / a
```

```python
#@tab pytorch
a.grad == d / a
```

```python
#@tab tensorflow
d_grad == d / a
```

```python
#@tab paddle
a.grad == d / a
```

### 小结

* 深度学习框架可以自动计算导数：我们首先将梯度附加到想要对其计算偏导数的变量上，然后记录目标值的计算，执行它的反向传播函数，并访问得到的梯度。

### 练习

1. 为什么计算二阶导数比一阶导数的开销要更大？
1. 在运行反向传播函数之后，立即再次运行它，看看会发生什么。
1. 在控制流的例子中，我们计算`d`关于`a`的导数，如果将变量`a`更改为随机向量或矩阵，会发生什么？
1. 重新设计一个求控制流梯度的例子，运行并分析结果。
1. 使$f(x)=\sin(x)$，绘制$f(x)$和$\frac{df(x)}{dx}$的图像，其中后者不使用$f'(x)=\cos(x)$。

**〔mxnet〕**
[Discussions](https://discuss.d2l.ai/t/1758)

**〔pytorch〕**
[Discussions](https://discuss.d2l.ai/t/1759)

**〔tensorflow〕**
[Discussions](https://discuss.d2l.ai/t/1757)

**〔paddle〕**
[Discussions](https://discuss.d2l.ai/t/11684)

## 推荐学习资源

- [PyTorch 官方教程 —— AUTOMATIC DIFFERENTIATION](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
- [PyTorch 官方文档 —— torch.autograd](https://pytorch.org/docs/stable/autograd.html)
- [动手学深度学习 —— 自动微分](https://d2l.ai/chapter_preliminaries/autograd.html)

## 关联技能点

→ `dl-matrixcalc`、`dl-cnn`、`dl-rnn`、`transformer`、`norm`
