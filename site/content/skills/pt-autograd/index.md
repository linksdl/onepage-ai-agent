+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PyTorch autograd"
skill_id = "pt-autograd"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [PyTorch 官方教程 —— AUTOMATIC DIFFERENTIATION](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
- [PyTorch 官方文档 —— torch.autograd](https://pytorch.org/docs/stable/autograd.html)
- [动手学深度学习 —— 自动微分](https://d2l.ai/chapter_preliminaries/autograd.html)

## 关联技能点

→ `dl-matrixcalc`、`dl-cnn`、`dl-rnn`、`transformer`、`norm`
