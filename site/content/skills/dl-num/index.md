+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "数值方法"
skill_id = "dl-num"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:01"
version = 4
description = "数值方法：FP16/BF16/FP32 浮点格式、Loss Scaling、LogSumExp 稳定性、PTQ/QAT 量化数学，含对比表与面试追问链。"
math = false
+++

# 数值方法

> **等级**：进阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-num`

## 技能概述

深度学习训练/推理涉及大量数值计算，**数值精度与稳定性**直接影响能否收敛、是否能部署。核心知识：**浮点格式**（FP32/FP16/BF16 的位数分配与动态范围）、**混合精度训练**与 **Loss Scaling**（防 FP16 梯度下溢）、**数值稳定技巧**（LogSumExp、softmax 稳定实现避免溢出）、**量化数学**（PTQ/QAT 把权重/激活映射到低比特定点数）。这与 `quantization`、`dist-train`、`edge-infer`、`dl-tensor` 紧密相关（见 `cpp` 的内存对齐、`simd`）。

主线：**浮点格式 → 混合精度与 Loss Scaling → 数值稳定技巧 → 量化数学**。

```mermaid
flowchart TD
    A[数值计算] --> B[浮点格式<br/>FP32/FP16/BF16]
    B --> C[混合精度训练]
    C --> D[Loss Scaling<br/>防梯度下溢]
    A --> E[数值稳定<br/>LogSumExp/softmax]
    A --> F[量化<br/>PTQ/QAT]
    F --> G[INT8/INT4 部署]
```

## 浮点格式对比

| 格式 | 符号/指数/尾数 | 动态范围 | 精度 | 用途 |
| --- | --- | --- | --- | --- |
| FP32 | 1/8/23 | 大 | 高 | 训练主权重 |
| FP16 | 1/5/10 | 小（易溢出/下溢） | 中 | 混合精度计算 |
| BF16 | 1/8/7 | 大（同 FP32） | 低 | 训练（不易溢出） |
| FP8 | 1/4/3 等 | 更小 | 低 | 大模型训练/推理 |

- **FP16** 尾数多（精度较高）但指数少（范围窄），易下溢（梯度变小到 0）；
- **BF16** 指数与 FP32 相同（范围大）但尾数少（精度低），训练更稳，是 Ampere+ 主流；
- 混合精度：计算用 FP16/BF16（快、省显存），主权重/累加用 FP32（保精度）。

## 混合精度与 Loss Scaling

- **混合精度训练**：权重存 FP32 主副本，前向/反向用 FP16/BF16，优化器更新 FP32 主权重——提速省显存又保精度（见 `dist-train`）；
- **Loss Scaling**：FP16 梯度很小易下溢为 0。把 loss 乘一个缩放因子 $S$（如 1024）→ 梯度放大 → 反向传播 → 更新前除以 S 还原。BF16 因动态范围大通常不需要。

## 数值稳定技巧

- **LogSumExp**：直接算 $\log\sum e^{x_i}$ 当 $x_i$ 大时 $e^{x_i}$ 溢出。稳定做法：$\max(x)+\log\sum e^{x_i-\max(x)}$；
- **Softmax**：减去最大值（$e^{x_i-\max}$）不改变结果但防溢出；
- **交叉熵**：把 log + softmax 合并实现（log-softmax），避免 $\log 0$；
- **避免极小量相减**：数值分析中两个接近数相减放大误差，改用代数变形；
- **epsilon 保护**：除法/对数加小 $\epsilon$ 防除零/$\log 0$。

这些技巧是框架底层实现的关键（见 `dl-tensor` 的条件数/稳定性）。

## 量化数学（PTQ/QAT）

把浮点值映射到低比特定点：$q=\mathrm{clip}(\mathrm{round}(x/s)+z,\,q_{min},q_{max})$，反量化 $\hat x=s(q-z)$。

- **s（scale）** 与 **z（zero point）**：量化的步长与零点，决定映射范围；
- **PTQ（训练后量化）**：训练完直接量化，用校准数据统计范围定 s/z，简单快速但精度可能降；
- **QAT（量化感知训练）**：训练时模拟量化（fake quantization），让模型适应低精度，精度更高但需重训（见 `quantization`、`edge-infer`）；
- **per-tensor / per-channel**：量化粒度越细精度越高（见 `edge-infer` 的 INT4 per-group）；
- **溢出与饱和**：动态范围外的 clamp 造成信息损失，需合适校准。

## 面试追问链

1. **Q**：FP16 和 BF16 的区别，训练选哪个？
   **A**：FP16 尾数 10 位（精度高）但指数 5 位（范围窄，易下溢），需 Loss Scaling；BF16 尾数 7 位（精度低）但指数 8 位（范围与 FP32 相同，不易溢出），训练更稳。支持的硬件上 BF16 更省心。
2. **Q**：为什么要 Loss Scaling？
   **A**：FP16 梯度值很小易下溢为 0，导致参数不更新。放大 loss 使梯度落在 FP16 可表示范围，更新前再缩小还原，避免下溢丢失梯度。
3. **Q**：softmax 的数值稳定实现怎么做？
   **A**：计算 $e^{x_i}$ 前减去 $\max(x)$——$e^{x_i-\max}\in(0,1]$ 不会溢出，而 softmax 对平移不变，结果相同。交叉熵配合 log-softmax 避免 $\log 0$。
4. **Q**：PTQ 和 QAT 的区别？
   **A**：PTQ 训练后用校准数据直接确定量化参数，快速但精度可能下降；QAT 在训练中模拟量化让模型适应低精度，精度更高但需重新训练/微调。

<!-- course-full-migration:dl-notes:ch4 -->
## 《深度学习：原理与代码实现》 · 第4章 数值计算

### 1 上溢和下溢

下溢(Underflow):当接近零的数被四舍五入为零时发生下溢。
上溢(Overflow):当大量级的数被近似为 ∞ 或 −∞ 时发生上溢。
必须对上溢和下溢进行数值稳定的一个例子是 softmax 函数。softmax 函数经常用于预测与范畴分布相关联的概率,定义为:
softmax(x)i = exp(xi)∑n
j=1 exp(xj ) (1)
```python
import numpy as np
import numpy.linalg as la
```

```python
x = np.array([1e7, 1e8, 2e5, 2e7])
y = np.exp(x)/sum(np.exp(x))
print("上溢:", y)
x = x - np.max(x) # 减去最大值
y = np.exp(x)/sum(np.exp(x))
print("上溢处理:", y)
上溢: [nan nan nan nan]
上溢处理: [0. 1. 0. 0.]
```

```python
x = np.array([-1e10, -1e9, -2e10, -1e10])
y = np.exp(x)/sum(np.exp(x))
print("下溢:", y)
x = x - np.max(x) # 减去最大值
y = np.exp(x)/sum(np.exp(x))
print("下溢处理:", y)
print("log softmax(x):", np.log(y))
# 对 log softmax 下溢的处理:
def logsoftmax(x):
y = x - np.log(sum(np.exp(x)))
return y
print("logsoftmax(x):", logsoftmax(x))
下溢: [nan nan nan nan]
下溢处理: [0. 1. 0. 0.]
log softmax(x): [-inf 0. -inf -inf]
logsoftmax(x): [-9.0e+09 0.0e+00 -1.9e+10 -9.0e+09]
```

### 2 优化方法

#### 2.1 梯度下降法

梯度下降法 (Gradient Descent) 或最速下降法 (Method of Steepest Descent) 的目标函数是最小化具有多维输入的函数:f : Rn → R。梯度下
降法建议新的点为:
x′ = x − ε∇xf (x) (2)
其中 ε 为学习率 (learning rate),是一个确定步长大小的正标量。
这里引入实例 (线性最小二乘):
f (x) = 1 2 ∥Ax − b∥2 2 (3)
假设我们希望找到最小化该式的 x 值。
可以计算梯度得到:
∇xf (x) = A⊤(Ax − b) = A⊤Ax − A⊤b (4)
实例:线性最小二乘
```python
x0 = np.array([1.0, 1.0, 1.0])
A = np.array([[1.0, -2.0, 1.0], [0.0, 2.0, -8.0], [-4.0, 5.0, 9.0]])
b = np.array([0.0, 8.0, -9.0])
epsilon = 0.001
delta = 1e-3
# 给定 A,b,真正的解 x 为 [29, 16, 3]
```

```python
"""
梯度下降法
"""
def matmul_chain(*args):
if len(args) == 0: return np.nan
result = args[0]
for x in args[1:]:
result = result@x
return result
def gradient_decent(x, A, b, epsilon, delta):
while la.norm(matmul_chain(A.T, A, x)-matmul_chain(A.T, b)) > delta:
x -= epsilon*(matmul_chain(A.T, A, x)-matmul_chain(A.T, b))
return x
gradient_decent(x0, A, b, epsilon, delta)
```

```python
array([27.82277014, 15.34731055, 2.83848939])
```

#### 2.2 牛顿法

牛顿法 (Newton's Method) 基于一个二阶泰勒展开来近似 x(0) 附近的 f (x) :
f (x) ≈ f (x(0)) + (x − x(0))⊤∇xf (x(0)) + 1 2 (x − x(0))⊤H(x(0))(x − x(0)) (5)
接着通过计算,我们可以得到这个函数的临界点:
x∗ = x(0) − H(x(0))−1∇xf (x(0)) (6)
牛顿法迭代地更新近似函数和跳到近似函数的最小点可以比梯度下降法更快地到达临界点。这在接近全局极小时是一个特别有用的性质,但是在鞍
点附近是有害的。
针对上述实例,计算得到:H = A⊤A
进一步计算得到最优解:
x∗ = x(0) − (A⊤A)−1(A⊤Ax(0) − A⊤b) = (A⊤A)−1A⊤b (7)
```python
"""
牛顿法
"""
def matmul_chain(*args):
if len(args) == 0: return np.nan
result = args[0]
for x in args[1:]:
result = result@x
return result
def newton(x, A, b, delta):
2
```

x = matmul_chain(np.linalg.inv(matmul_chain(A.T, A)), A.T, b)
return x
newton(x0, A, b, delta)
```python
array([29., 16., 3.])
```

#### 2.3 约束优化

我们希望通过 m 个函数 g(i) 和 n 个函数 h(j) 描述 S ,那么 S 可以表示为 S = {x | ∀i, g(i)(x) = 0 and ∀j, h(j)(x) ≤ 0}。其中涉及 g(i) 的等式称为
等式约束,涉及 h(j) 的不等式称为不等式约束。
我们为每个约束引入新的变量 λi 和 αj ,这些新变量被称为 KKT 乘子。广义拉格朗日式可以如下定义:
L(x, λ, α) = f (x) +
∑
i
λig(i)(x) + ∑
j
αj h(j)(x) (8)
可以通过优化无约束的广义拉格朗日式解决约束最小化问题:
min
x
max
λ
max
α,α≥0
L(x, λ, α) (9)
优化该式与下式等价:
min
x∈S
f (x) (10)
针对上述实例,约束优化: x⊤x ≤ 1
引入广义拉格朗日式:
L(x, λ) = f (x) + λ(x⊤x − 1) (11)
解决以下问题:
min
x
max
λ,λ≥0
L(x, λ) (12)
关于 x 对 Lagrangian 微分,我们得到方程:
A⊤Ax − A⊤b + 2λx = 0 (13)
得到解的形式是:
x = (A⊤A + 2λI)−1A⊤b (14)
λ 的选择必须使结果服从约束,可以对 λ 梯度上升找到这个值:
∂
∂λ L(x, λ) = x⊤x − 1 (15)
```python
"""
约束优化,约束解的大小
"""
def matmul_chain(*args):
if len(args) == 0: return np.nan
result = args[0]
for x in args[1:]:
result = result@x
return result
def constrain_opti(x, A, b, delta):
k = len(x)
lamb = 0
while np.abs(np.dot(x.T, x)-1) > 5e-2: # delta 设为 5e-2,最优设为 0
x = matmul_chain(np.linalg.inv(matmul_chain(A.T, A)+2*lamb*np.identity(k)), A.T, b)
lamb += np.dot(x.T, x)-1
return x
constrain_opti(x0, A, b, delta)
```

```python
array([ 0.23637902, 0.05135858, -0.94463626])
3
```

```python
import numpy
print("numpy:", numpy.__version__)
numpy: 1.14.5
4
```

## 推荐学习资源

- [混合精度训练论文 (arXiv:1710.03740)](https://arxiv.org/abs/1710.03740)
- [量化综述 (arXiv:2103.05622)](https://arxiv.org/abs/2103.05622)
- [Numerical Computing 经典 (NR 书)](https://numerical.recipes/)

## 关联技能点

→ `dl-tensor`、`dist-train`、`edge-infer`、`llm-system`、`cpp`、`simd`

