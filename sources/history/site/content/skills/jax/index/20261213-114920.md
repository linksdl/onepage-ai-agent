+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "JAX"
skill_id = "jax"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "JAX：jit/vmap/grad 函数变换、XLA 编译、pytree、Flax/Equinox 神经网络库，含代码与面试追问链。"
math = true
+++

# JAX

> **等级**：进阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`jax`

## 技能概述

JAX 是 Google 的函数式数值计算库，口号是"可组合的函数变换 + XLA 编译"。它像"能跑在 GPU/TPU 上的 NumPy"，但核心是四个正交可组合的变换：`jit`（编译加速）、`grad`（自动微分）、`vmap`（自动向量化）、`pmap`/`shard_map`（并行）。Flax/Equinox 是基于它的神经网络库，DeepMind 大量研究用它。

主线：**NumPy 式 API → 四大变换 → XLA 编译 → pytree → Flax/Equinox**。

```mermaid
flowchart TD
    A[JAX NumPy API<br/>不可变数组/纯函数] --> B[jit<br/>XLA 编译融合]
    A --> C[grad<br/>自动微分]
    A --> D[vmap<br/>自动批处理]
    A --> E[pmap/shard_map<br/>并行]
    B & C & D & E --> F[自由组合<br/>jit(grad(vmap(f)))]
    F --> G[Flax/Equinox<br/>神经网络库]
    G --> H[TPU/GPU 大规模训练]
```

## 核心：函数变换

JAX 的变换作用在**纯函数**上（无副作用、不原地修改），这是它与 PyTorch 面向对象范式的根本区别。

- **`jit`（just-in-time）**：把函数经 XLA 编译成融合算子，首次编译慢、之后极快，大幅减少 kernel launch 开销。要求函数形状/类型静态（否则触发重编译）。
- **`grad`**：对纯函数自动微分，`grad(f)(x)` 得到梯度。可嵌套 `grad(grad(f))` 求二阶导。
- **`vmap`**：自动向量化——给单样本函数加一个 batch 维度，无需手写循环，编译后高效。
- **`pmap` / `shard_map`**：跨设备并行（SPMD），数据/模型并行。

这些变换**任意组合**，如 `jax.jit(jax.vmap(jax.grad(loss)))`——这是 JAX 最强大的地方。

## XLA 与编译

XLA（Accelerated Linear Algebra）是线性代数编译器，把计算图融合成少量高效 kernel（算子融合减少显存读写），针对 GPU/TPU 优化。**编译缓存**避免重复编译。代价：动态控制流/动态形状不友好、首次编译有延迟（诊断用 `jax.disable_jit()` 关掉调试）。

## pytree 与不可变性

JAX 用 **pytree**（嵌套的 dict/list/tuple + 叶子数组）组织参数，`jit`/`vmap`/`grad` 能递归作用于整棵树。数组是**不可变**的，更新参数要用 `jax.tree_util.tree_map` 函数式地映射。这与 PyTorch 的 `in-place` 修改截然不同，是函数式编程范式。

## Flax / Equinox

- **Flax**：Google 生态的神经网络库，`nn.Module` 定义层，`TrainState` 管理参数/优化器，与 Optax（优化器库）配合。
- **Equinox**：更轻量、更"JAX 原生"，把模型当作 pytree，用 `eqx.filter_jit` 等处理静态/动态部分，简洁灵活。

```python
import jax, jax.numpy as jnp

def loss_fn(params, x, y):
    return jnp.mean((x @ params - y) ** 2)

# grad 微分 + jit 编译
grad_fn = jax.jit(jax.grad(loss_fn))
params = jnp.zeros(3)
x = jnp.array([[1., 2., 3.], [4., 5., 6.]])
y = jnp.array([1., 2.])
g = grad_fn(params, x, y)   # 梯度

# vmap 自动向量化单样本函数
def scale(x, a): return x * a
vec = jax.vmap(scale, in_axes=(0, None))   # 第0维批处理 x，a 共享
print(vec(jnp.arange(6).reshape(2,3), 2.0))
```

## 面试追问链

- **Q：JAX 和 PyTorch 最大区别？** → JAX 函数式+不可变数组+可组合变换+编译；PyTorch 命令式+面向对象+动态图即时执行。
- **Q：jit 为什么快？** → XLA 把多个算子融合成少量 kernel，减少显存读写与 launch 开销；首次编译后复用。
- **Q：jit 对代码有什么限制？** → 要求静态形状/类型、纯函数无副作用；动态形状会重编译。
- **Q：vmap 解决了什么？** → 自动给函数加 batch 维，避免手写循环，编译后高效。
- **Q：grad 为什么能对任意函数求导？** → JAX 追踪函数运算记录成计算图，反向模式自动微分，可嵌套求高阶导。
- **Q：pytree 是什么？** → JAX 用来组织参数的可嵌套容器结构（dict/list/tuple），变换能递归作用于其叶子。
- **Q：为什么 JAX 强调纯函数/不可变？** → 函数变换需要无副作用、可追踪的语义，原地修改会破坏变换正确性。
- **Q：JAX 适合什么场景？** → 科研/TPU 大规模训练、需要高阶导或自定义变换、追求编译性能；工程生态不如 PyTorch 丰富。

## 推荐学习资源

- [JAX 官方文档与教程](https://jax.readthedocs.io/)
- [Flax 文档](https://flax.readthedocs.io/)
- [JAX 101 教程](https://github.com/google/jax/blob/main/docs/jax-101/index.ipynb)

## 关联技能点

→ `pytorch`（另一主流框架对比）、`pt-autograd`（自动微分原理）、`tensorflow`（XLA 同源）、`dist-train`（并行）、`dl-opt`（优化器）
