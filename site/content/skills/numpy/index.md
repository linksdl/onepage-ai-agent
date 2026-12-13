+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "NumPy"
skill_id = "numpy"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "NumPy/pytorch 张量操作基础：创建与形状、按元素运算、广播机制、索引切片、内存原地操作、与 Python 对象互转，并延伸到 einsum、视图与拷贝、向量化思维。以动手学深度学习「数据操作」一节为主体，含代码、图与面试追问链。"
math = true
+++

# NumPy 与张量操作

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`numpy`

## 技能概述

NumPy 的 `ndarray`（以及 PyTorch 的 `tensor`）是深度学习里一切数据的基本容器：标量是 0 阶张量、向量是 1 阶、矩阵是 2 阶、一批图像是 4 阶（`批×通道×高×宽`）。掌握张量操作的核心是建立**形状（shape）思维**和**向量化思维**——用整块数组运算替代 Python 逐元素循环，既简洁又能吃到 SIMD/GPU 的并行加速。

本篇以动手学深度学习「数据操作」一节为主线：创建 → 运算 → 广播 → 索引切片 → 内存管理 → 互转，最后补齐 `einsum`、视图与拷贝等进阶主题。

```mermaid
flowchart TD
    A[创建张量<br/>arange/random/zeros] --> B[形状 shape<br/>reshape]
    B --> C[按元素运算<br/> arithmetic]
    C --> D[广播机制<br/>不同形状自动对齐]
    B --> E[索引与切片<br/> X 1:3, X 0 1]
    C --> F[内存管理<br/>原地操作 zeros_like]
    F --> G[互转<br/>numpy() / tensor() / item()]
    D --> H[向量化思维<br/>整块运算替代循环]
    H --> I[einsum<br/>爱因斯坦求和约定]
```

## 创建与形状

`np.arange(n)` 生成 0 到 n-1 的向量，`reshape((m,k))` 改变形状（元素总数不变），`zeros`/`ones`/`random.normal` 创建全零/全一/随机张量。张量的 `shape` 是各轴长度，`dtype` 是数据类型（`float32` 是深度学习默认，`float64` 精度高但慢、占显存）。

## 按元素运算与广播

同形状张量的 `+ - * / **` 都是**按元素**运算。当形状不同时触发**广播（broadcasting）**：沿长度为 1 的轴复制扩展，使两数组形状对齐后再逐元素运算。规则是**从尾部维度对齐**，每个维度要么相等、要么其中一个是 1、要么不兼容报错。经典例子：`a` 形状 $(3,1)$、`b$ 形状 $(1,2)$，相加时 `a` 复制列、`b` 复制行，广播成 $(3,2)$ 再相加。

## 索引与切片

和 Python 列表类似：`X[1]` 取第 1 行、`X[1:3]` 取连续行、`X[0,1]` 取单个元素、`X[:,1:]` 取所有行的某几列。负数索引表示从末尾数。赋值 `X[0,:] = 0` 可就地修改指定区域。

## 内存管理：原地操作

像 `Y = Y + X` 这样的语句会**新分配内存**再让 `Y` 指向它（`id(Y)` 会变）。在训练中参数动辄数百 MB、每秒更新多次，频繁分配浪费且可能让其他引用指向旧参数。正确做法是用切片写入实现原地更新：

```python
Z = np.zeros_like(Y)
Z[:] = X + Y        # 原地写入，Z 的 id 不变
# pytorch 等价：Y.add_(X)  # 带下划线的原地操作
```

## 与 Python 对象互转

`tensor.numpy()` 转 NumPy 数组、`torch.tensor(np_array)` 反向转、`int(x)`/`float(x)` 或 `x.item()` 把单元素张量转 Python 标量。注意 NumPy 与 PyTorch 张量**共享底层内存**（CPU 上），改一个会影响另一个。

## einsum：爱因斯坦求和约定（进阶）

`np.einsum` 用简洁记号表达复杂的多维张量运算：`'ij,jk->ik'` 是矩阵乘、`'ii->'` 是求迹、`'ij->i'` 是按行求和、`'ijk->k'` 是指定轴求和。它把"哪些轴相乘、哪些轴保留、哪些轴求和"写在一个字符串里，比反复 `reshape`/`transpose` 更不易错，是注意力机制等多维运算的利器。

## 视图与拷贝（进阶）

**视图（view）** 与原数组共享数据内存，`reshape()`、`transpose()`、切片通常返回视图——改视图会影响原数组，好处是零拷贝。**拷贝（copy）** 拥有独立内存，`np.copy()` 或 `.copy()` 产生。判断是否共享内存用 `np.shares_memory(a, b)`。搞混二者是"改了数组却发现另一个也变了"这类 bug 的根源。

## 代码示例

```python
import numpy as np

X = np.arange(20).reshape(4, 5)
print(X.shape, X.dtype)                 # (4, 5) int64

# 广播：(3,1) + (1,2) -> (3,2)
a = np.arange(3).reshape(3, 1)
b = np.arange(2).reshape(1, 2)
print(a + b)

# 索引切片
print(X[1:3], X[:, 2], X[0, 1])

# 原地操作：id 不变
Y = np.zeros_like(X)
before = id(Y)
Y[:] = X + 1
print(id(Y) == before)                  # True

# einsum
A = np.arange(6).reshape(2, 3)
B = np.arange(12).reshape(3, 4)
print(np.einsum('ij,jk->ik', A, B))     # 等价 A @ B

# 视图 vs 拷贝
v = X.view()
print(np.shares_memory(X, v))           # True
c = X.copy()
print(np.shares_memory(X, c))           # False
```

## 面试追问链

- **Q：广播的规则是什么？** → 从尾部维度对齐，各维相等或其一为 1（1 被复制扩展），否则报错。
- **Q：`Y = Y + X` 和 `Y[:] = Y + X` 区别？** → 前者新分配内存改变引用，后者原地写入保持引用；训练中避免频繁分配用后者/`add_`。
- **Q：view 和 copy 区别？** → view 共享内存零拷贝、改之影响原数组；copy 独立内存。用 `shares_memory` 判断。
- **Q：为什么向量化比循环快？** → 整块运算交给底层 C/BLAS 与 SIMD/GPU 并行，避免 Python 解释器逐元素开销。
- **Q：`einsum` 好在哪？** → 用记号声明式表达多维张量的轴乘法/求和，替代易错的 reshape/transpose 组合。
- **Q：float32 vs float64？** → 深度学习默认 float32（省显存、GPU 快），float64 精度高但慢，一般只在数值敏感场景用。

## 推荐学习资源

- [NumPy 官方文档](https://numpy.org/doc/stable/)
- [动手学深度学习：数据操作（在线版）](https://zh.d2l.ai/chapter_preliminaries/ndarray.html)
- [NumPy einsum 文档](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html)

## 关联技能点

→ `linux`、`shell`、`python`、`docker`
