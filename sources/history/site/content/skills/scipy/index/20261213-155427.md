+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SciPy"
skill_id = "scipy"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "SciPy 数值计算：积分、插值、稀疏矩阵、线性代数与 optimize 优化器。"
math = true
+++

# SciPy

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`scipy`

## 技能概述

SciPy 是 Python 科学计算的标准工具箱，在机器人与机器学习里常用于数值积分、插值、稀疏线性代数、最优化和信号处理。PyTorch 负责可微计算，SciPy 负责传统数值算法：轨迹积分、路径插值、位姿图稀疏求解、非线性最小二乘和约束优化。掌握 SciPy 的关键是知道每个算法的假设、复杂度与数值稳定性。

主线：**数组基础 → 插值/积分 → 稀疏线性代数 → 优化求解 → 数值稳定性**。

```mermaid
flowchart TD
    A[NumPy 数组] --> B[scipy.interpolate: 插值]
    A --> C[scipy.integrate: 积分/ODE]
    A --> D[scipy.sparse: 稀疏矩阵]
    A --> E[scipy.linalg: 分解/求解]
    D --> F[scipy.sparse.linalg 大规模求解]
    B --> G[轨迹/信号处理]
    C --> G
    E --> H[scipy.optimize 最小二乘/约束优化]
    F --> H
```

## 核心模块

### 1. 插值 `scipy.interpolate`

常见函数：`interp1d`、`interp2d`、`splprep`、`RegularGridInterpolator`。用于轨迹稠密化、代价地图插值、时间序列重采样。

注意：
- 外推通常不可靠，应显式处理边界。
- 高次多项式插值会 Runge 振荡，样条/分段更稳。

### 2. 积分与 ODE `scipy.integrate`

- `quad`：一维数值积分。
- `solve_ivp`：初值问题 ODE。
- 方法选择：`RK45` 通用，`Radau`/`BDF` 适合刚性系统，`DOP853` 高精度。

ODE 求解要设置 `rtol/atol` 与事件函数，避免穿过终止条件。

### 3. 稀疏矩阵 `scipy.sparse`

CSR 适合行访问与矩阵乘法，CSC 适合列访问。SLAM 位姿图、图拉普拉斯和有限元矩阵通常稀疏，直接稠密化会爆内存。

### 4. 优化 `scipy.optimize`

- `minimize`：无约束/约束优化，方法含 BFGS、L-BFGS-B、SLSQP、trust-constr。
- `least_squares`：非线性最小二乘，适合标定与拟合。
- `linprog`：线性规划。
- `milp`：混合整数规划。

## 代码骨架：轨迹积分与最小二乘

```python
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

def integrate_dynamics(f, x0, t_span):
    sol = solve_ivp(f, t_span, x0, method="RK45", rtol=1e-6, atol=1e-8)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y

def fit_parameters(residual, p0, bounds):
    return least_squares(residual, p0, bounds=bounds, x_scale="jac")

A = csr_matrix(build_sparse_graph_matrix())
x = spsolve(A, b)
```

工程要点：
- 优化前先缩放变量，改善条件数。
- 用 `jac` 提供解析雅可比能大幅提升稳定性。
- 稀疏求解要检查矩阵是否正定/奇异。
- ODE 事件函数要定义 direction，避免重复触发。

## 对比表

| 模块 | 典型用途 | 关键注意 |
|---|---|---|
| interpolate | 重采样/插值 | 外推和边界 |
| integrate | 积分/ODE | 刚性问题与方法选择 |
| sparse | 大规模矩阵 | CSR/CSC 选择 |
| linalg | 分解/求解 | 条件数与数值误差 |
| optimize | 拟合/约束优化 | 初值、缩放、局部极小 |

## 面试追问链

- **Q：什么时候用 CSR，什么时候用 CSC？** → 行切片/矩阵乘多用 CSR，列切片/列求解多用 CSC。
- **Q：RK45 和 BDF 怎么选？** → 一般非刚性用 RK45，刚性系统用 BDF/Radau。
- **Q：least_squares 和 minimize 区别？** → least_squares 利用残差结构，适合平方和目标；minimize 更通用。
- **Q：为什么优化要做变量缩放？** → 不同量纲会让 Hessian 条件数变差，导致收敛慢或失败。
- **Q：插值外推为什么危险？** → 数据范围外没有约束，样条/多项式可能产生不符合物理的剧烈变化。
- **Q：SciPy 和 PyTorch 优化怎么配合？** → PyTorch 做可微模型训练，SciPy 做标定、传统规划和非可微目标求解。

## 推荐学习资源

- [SciPy 官方文档](https://docs.scipy.org/doc/scipy/)
- [NumPy 官方文档](https://numpy.org/doc/stable/)
- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)
- [SciPy Lecture Notes](https://scipy-lectures.org/)

## 关联技能点

→ `numpy`、`math-opt`、`math-prob`、`ml-linear`、`slam`、`path-planning`

