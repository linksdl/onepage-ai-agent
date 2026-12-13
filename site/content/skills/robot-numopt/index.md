+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机器人数值优化"
skill_id = "robot-numopt"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "机器人数值优化：线搜索梯度下降与 Armijo 条件、凸优化与 KKT、流形（李群）优化、因子图与最小二乘、Levenberg-Marquardt，含推导、对比表、代码与面试追问链。"
math = true
+++

# 机器人数值优化

> **等级**：进阶 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`robot-numopt`

## 技能概述

机器人里的绝大多数问题最后都变成一个优化问题：状态估计是最小二乘，轨迹优化是带约束的非线性规划，控制是滚动时域求解，标定是求解 AX=XB。机器人数值优化把这些"求解器"讲透：从最速下降的线搜索，到凸优化的 KKT 条件，再到李群流形上的优化和稀疏最小二乘（因子图 + LM）。

主线：**无约束优化（梯度/牛顿/LM）→ 约束优化（KKT）→ 流形优化 → 稀疏最小二乘（因子图）**。

```mermaid
flowchart TD
    A[目标函数] --> B{有约束?}
    B -->|无约束| C[梯度下降 / 牛顿 / Gauss-Newton / LM]
    B -->|有约束| D[KKT / 拉格朗日 / 内点法]
    C --> E[变量在李群流形上?<br/>SE(3)/SO(3)]
    E -->|是| F[流形优化<br/>切空间 + retract + 投影梯度]
    E -->|否| G[欧氏空间优化]
    F --> H[因子图 + 稀疏最小二乘<br/>SLAM/状态估计]
    G --> H
```

## 线搜索与 Armijo 条件

最速梯度下降：方向 $d_k=-\nabla f(x_k)$，关键是步长 $\alpha_k$ 怎么选。
- **Armijo 回溯线搜索**：不断折半 $\alpha$，直到满足充分下降条件
  $$f(x_k+\alpha d_k)\le f(x_k)+c_1\alpha\,\nabla f(x_k)^\top d_k,\quad c_1\in(0,1)$$
- Rosenbrock（香蕉函数）是经典非凸测试：全局最小在 $(1,1,\dots,1)$，峡谷弯曲，纯梯度下降收敛极慢——这正是作业里用来验证算法的标准函数。

## 凸优化与 KKT

对带约束问题
$$\min f(x)\quad \text{s.t.}\ g_i(x)\le 0,\ h_j(x)=0$$
KKT 条件是凸问题最优性的充要条件（凸 + Slater 约束资格）：
- 驻点条件：$\nabla f+\sum\lambda_i\nabla g_i+\sum\nu_j\nabla h_j=0$
- 互补松弛：$\lambda_i g_i(x)=0$
- 对偶可行与原始可行

KKT 是理解 MPC、QP 求解器（OSQP）、SVM 对偶的理论基础。

## 流形（李群）优化

位姿变量在 $SO(3)/SE(3)$ 流形上，不能简单做 $x\leftarrow x-\alpha\nabla f$（加法会脱离流形）。做法：
1. 在切空间（李代数 $\mathfrak{se}(3)$）计算梯度/更新量 $\xi$；
2. 用指数映射/retraction 更新：$R_{k+1}=R_k\exp(\hat\xi)$；
3. 需要把欧氏梯度投影到切空间（$\log$ 映射、左/右雅可比）。

这就是李代数扰动模型在优化中的自然延伸。

## 因子图与稀疏最小二乘

- 把状态估计写成因子图：节点是待估变量（位姿、路标），因子是观测约束。
- 目标是最小化所有残差：$\min_{\mathbf{x}}\sum_i\lVert r_i(\mathbf{x})\rVert^2_{\Sigma_i}$。
- 因变量局部耦合，雅可比矩阵高度稀疏，用 Schur 补消元加速——这是 SLAM/BA 的核心。

## Gauss-Newton 与 Levenberg-Marquardt

对残差 $r(x)$，GN 解 $(J^\top J)\Delta x=-J^\top r$；LM 加阻尼：
$$(J^\top J+\lambda I)\Delta x=-J^\top r$$
$\lambda$ 大时接近梯度下降（稳定），$\lambda$ 小时接近 GN（快），自适应调节——是在"快"与"稳"之间切换的经典技巧。

## 代码：Armijo 回溯线搜索

```python
def armijo_backtracking(f, grad, x, d, alpha=1.0, c1=1e-4, rho=0.5):
    fx = f(x)
    gtd = grad(x).dot(d)
    while f(x + alpha * d) > fx + c1 * alpha * gtd:
        alpha *= rho        # 折半步长
    return alpha

# 最速下降一步
for _ in range(max_iter):
    d = -grad(x)
    a = armijo_backtracking(f, grad, x, d)
    x = x + a * d
```

## 面试追问链

- **Q：为什么需要线搜索？** → 固定步长可能太大（震荡发散）或太小（收敛慢）；线搜索自适应选步长保证充分下降。
- **Q：Armijo 条件为什么叫"充分下降"？** → 它要求函数值下降至少与预测下降 $\alpha\nabla f^\top d$ 成比例，避免下降量微乎其微。
- **Q：Gauss-Newton 和 LM 的区别？** → GN 用 $J^\top J$ 近似 Hessian，快但可能奇异；LM 加阻尼 $\lambda I$ 保证正定可逆，鲁棒。
- **Q：为什么李群上不能直接做梯度下降？** → 位姿在流形上，加法更新会脱离 $SO(3)/SE(3)$；需在切空间更新后用指数映射拉回流形。
- **Q：因子图为什么用 Schur 补？** → 路标维度远大于位姿，Schur 补消去路标，把大稀疏系统化成只含位姿的小系统，加速求解。

## 推荐学习资源

- [深蓝学院《机器人中的数值优化》课程](https://www.shenlanxueyuan.com/)
- [Numerical Optimization (Nocedal & Wright)](https://link.springer.com/book/10.1007/978-0-387-40065-5)
- [Ceres Solver 文档：最小二乘与流形](http://ceres-solver.org/)

## 关联技能点

→ `math-opt`（凸优化基础）、`dl-matrixcalc`（矩阵微积分）、`ad-trajopt`（轨迹优化）、`ad-filter`（状态估计）、`slam`（SLAM 后端）、`ad-geo`（李群与旋转表示）
