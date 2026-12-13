+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "概率与优化（SLAM/运动规划）"
skill_id = "ro-probopt"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "位姿图优化、RRT/RRT*/PRM、CHOMP/TrajOpt、高斯过程、贝叶斯优化与最优传输。"
math = true
+++

# 概率与优化（SLAM/运动规划）

> **等级**：高阶 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-probopt`

## 技能概述

机器人里的许多问题都可以写成"在不确定观测和约束下找一个最优解"：SLAM 的位姿图优化、连续空间的路径搜索、轨迹优化、未知代价函数的调参、分布间的运输与匹配。概率提供不确定性的语言，优化提供求解工具。掌握这条主线，可以把定位、规划、控制和学习统一看成状态估计与结构化搜索问题。

主线：**建图/采样 → 构造目标函数 → 约束优化 → 不确定性估计 → 反馈验证**。

```mermaid
flowchart TD
    A[传感器观测与先验] --> B[概率建模]
    B --> C[位姿图 / 搜索树 / 轨迹变量]
    C --> D[目标函数与约束]
    D --> E[优化或采样求解]
    E --> F[不确定性量化]
    F --> G[执行与重规划]
    G --> A
```

## 核心机制

### 1. 位姿图优化

SLAM 把机器人位姿作为节点，把相对观测作为边，最小化：
$$
\min_{\{T_i\}}\sum_{(i,j)}\left\|\log\big(T_{ij}^{-1}T_i^{-1}T_j\big)\right\|_{\Sigma_{ij}}^2
$$

其中 $T_{ij}$ 是观测到的相对位姿，$\Sigma_{ij}$ 是不确定性。常用求解器是 Gauss-Newton、LM 与稀疏 Cholesky。

### 2. 采样规划：RRT / RRT* / PRM

- RRT 从起点随机扩展树，快速找到可行路径。
- RRT* 增加 rewiring，使路径随着采样数增加渐近最优。
- PRM 先构建通路图，再在图上进行查询，适合多查询场景。

### 3. 轨迹优化：CHOMP / TrajOpt

CHOMP 把轨迹看作连续曲线，最小化碰撞代价与平滑性：
$$
\min_\xi \int c(\xi(t))dt+\eta\int \|\ddot\xi(t)\|^2dt
$$

TrajOpt 则用 discretized signed distance 约束构造序列凸优化，适合含接触和动力学约束的规划。

### 4. 高斯过程、贝叶斯优化与最优传输

- 高斯过程给未知函数提供均值与方差：
$$
f\sim\mathcal{GP}(m,k),\quad p(f_*|D)=\mathcal{N}(\mu_*,\sigma_*^2)
$$
- 贝叶斯优化用 EI、UCB 等采集函数选择下一个评估点，适合昂贵黑盒调参。
- 最优传输计算分布间最小搬运成本，常用于演示分布对齐、轨迹分布匹配：
$$
W_1(\mu,\nu)=\inf_{\gamma\in\Pi(\mu,\nu)}\int c(x,y)d\gamma
$$

## 代码骨架：RRT* 核心步骤

```python
def rrt_star(start, goal, sampler, steer, collision_free, near, n=5000):
    tree = [Node(start, cost=0.0)]
    for _ in range(n):
        x_rand = sampler()
        x_near = nearest(tree, x_rand)
        x_new = steer(x_near.state, x_rand)
        if not collision_free(x_new):
            continue
        parents = near(tree, x_new)
        best = min(parents, key=lambda p: p.cost + distance(p.state, x_new))
        node = Node(x_new, cost=best.cost + distance(best.state, x_new), parent=best)
        tree.append(node)
        rewire(tree, node, parents)
    return extract_best_goal_path(tree, goal)
```

工程要点：
- 位姿图优化要保证信息矩阵正定并处理好初值。
- RRT* 的 near 半径与采样数相关，否则渐近最优性失效。
- 轨迹优化需要良好的 warm start，否则容易落入局部极小。
- 高斯过程在高维数据上计算昂贵，需稀疏近似或局部模型。

## 对比表

| 方法 | 适用问题 | 优点 | 局限 |
|---|---|---|---|
| 位姿图优化 | 定位与建图 | 稀疏高效、可解释 | 依赖回环与初值 |
| RRT/RRT* | 高维路径搜索 | 覆盖快、无需梯度 | 路径不平滑需后处理 |
| PRM | 多查询规划 | 图可复用 | 窄通道覆盖困难 |
| CHOMP | 平滑轨迹 | 梯度优化快 | 非凸、需距离场 |
| TrajOpt | 约束轨迹 | 约束表达强 | 需要良好初值 |
| 贝叶斯优化 | 昂贵黑盒 | 样本效率高 | 高维扩展困难 |

## 面试追问链

- **Q：位姿图为什么稀疏？** → 每个位姿通常只和少数邻近帧/回环帧有约束，信息矩阵天然稀疏。
- **Q：RRT* 相比 RRT 的关键改进？** → 通过选择更优父节点和 rewiring 改善已有路径，获得渐近最优性。
- **Q：CHOMP 和 TrajOpt 的区别？** → CHOMP 偏向无约束梯度下降加平滑项，TrajOpt 显式构造不等式约束并做序列凸优化。
- **Q：贝叶斯优化适合什么场景？** → 评估成本很高、维度较低、目标函数黑盒但可采样，如控制器参数整定。
- **Q：最优传输在机器人里有什么用？** → 比较轨迹分布、对齐示教分布、生成从一种状态分布到另一种的连输计划。
- **Q：概率建模为什么重要？** → 同一观测可能对应多个状态，点估计会丢失风险信息，概率分布能支撑风险敏感决策。

## 推荐学习资源

- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)
- [Probabilistic Robotics](http://www.probabilistic-robotics.org/)
- [Modern Robotics: Planning 章节](http://modernrobotics.us/)
- [Bayesian Optimization 综述 (arXiv:1807.02811)](https://arxiv.org/abs/1807.02811)

## 关联技能点

→ `math-opt`、`math-prob`、`slam`、`path-planning`、`planning`、`ad-trajopt`、`traj-pred`、`robot-numopt`、`occ-flow`
