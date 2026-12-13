+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "动力学计算库"
skill_id = "dyn-lib"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "动力学计算库：Pinocchio/Drake 刚体动力学（正/逆动力学、雅可比）、轨迹优化与最优控制，含公式、代码与面试追问链。"
math = true
+++

# 动力学计算库

> **等级**：进阶 ｜ **子领域**：机器人工具链 ｜ **技能 ID**：`dyn-lib`

## 技能概述

机器人控制要精确，离不开**刚体动力学**：给定期望运动算需要多少力矩（逆动力学）、给定力矩预测会怎么动（正动力学）、末端速度/雅可比等。Pinocchio 和 Drake 是两大高性能库，把 URDF 模型转成高效的动力学计算，并支持轨迹优化/最优控制，是模型预测控制（MPC）、全身控制（WBC）、运动规划的基础。

主线：**机器人建模 → 正/逆动力学 → 雅可比 → 轨迹优化/最优控制 → 与仿真/控制集成**。

```mermaid
flowchart TD
    A[机器人模型 URDF] --> B[动力学库<br/>Pinocchio/Drake]
    B --> C[运动学<br/>正/逆解 + 雅可比]
    B --> D[动力学]
    D --> D1[正动力学<br/>τ→q̈]
    D --> D2[逆动力学<br/>q,q̇,q̈→τ]
    C & D --> E[控制<br/>MPC/WBC/轨迹跟踪]
    B --> F[轨迹优化<br/>直接法/配点法]
    F --> E
    E --> G[真机/仿真执行]
```

## 刚体动力学基础

多刚体系统动力学方程：
$$M(\mathbf{q})\ddot{\mathbf{q}}+\mathbf{c}(\mathbf{q},\dot{\mathbf{q}})+\mathbf{g}(\mathbf{q})=\boldsymbol\tau$$
$M$ 是质量矩阵，$\mathbf{c}$ 是科氏/离心力，$\mathbf{g}$ 是重力，$\tau$ 是关节力矩。**逆动力学**给定运动求 $\tau$（用于前馈控制），**正动力学**给 $\tau$ 求加速度（用于仿真）。计算复杂度靠 Featherstone 的** articulated body algorithm** 做到 $O(n)$。

**雅可比** $J(\mathbf{q})$ 把关节速度映射到末端速度 $\dot{\mathbf{x}}=J\dot{\mathbf{q}}$，用于速度控制、力控制（$\tau=J^\top F$）与逆解。

## Pinocchio 与 Drake

- **Pinocchio**：C++ 核心 + Python 绑定，主打**极快**的刚体动力学（RNEA/ABA/CRBA 算法），支持解析导数，适合实时控制（MPC/WBC）与强化学习奖励计算；
- **Drake**：MIT 出品，除动力学外提供**轨迹优化与最优控制**工具箱（MathematicalProgram），支持直接配点法、碰撞约束、Mixed-integer规划，适合离线轨迹设计与分析；
- 两者都读 URDF，处理关节限位、惯性、摩擦、接触。

## 轨迹优化与最优控制

给定任务（如"从 A 走到 B 且省力"），轨迹优化求解状态/控制序列：
$$\min_{\mathbf{x}_t,\mathbf{u}_t}\sum_t L(\mathbf{x}_t,\mathbf{u}_t)\ \text{s.t.}\ \mathbf{x}_{t+1}=f(\mathbf{x}_t,\mathbf{u}_t),\ \text{约束}$$
- **直接法**：把轨迹离散成决策变量，用非线性规划（SNOPT/IPOPT）求解；
- **配点法（collocation）**：在采样点约束动力学；
- **MPC**：滚动时域在线重规划（见 `ad-control`）。

接触约束（脚与地面）是难点，需互补条件或简化假设。

## 代码：Pinocchio 逆动力学

```python
import pinocchio as pin
# model = pin.buildModelFromUrdf("robot.urdf")
# data = model.createData()
q = pin.neutral(model)
v = pin.utils.zero(model.nv)
a = pin.utils.zero(model.nv)

# 逆动力学：给定 q,v,a 求关节力矩 τ = M(q)a + c(q,v) + g(q)
tau = pin.rnea(model, data, q, v, a)
print(tau)

# 末端雅可比
# J = pin.computeJointJacobian(model, data, q, frame_id)
```

## 面试追问链

- **Q：正动力学和逆动力学区别？** → 正：力矩→加速度（仿真）；逆：运动→力矩（控制前馈）。
- **Q：为什么 Pinocchio 快？** → Featherstone  articulated-body 算法 $O(n)$ 复杂度 + C++ 高效实现。
- **Q：雅可比在控制里怎么用？** → 速度映射、力控制 $\tau=J^\top F$、逆运动学、阻抗控制。
- **Q：轨迹优化的直接法 vs 间接法？** → 直接法离散轨迹直接优化（常用）；间接法基于最优性条件（Pontryagin）。
- **Q：MPC 为什么适合机器人？** → 滚动重规划能处理扰动与约束，实时性好。
- **Q：接触约束为什么难？** → 接触切换是混合系统、互补约束非光滑，需专门处理。
- **Q：Pinocchio 和 Drake 怎么选？** → Pinocchio 实时控制/RL 强；Drake 轨迹优化/分析工具全。
- **Q：动力学和运动学的区别？** → 运动学只管几何（位置/速度，不管力），动力学加入质量/力/力矩。

## 推荐学习资源

- [Pinocchio 文档](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/)
- [Drake 文档](https://drake.mit.edu/)
- [Modern Robotics 教材](https://modernrobotics.northwestern.edu/)

## 关联技能点

→ `ad-geo`（旋转/坐标）、`robot-sdk`（本体控制）、`isaac`/`gazebo`（仿真）、`ad-control`（控制）、`rl-robot`（机器人 RL）、`policy-iface`（控制接口）
