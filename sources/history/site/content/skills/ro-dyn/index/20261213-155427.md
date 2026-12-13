+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "动力学（拉格朗日/RNEA）"
skill_id = "ro-dyn"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Euler-Lagrange 推导、M/C/g 标准动力学、牛顿-欧拉递推与接触互补问题。"
math = true
+++

# 动力学（拉格朗日/RNEA）

> **等级**：进阶 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-dyn`

## 技能概述

机器人动力学回答"给定力矩会产生什么运动"以及"要实现期望运动需要多大力矩"。拉格朗日法从能量出发得到结构清晰的 $M(q)\ddot q+C(q,\dot q)\dot q+g(q)$；牛顿-欧拉法从刚体受力出发，通过递归计算适合实时逆动力学；接触动力学再引入约束力、摩擦锥和互补条件，是抓取、行走和人机协作的基础。

主线：**能量/受力建模 → 标准形式 → 正/逆动力学 → 接触约束 → 控制与仿真**。

```mermaid
flowchart TD
    A[构型 q qdot qddot] --> B{Euler-Lagrange}
    A --> C{Newton-Euler Recursion}
    B --> D[M qddot + C qdot + g = tau]
    C --> D
    D --> E[正动力学: tau -> qddot]
    D --> F[逆动力学: qddot -> tau]
    F --> G[计算力矩控制]
    E --> H[仿真推进]
    D --> I[接触: J^T lambda + 互补条件]
    I --> J[抓取/行走/碰撞]
```

## 核心机制

### 1. Euler-Lagrange

定义拉格朗日量 $L=T-V$：
$$
\frac{d}{dt}\frac{\partial L}{\partial \dot q}-\frac{\partial L}{\partial q}=\tau
$$

对串联机械臂 $T=\frac12\dot q^\top M(q)\dot q$，可导出标准形式：
$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)+\tau_f=\tau
$$

其中 $M$ 惯量矩阵对称正定，$C\dot q$ 包含科氏与离心项，$g$ 是重力广义力，$\tau_f$ 表示摩擦。

### 2. 递归牛顿-欧拉（RNEA）

正向递推：
- 从基座到末端计算每个连杆的角速度、线速度、角加速度、质心加速度。
- 反向递推：从末端到基座计算每个连杆受力与关节力矩。

逆动力学 RNEA 复杂度为 $O(n)$，是实时控制常用算法；正动力学可通过关节力平衡联合求解加速度。

### 3. 接触动力学

接触约束用雅可比与接触力表示：
$$
M\ddot q+C\dot q+g=\tau+J_c^\top\lambda
$$

法向互补条件：
$$
0\le \lambda_n\perp d(q)\ge 0
$$

摩擦锥常用近似：
$$
\|t\|\le \mu\lambda_n
$$

求解方式包括：
- LCP / NCP 互补问题求解。
- 软接触模型：弹簧-阻尼近似。
- 冲量模型：处理碰撞瞬时速度跳变。
- Trajectory Optimization 中把接触模式作为离散变量。

## 代码骨架：逆动力学与控制前馈

```python
def inverse_dynamics(robot, q, dq, ddq):
    M = robot.mass_matrix(q)
    C = robot.coriolis(q, dq)
    g = robot.gravity(q)
    return M @ ddq + C @ dq + g

def contact_dynamics(robot, q, dq, tau, Jc, lambda_c):
    M = robot.mass_matrix(q)
    C = robot.coriolis(q, dq)
    g = robot.gravity(q)
    ddq = np.linalg.solve(M, tau + Jc.T @ lambda_c - C @ dq - g)
    return ddq
```

工程要点：
- 质量矩阵随构型变化，忽略 $C\dot q$ 会在高速运动产生明显误差。
- 接触力需要满足摩擦锥，否则仿真中会出现"穿透"或"打滑"。
- 逆动力学结果要做力矩饱和与奇异性检查。
- 浮点积分建议使用 semi-implicit Euler 或更高阶积分器。

## 对比表

| 方法 | 推导出发点 | 优点 | 缺点 |
|---|---|---|---|
| Euler-Lagrange | 能量 | 结构清晰，便于控制与辨识 | 符号推导复杂 |
| Newton-Euler | 受力平衡 | 可递归，适合实时 | 接触扩展较繁琐 |
| Kane 方法 | 广义速率与偏速度 | 高效，适合多体 | 学习曲线较陡 |
| 软接触 | 弹簧阻尼 | 实现简单 | 参数敏感、可能穿透 |
| 互补接触 | 约束优化 | 物理一致 | 求解复杂、模式切换难 |

## 面试追问链

- **Q：$M(q)$ 为什么依赖构型？** → 连杆相对位置变化会改变整体惯量分布，所以惯量矩阵是关节角函数。
- **Q：$C(q,\dot q)\dot q$ 能不能忽略？** → 低速时可近似忽略，高速/大加速度时必须保留，否则控制前馈偏差大。
- **Q：RNEA 为什么是 $O(n)$？** → 利用树状连杆结构把计算沿链正向和反向各递推一次。
- **Q：接触动力学为什么难？** → 接触模式离散切换、互补条件非光滑，摩擦锥也引入不等式约束。
- **Q：正动力学和逆动力学的输入/输出分别是什么？** → 正动力学输入力矩求加速度，逆动力学输入期望加速度求力矩。
- **Q：控制器为什么要用到动力学模型？** → 前馈抵消非线性项，反馈只处理残差，能提高轨迹跟踪精度。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [Featherstone: Rigid Body Dynamics Algorithms](https://royfeatherstone.org/spatial/index.html)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)

## 关联技能点

→ `math-calc`、`ro-diffgeo`、`ro-kin`、`ro-control`、`contact-mech`、`robot-numopt`

