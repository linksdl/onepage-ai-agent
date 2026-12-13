+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "控制论（机器人）"
skill_id = "ro-control"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "机器人控制：计算力矩法、阻抗/导纳控制、LQR、自适应控制与 Lyapunov 稳定性。"
math = true
+++

# 控制论（机器人）

> **等级**：进阶 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-control`

## 技能概述

机器人控制把期望运动变成关节力矩或电机指令。位置控制只关心"到不到"，而真实机器人还要处理动力学耦合、摩擦、接触、模型误差和外部扰动。计算力矩法用模型把非线性系统反馈线性化；阻抗/导纳控制调节机器人与环境之间的力-运动关系；LQR 和自适应控制分别处理最优性与模型不确定性；Lyapunov 方法给出稳定性证明工具。

主线：**动力学模型 → 误差定义 → 控制律 → 稳定性分析 → 安全约束与实机调参**。

```mermaid
flowchart TD
    A[期望轨迹 q_d qdot_d qddot_d] --> B[状态反馈 q qdot]
    B --> C[动力学模型 M C g]
    C --> D[控制律选择]
    D -->|计算力矩| E[反馈线性化 + PD]
    D -->|阻抗/导纳| F[力-运动关系 shaping]
    D -->|LQR| G[状态反馈最优控制]
    D -->|自适应| H[在线参数估计]
    E --> I[力矩指令 τ]
    F --> I
    G --> I
    H --> I
    I --> J[机器人本体与环境]
    J --> B
```

## 核心机制

### 1. 刚体动力学

常见形式：
$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau+\tau_{\mathrm{ext}}
$$

其中 $M(q)$ 是惯量矩阵，$C$ 包含科氏力与离心力，$g$ 是重力项，$\tau_{\mathrm{ext}}$ 是接触外力。

### 2. 计算力矩法

令跟踪误差 $e=q_d-q$，控制律：
$$
\tau=M(q)\big(\ddot q_d+K_D\dot e+K_P e\big)+C(q,\dot q)\dot q+g(q)
$$

代入动力学可得：
$$
\ddot e+K_D\dot e+K_P e=0
$$

若 $K_P,K_D$ 正定，误差系统渐近稳定。缺点是依赖精确模型，模型误差和饱和会破坏线性化效果。

### 3. 阻抗与导纳控制

- **阻抗控制**：规定机器人表现出的"质量-阻尼-刚度"：
$$
M_d\ddot e+D_d\dot e+K_d e=F_{\mathrm{ext}}
$$
- **导纳控制**：测到外力后生成期望运动：
$$
M_d\ddot x_d+D_d\dot x_d+K_d x_d=F_{\mathrm{ext}}
$$

二者区别是"输入力还是输出力"。阻抗更适合高刚度力矩控制平台，导纳常用于位置控制机械臂或末端力控接口。

### 4. LQR 与自适应控制

线性系统 $\dot x=Ax+Bu$，最小化：
$$
J=\int_0^\infty (x^\top Qx+u^\top Ru)\,dt
$$
解得状态反馈 $u=-Kx$，$K=R^{-1}B^\top P$，$P$ 来自 Riccati 方程。

自适应控制在参数未知时在线估计 $\hat\theta$，并用 Lyapunov 函数证明参数误差与跟踪误差有界：
$$
\dot V\le 0
$$

## 代码骨架

```python
def computed_torque(robot, q, dq, q_des, dq_des, ddq_des, kp, kd):
    e = q_des - q
    de = dq_des - dq
    M = robot.mass_matrix(q)
    C = robot.coriolis(q, dq)
    g = robot.gravity(q)
    qdd_cmd = ddq_des + kp @ e + kd @ de
    return M @ qdd_cmd + C @ dq + g

def admittance_step(x, dx, f_ext, mass, damping, stiffness, dt):
    acc = (f_ext - damping * dx - stiffness * x) / mass
    dx = dx + acc * dt
    x = x + dx * dt
    return x, dx
```

实机要点：
- 先做重力补偿与摩擦辨识，再上高级控制律。
- 力矩饱和、积分抗饱和和采样延迟必须显式处理。
- 接触任务要先做安全限速和软限位。
- 仿真到实机迁移时，接触参数和摩擦模型最容易失配。

## 对比表

| 方法 | 建模需求 | 接触友好度 | 鲁棒性 | 典型场景 |
|---|---:|---:|---:|---|
| PD 位置控制 | 低 | 低 | 中 | 自由空间轨迹跟踪 |
| 计算力矩法 | 高 | 中 | 依赖模型 | 高速高精度轨迹 |
| 阻抗控制 | 中高 | 高 | 中 | 打磨、拖动、人机协作 |
| 导纳控制 | 中 | 高 | 中 | 位置控制臂力控 |
| LQR | 中 | 低中 | 中 | 线性/局部最优调节 |
| 自适应控制 | 中高 | 中 | 参数漂移时需监控 | 负载变化、模型不确定 |

## 面试追问链

- **Q：计算力矩法为什么能线性化系统？** → 它用逆动力学抵消 $M\ddot q+C\dot q+g$，使闭环误差成为线性 PD 系统。
- **Q：阻抗和导纳怎么区分？** → 阻抗控制输入运动、输出力；导纳控制输入力、输出运动。
- **Q：LQR 为什么适合局部稳定控制？** → 它在线性化附近给出二次代价最优的状态反馈，计算可离线求解 Riccati 方程。
- **Q：Lyapunov 函数在控制里有什么用？** → 构造能量-like 标量并证明其导数负定，从而证明稳定性或收敛性。
- **Q：模型不准怎么办？** → 鲁棒控制、自适应控制、扰动观测器、在线辨识，或降低速度并加入保底反馈。
- **Q：为什么接触任务不能只用位置控制？** → 微小位置误差会产生巨大接触力，必须调节力-运动关系或加入柔顺性。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：底层控制（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 4「底层控制」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`机器人底层控制：从电机伺服到柔顺接触`、`1. 为什么具身策略需要底层控制`、`2. 电机、传动与伺服环`、`2.1 从电流到关节力矩`、`2.2 典型伺服环层级`、`3. 位置、速度、力矩控制与 MIT Mode`、`3.1 三类基础命令`、`3.2 MIT Mode 究竟是什么`、`4. 阻抗、导纳与柔顺控制`、`4.1 先区分“柔顺”与“阻抗”`、`4.2 笛卡尔阻抗`、`4.3 导纳控制`、`5. 接触任务中的力/位混合控制`、`6. AI Policy 应该输出什么动作`、`7. 仿真执行器与真实硬件对齐`、`8. 案例：TRON2 与多指灵巧手`、`9. 调参与安全验证顺序`、`10. 自测题与关键结论`

完整推导、公式与案例见课程原文：[底层控制 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [ROS 2 Control 官方文档](https://control.ros.org/)
- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)

## 关联技能点

→ `kinematics`、`motion-control`、`contact-mech`、`tactile`、`quadruped-rl`、`humanoid-wholebody`
