+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "控制理论"
skill_id = "ro-control"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 11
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


<!-- course-full-migration:foundation-of-embodied-ai -->
## 机器人底层控制：从电机伺服到柔顺接触

<!-- course-meta:start -->

| 项目 | 说明 |
|---|---|
| 课程定位 | 衔接《机器人动力学》《运动控制强化学习》与真实执行器接口，不重复完整动力学推导 |
| 适用范围 | 机械臂、足式机器人与多指灵巧手；厂家模式和硬件数值需按实际 SDK 核实 |
| 先修知识 | 关节位置/速度、Jacobian、刚体动力学方程、基本反馈控制 |
| 文档核验日期 | 2026-10-29 |
| 许可 | CC BY-NC-SA 4.0 · Xiong Zeng and contributors |

<!-- course-meta:end -->

<!-- course-toc:start -->
**本章知识地图**

```mermaid
flowchart LR
  A["AI Policy / 轨迹目标"] --> B["位置 / 速度 / 力矩指令"]
  B --> C["PD、MIT / 阻抗 / 导纳"]
  C --> D["电机、减速器与传动"]
  D --> E["机器人接触环境"]
  E --> F["状态 / 力反馈"]
  F --> C
  F --> A
```
<!-- course-visual:end -->

### 1. 为什么具身策略需要底层控制

VLA、WAM、模仿学习或 RL Policy 可以输出末端位姿、关节位置、关节速度或力矩，但**策略输出的动作并不等于电机实际执行的动作**。相同的目标关节角，在两个不同刚度、阻尼、限流和延迟的控制器上可能产生不同的过冲、接触力和滑移行为。

将系统分为三个层级：**任务/基础模型**决定做什么；**运动控制或技能策略**生成连续目标；**执行器控制器**在真实硬件的速度、力矩和温度限制下实现这些目标。低层控制并非 RL 的竞争对手，而是 RL 可以依赖的一部分物理闭环。

本讲重点是“理解并选择现有控制接口”，不是编写电机固件。学习完成后应能：读懂 SDK 中的控制模式；识别 MIT Mode 与阻抗控制的关系；判断仿真中的 PD 是否对应真机；为接触任务选择可验证的控制架构。

<a id="course-section-02"></a>

### 2. 电机、传动与伺服环

#### 2.1 从电流到关节力矩

在简化的永磁电机模型中，电机轴力矩近似满足

$$
\tau_m=K_t i_q,\qquad \tau_j\approx \eta N\tau_m,
$$

其中 $K_t$ 是力矩常数，$i_q$ 是产生转矩的电流分量，$N$ 是减速比，$\eta$ 是传动效率。**不能仅凭最大电流就得到准确的关节最大力矩**：还需要电机常数、传动比、效率、持续/峰值限流及温度降额等信息；复杂连杆、腱绳或差动传动需要位置相关的力矩映射。

电机转子惯量经理想刚性减速器反射到关节侧的近似值为

$$
J_{\mathrm{ref}}\approx N^2J_m.
$$

它解释了为何连杆惯量相同的机器人也可能具有不同的加速响应和背驱特性。对实际灵巧手还需要考虑摩擦、齿隙、传动柔顺和电流/速度饱和。

#### 2.2 典型伺服环层级

| 环路 | 目标与输入 | 关注点 |
|---|---|---|
| 电流环 | 驱动电流跟踪目标电流 | 电机驱动器内部、带宽与电流保护 |
| 速度环 | 根据速度误差生成电流/力矩请求 | 阻尼、摩擦补偿、稳定性 |
| 位置环 | 根据位置误差生成速度或力矩请求 | 跟踪精度、超调、抗干扰 |
| 任务/策略环 | 输出目标位姿、轨迹或动作块 | 感知延迟、反馈新鲜度、任务成功率 |

典型系统常采用级联控制，但并非每个设备都开放所有环路。必须查明 **SDK 指令在哪里生效、反馈在哪里测量、设备内部还有哪些控制和限幅**。

<a id="course-section-03"></a>

### 3. 位置、速度、力矩控制与 MIT Mode

#### 3.1 三类基础命令

- **Position control**：发送 $q_d$，设备内部跟踪目标。适合多数关节运动、示教复现和位置动作 RL；不能假设一条指令会瞬间达到目标。
- **Velocity control**：发送 $\dot q_d$，适合连续伺服与速度型运动；必须防止位置积分漂移和越限。
- **Torque/effort control**：发送 $\tau_d$ 或对应驱动命令，能直接影响接触动力学；需要更严格的状态观测与独立安全保护。

对常见的显式 PD 形式，

$$
\tau_{\mathrm{cmd}}=K_p(q_d-q)+K_d(\dot q_d-\dot q)+\tau_{\mathrm{ff}},
\qquad \tau_{\mathrm{applied}}=\mathrm{sat}(\tau_{\mathrm{cmd}}).
$$

如果控制器只开放位置目标，$K_p$ 与 $K_d$ 可能固定在固件中，外部并不能随意设定。

#### 3.2 MIT Mode 究竟是什么

**MIT Mode 通常是一类执行器命令接口/控制模式的名称，而不是一套与阻抗控制并列的普适控制理论。** 许多支持此模式的电机接受 $(q_d,\dot q_d,K_p,K_d,\tau_{\mathrm{ff}})$，在内部按 PD 加力矩前馈计算输出。具体报文字段、参数单位、限幅、模式切换和是否真的可调均依赖厂商。

| 命令配置 | 近似行为 | 限制 |
|---|---|---|
| $K_p>0$, $K_d>0$, $\tau_{\mathrm{ff}}=0$ | 关节弹簧-阻尼跟踪 | 不是自动保证接触安全的力控 |
| $K_p=0$, $K_d>0$ | 粘性阻尼/速度响应 | 需确认固件与驱动限流语义 |
| $K_p=K_d=0$, $\tau_{\mathrm{ff}}\neq0$ | 力矩前馈主导 | 更接近力矩命令，风险更高 |

**MIT Mode 的可配置 PD 形式可实现一种关节空间的弹簧-阻尼行为，但不等同于具备精确末端阻抗。** 实际刚度受到伺服带宽、传动摩擦、关节耦合和饱和影响。

<a id="course-section-04"></a>

### 4. 阻抗、导纳与柔顺控制

#### 4.1 先区分“柔顺”与“阻抗”

**柔顺控制（compliant control）**指机器人在外力作用下允许受控位移或调整运动的更大类方法。**阻抗控制（impedance control）**规定运动偏差与交互力之间的动态关系；**导纳控制（admittance control）**通常从测得的外力生成运动参考。因此“柔顺控制 = 阻抗控制”并不严格。

关节阻抗的简化形式为

$$
\tau=K_q(q_d-q)+D_q(\dot q_d-\dot q)+g(q),
$$

这里 $g(q)$ 表示模型重力补偿。这个表达式更适合具有可用关节力矩接口的系统；若只开放位置模式，不能宣称发送 $q_d$ 就等价于完整阻抗控制。

#### 4.2 笛卡尔阻抗

末端空间的简化目标 wrench 为

$$
F_d=K_x(x_d-x)+D_x(\dot x_d-\dot x),\qquad
\tau\approx J(q)^\top F_d+g(q).
$$

对 6D 位姿，应明确姿态误差、速度与力矩都表达在哪个坐标系。完整的操作空间控制还可能包含惯性、科氏项、零空间运动和接触约束。关节 PD **不能仅通过调节相同数值的 $K_p$ 就获得相同的笛卡尔刚度**。

#### 4.3 导纳控制

一种理想化导纳模型为

$$
M_a\ddot x_r+D_a\dot x_r+K_a(x_r-x_0)=F_{\mathrm{ext}},
$$

其中传感的外力 $F_{\mathrm{ext}}$ 改变参考轨迹 $x_r$，然后交由内部位置/速度控制器跟踪。它适用于“可读取外力、有稳定位置伺服、但没有直接力矩接口”的情形；力传感噪声、滤波延迟及内环带宽会直接影响稳定性。

| 维度 | 阻抗控制 | 导纳控制 |
|---|---|---|
| 典型输入 | 位置/速度误差 | 测量的外部力/力矩 |
| 典型输出 | 目标关节力矩或 wrench | 修正后的运动参考 |
| 更自然的硬件条件 | 可用低延迟力矩接口 | 稳定位置控制 + 可信外力估计 |
| 常见风险 | 模型误差、饱和、接触不稳定 | 力估计偏差、滤波与内环延迟 |

低刚度不必然意味着安全。系统仍需要能量、速度、力矩、碰撞和停止条件的独立约束。

<a id="course-section-05"></a>

### 5. 接触任务中的力/位混合控制

插入、拧动、打磨或沿桌面滑动时，希望某些方向跟踪轨迹、另一些方向限制接触力。**Hybrid Force/Position Control** 用任务坐标系中的选择矩阵区分两个子空间，概念上可写为

$$
F_{\mathrm{cmd}}=S F_{\mathrm{motion}}+(I-S)F_{\mathrm{force}},
$$

其中 $S$ 必须与任务约束、坐标系及自由度定义一致，不能任意把矩阵分量混合。实际实现还要处理摩擦、接触切换、力传感器、Jacobian 奇异和控制限幅。

对于多指灵巧手，指尖力不等于电机电流；抓持力还受接触位置、传动结构、摩擦和其他手指耦合影响。只读到电流并不意味着已测得准确的法向接触力。

<a id="course-section-06"></a>

### 6. AI Policy 应该输出什么动作

| 策略动作 | 推荐接法 | 主要误差来源 |
|---|---|---|
| 关节目标 $q_d$ | 位置伺服或可配置 PD | 增益/限流、延迟、零位与关节顺序 |
| 关节增量 $\Delta q$ | 目标更新 + 限幅、滤波 | 积分漂移、步长及频率 |
| 末端增量 $\Delta x$ | IK 或操作空间控制器 | 坐标系、奇异位形、关节可达性 |
| 力/力矩请求 | 力矩接口或专用力控层 | 估计误差、接触切换、安全边界 |
| Action Chunk | 有时间戳的轨迹缓存 + 内环跟踪 | 块拼接、过期指令、异步推理 |

对 **Motion Tracking RL**，推荐从关节目标 + 明确的 PD/执行器模型开始；对 **VLA/WAM**，推荐输出有坐标约定的末端或关节目标，再通过安全控制层执行。只有在硬件和保护机制充分核实后才考虑直接输出力矩。两条路线都不应绕过独立的安全层。

<a id="course-section-07"></a>

### 7. 仿真执行器与真实硬件对齐

Isaac Lab 中 `ImplicitActuator` 将 PD 参数交给物理求解器；`IdealPDActuator` 在仿真步上显式计算并裁剪力矩。相同的 $K_p,K_d$ **不保证两种数值执行路径在接触、饱和、较大步长下完全等价**。此外还有 `DCMotor`、`DelayedPDActuator`、学习型执行器等模型。MuJoCo 也区分 actuator 输入、传动、激活状态和输出力/限幅。[1–2]

仿真到真实应记录一份**控制接口合同**：关节名称/顺序、单位、零位、动作模式、$K_p,K_d$（是否可设置）、电流/力矩/速度限幅、控制周期、命令传输延迟、状态估计频率及时间戳。

推荐用受保护的低幅值单关节响应检验：上升时间、超调、稳态误差、命令到响应延迟、不同速度下的摩擦与限幅；接触测试必须在独立的力/电流/速度保护下进行。不要用“调大随机化范围”代替对明显的接口语义错误进行修复。

<a id="course-section-08"></a>

### 8. 案例：TRON2 与多指灵巧手

任务：机械臂移动到桌面上的螺丝刀附近，灵巧手抓取并旋转。可分两条教学路线：

1. **位置控制路线**：高层 Policy 输出手掌目标与手指 $q_d$；机械臂经 IK/轨迹器、手指经位置伺服执行；通过视觉与关节反馈闭环修正。
2. **柔顺接触路线**：若相应硬件确实开放并支持合格的力矩/阻抗接口，则在接触阶段采用关节/笛卡尔阻抗；若只开放位置接口，研究外层导纳和受限位置伺服，并明确不能得到哪些保证。

**设备边界**：本案例不声称 TRON2、Revo3 或 Wuji Hand2 具备任意一种控制模式，也不提供这些设备的实际最大频率、力矩、增益或 CAN/EtherCAT 连接方式。课程实践前必须以所用固件版本和 SDK 为准，确认能否查询执行状态与错误码。

比较实验保持相同 Policy、动作空间、初始物体姿态及安全边界，分别报告成功率、接触峰值、指尖滑移、实际关节跟踪误差与故障停止次数。仅凭最终成功率无法解释接触控制质量。

<a id="course-section-09"></a>

### 9. 调参与安全验证顺序

1. **静态核验**：关节顺序、单位、坐标系、急停、硬限位和命令超时；确保硬件固有保护独立于 Policy。
2. **无负载、低幅值验证**：逐轴检查方向、速度、过冲及实际反馈；先记录基线再更改增益。
3. **自由空间轨迹**：测量不同速度/加速度下的跟踪误差、温升、延迟和限流情况。
4. **受保护的轻接触**：仅在设备允许、风险已评估的情形下测试，限制接触力与能量，配备可操作的停止机制。
5. **复杂任务**：逐步增加物体、遮挡、接触和视觉延迟扰动；日志中同时保存 command 与 executed state。

**不可直接沿用示例参数。** 刚度、阻尼、速度、力矩阈值必须依据硬件规格、负载、控制周期和安全评估确定，特别是灵巧手的每个关节可能具有不同的传动和动力学。

<a id="course-section-10"></a>

### 10. 自测题与关键结论

1. 为什么“最大电流”不足以准确推算每个手指关节的最大力矩？
2. MIT Mode 的五类命令参数与关节阻抗模型有何联系？
3. 为什么只开放位置命令的机器人不一定能直接实现力矩阻抗控制？
4. 阻抗与导纳各需要哪些反馈量？控制稳定性会受到哪些延迟影响？
5. 为什么必须记录仿真与真机的执行器模型，而不能只报告 Policy 的动作维数？

**一句话总结**：具身策略定义“期望动作”，底层控制决定“真实动态响应”；可靠 Sim-to-Real 的前提是动作语义、执行器动态、时序和安全边界一致。

<a id="course-section-11"></a>

### 参考资料

1. [NVIDIA Isaac Lab — Actuators](https://docs.nvidia.com/isaaclab/concepts/actuators)（隐式与显式执行器、限幅和延迟）。
2. [MuJoCo — Computation / Actuation Model](https://mujoco.readthedocs.io/en/stable/computation.html)（输入、传动与输出力）。
3. [CubeMars — Actuator Guide / MIT Mode](https://www.cubemars.com/how-to-use-cubemars-actuators.html)（MIT Mode 的典型厂商接口示例；不代表其他品牌）。
4. [Modern Robotics — Northwestern University](https://modernrobotics.northwestern.edu/)（控制与机器人动力学理论）。
5. [ROS 2 Control Documentation](https://control.ros.org/jazzy/)（控制器与硬件抽象）。
6. [课程配套：机器人动力学](Robot_Dynamics_Embodied_CN.md)；[运动控制强化学习](Embodied_Motion_Control_RL_Tutorial_ZH.md)；[Isaac / MuJoCo](Isaac_MuJoCo_RL_完整教程_中文.md)。

*说明：本讲为教学性控制架构分析，不构成针对具体机器人型号的安全操作说明或厂商功能承诺。新增原创内容使用 CC BY-NC-SA 4.0；第三方资料及原课程内容版权保持不变。*

<!-- merge:ro-control -->

## 并入：控制理论（车辆）

### 技能概述

自动驾驶控制层负责把规划好的轨迹/目标转化成**方向盘转角、油门、刹车**等执行指令，核心要求是**稳定、精确、舒适、抗扰**。经典方法包括：反馈控制基石 **PID**（含积分抗饱和）、最优控制 **LQR**（由 Riccati 方程求反馈增益）、横向几何控制 **纯追踪（Pure Pursuit）/ Stanley**（轨迹跟踪）、以及自适应巡航 **ACC** 的间距策略与**串稳定性**（车队不因前车扰动而放大振荡）。这些是理解 MPC（见 `ad-filter` 关联的规划控制）和现代学习控制的基础。

主线：**反馈基础 PID → 状态最优 LQR → 横向跟踪几何法 → 纵向 ACC → 稳定性分析**。

```mermaid
flowchart TD
    A[规划轨迹/目标] --> B[横向控制<br/>Pure Pursuit/Stanley]
    A --> C[纵向控制<br/>PID/ACC]
    B & C --> D[转角/加速度指令]
    D --> E[车辆动力学/执行器]
    E --> F[状态反馈]
    F --> B & C
    G[LQR 最优控制<br/>Riccati求K] --> D
```

### PID 与抗饱和

$$u(t)=K_p e(t)+K_i\int_0^t e(\tau)d\tau+K_d\frac{de(t)}{dt}$$

- **P（比例）**：响应快，但有余差；
- **I（积分）**：消除稳态误差，但易引起超调与**积分饱和**（执行器饱和时误差持续累积，退饱和后大幅超调）；
- **D（微分）**：预测趋势、抑制超调，但对噪声敏感，常加低通滤波。

**抗饱和（anti-windup）**：检测到执行器饱和时，冻结或回退积分项（clamping / back-calculation），防止积分器"憋"出大超调。这是工程落地必备。

### LQR 与 Riccati 方程

对线性系统 $\dot x=Ax+Bu$，LQR 求反馈 $u=-Kx$ 使二次代价 $J=\int (x^TQx+u^TRu)dt$ 最小：

- $K=R^{-1}B^TP$，其中 $P$ 解**连续代数 Riccati 方程（CARE）**：
  $$A^TP+PA-PBR^{-1}B^TP+Q=0$$
- **Q** 权衡状态偏差权重，**R** 权衡控制能量；调 Q/R 是控制性能与能耗/平顺性的折中；
- 优点：有稳定性保证、计算量小（$K$ 可离线算）；缺点：依赖线性模型与全状态可测（或配观测器，见 `ad-filter`）。

### 横向控制：纯追踪与 Stanley

| 方法 | 核心思想 | 特点 |
| --- | --- | --- |
| 纯追踪 Pure Pursuit | 在后轴前方取"前视点"，计算到达该点的圆弧曲率 $\kappa=2y/L_d^2$ | 简单鲁棒，前视距离影响稳定性；高速易切弯 |
| Stanley | 综合**航向误差**与前轴**横向误差** $\delta=\psi_e+\arctan(k e_{ct}/v)$ | 低速稳定、收敛快，适合精确跟踪 |
| LQR 横向 | 基于误差状态空间模型求最优反馈 | 系统性、可处理动力学，依赖模型 |

前视距离 $L_d$ 常随速度增大（高速看远、低速看近），否则高速时容易震荡或切弯。

### 纵向 ACC 与串稳定性

自适应巡航（ACC）根据前车距离/相对速度调节自身加速度，常用间距策略：

$$d_{des}=d_0+T\cdot v$$

（期望间距 = 静止间距 + 时距 × 自车速度）再用 PID/LQR 跟踪该间距。

**串稳定性（string stability）**：车队中前车的扰动沿队列传播时不应被放大。判据是传递函数的幅值 $|G(s)|\le 1$（扰动不放大）。时距 $T$ 是平衡点：$T$ 太小易不稳定、太大通行效率低。这是协同自适应巡航（CACC）和编队控制的核心指标。

### 面试追问链

1. **Q**：PID 的积分项有什么作用，为什么要抗饱和？
   **A**：积分消除稳态误差；但执行器饱和后误差持续积分会"憋"出很大积分值，退饱和时造成大超调。抗饱和在饱和时冻结/回退积分避免这一情况。
2. **Q**：LQR 中 Q 和 R 怎么调？
   **A**：Q 加大状态误差惩罚，响应快但控制激进；R 加大控制代价，更省能量/平顺但响应慢。通过试凑或权重归一化在性能与能耗间折中。
3. **Q**：纯追踪的前视距离如何影响控制？
   **A**：前视距离大，跟踪平滑、稳定但会切弯、响应慢；太小则震荡甚至不稳定。通常随车速增大而增大。
4. **Q**：什么是串稳定性，为什么 ACC 关注它？
   **A**：指前车速度扰动沿车队向后传播时不被逐级放大。若不串稳定，轻微刹车会被放大成后车急刹甚至追尾，是编队/巡航安全的关键。

### 推荐学习资源

- [Modern Robotics 控制章节](https://modernrobotics.northwestern.edu/)
- [MPC 综述 (arXiv:1907.06709)](https://arxiv.org/abs/1907.06709)
- [Stanley 控制器论文 (PDF)](https://www.sciencedirect.com/science/article/pii/S1474667016434211)
- [车辆动力学与控制教材](https://www.amazon.com/Vehicle-Dynamics-Control-Thomas-Gillespie/dp/1111346969)

### 关联技能点

→ `ad-filter`、`slam`、`safety-layer`、`ad-hw`、`ad-percep-lib`、`mpc`

<!-- course-full-migration:autodrive:规划控制理论-实战课程-261cabc9 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230718-规划控制理论&实战课程-ok · 第四章 常用控制算法

Path/Trajectory Tracking Methods in
Autonomous Driving
自动驾驶之心

Outline
自动驾驶之心
• Geometric-based Path Tracking Methods
• Pure Pursuit
• Stanley
• PID (Proportional-Integral-Derivative)
• Linear Quadratic Regulator (LQR)
• Case Study : LQR-based Path Tracking
• Model Predictive Control (MPC)
• Case Study : MPC-based Trajectory Tracking

Geometric-based Path Tracking Methods
自动驾驶之心

Base Idea
自动驾驶之心
• Geometric-based methods exploit geometric relationships between
the vehicle and the path resulting in control law solutions to the path
tracking problem.
• These methods often make use of a look ahead distance to measure
error ahead of the vehicle.
• The goal of the algorithm is to find out what the front wheel angle is at
each moment.

Geometric Vehicle Model
自动驾驶之心
• Simplify the four wheel car by combining the two front
wheels together and the two rear wheels together to
form a two wheeled model.
• R is the radius of the circle that the rear axle will travel
along at the given steering angle.
• This model approximates the motion of a car reasonably
well at low speeds and moderate steering angles.
Kinematic bicycle model
System state equation :

Pure Pursuit
自动驾驶之心
Pure Pursuit geometry
• The goal point (gx, gy) is determined from a look-ahead
distance ld from the current rear axle position to the
desired path.
• The pure pursuit method geometrically calculates the
curvature of a circular arc that connects the rear axle
location to a goal point on the path.

Pure Pursuit
自动驾驶之心
Pure Pursuit geometry
• α is the angle between the vehicle’s heading vector and
the look-ahead vector
• Using the simple geometric bicycle model, the steering
angle can be written as :
• the pure pursuit control law is given as :

Pure Pursuit
自动驾驶之心
Pure Pursuit geometry
• the pure pursuit control law :
• this control law can be gained by defining a new variable cross track
error eld to be the lateral distance between the heading vector and
the goal point.
• pure pursuit is a proportional controller of the steering angle operating
on a cross track error some look-ahead distance in front of the vehicle
and having a gain of 2/ld 2.

Pure Pursuit
自动驾驶之心
Pure Pursuit geometry
• In practice, the gain (look-ahead distance) is independently tuned
to be stable at several constant speeds, resulting in ld better
being assigned as a function of vehicle speed.

Pure Pursuit
自动驾驶之心
Snider J M. Automatic steering methods for autonomous automobile path tracking[J]. Robotics Institute, Pittsburgh, PA, Tech. Rep. CMU-RITR-09-08, 2009.

Stanley Method
自动驾驶之心
• The Stanley method was proposed by DARPA Grand
Challenge Team of Stanford University.
• Use the center of the front axle as the reference point.
• Consider both heading error and position error relative to the
closest point of the path.
Stanley: The Robot that Won the DARPA Grand Challenge

Stanley Method
自动驾驶之心
Stanley method geometry
• The Stanley method is a nonlinear feedback function of
the cross track error efa, measured from the center of the
front axle to the nearest path point (cx, cy) .
• θ is the heading of the vehicle and θp is the heading of the
path at (cx, cy)
Thrun S, Montemerlo M, Dahlkamp H, et al. Stanley: The robot that won the DARPA Grand Challenge[J]. Journal of field Robotics, 2006, 23(9): 661-692.

自动驾驶之心
Snider J M. Automatic steering methods for autonomous automobile path tracking[J]. Robotics Institute, Pittsburgh, PA, Tech. Rep. CMU-RITR-09-08, 2009.
Stanley Method

Proportional-Integral-Derivative Controller
自动驾驶之心

PID Controller
自动驾驶之心
A block diagram of a PID controller in a feedback loop
• The controller attempts to minimize the error over time by adjustment of a control variable u(t)
• The overall control function :

自动驾驶之心
The performance of the controller given different Kp params
• Proportional term
• The proportional term produces an output value that is
proportional to the current error value e(t). Kp called the
proportional gain constant.
• If the proportional gain is too high, the system can become
unstable.
• If the proportional gain is too low, the control action may be
too small when responding to system disturbances.
PID Controller

自动驾驶之心
The performance of the controller given different Ki params
• Integral term
• Because a non-zero error is required to drive it, a proportional
controller generally operates with a steady-state error.
• The steady-state error is the difference between the desired
final output and the actual one.
• The integral term tracks the cumulative error. the accumulated
error is multiplied by the integral gain Ki and added to the
controller output.
• If the integral gain is too high, it can cause overshoot the
reference value.
PID Controller

自动驾驶之心
The performance of the controller given different Kd params
• Derivative term
• The derivative of the error is calculated by determining the
slope of the error over time. multiply this rate of change by
the derivative gain Kd and added to the controller output.
• Derivative term estimates the future trend of error based
on the current rate of change.
• The more rapid the error change, the greater the damping
effect. It improves the settling time and stability of the
system.
PID Controller

自动驾驶之心
Effects of varying PID parameters
PID Controller

Linear Quadratic Regulator (LQR)
自动驾驶之心

自动驾驶之心
• LQR (Linear Quadratic Regulator), is a method of designing State Variable Feedback
(SVFB) controller.
• The Linear Quadratic Regulator (LQR) is a full state feedback optimal control law that
minimizes a quadratic cost function to regulate the control of linear system.
LQR Basis
• An optimal control at each time-stamp can be achieved (assuming infinite control horizon)
with the following formula:

自动驾驶之心
• Suppose we select:
LQR Basis
• The LQR control law :
• P is found by solving the Algebraic Riccati Equation (ARE) :
https://lewisgroup.uta.edu/Lectures/lqr.pdf
• Linear Quadratic(LQ) problem formulation :

自动驾驶之心
• The design procedure for finding the LQR feedback K is :
• Select design parameter matrices Q and R.
• Solve the algebraic Riccati equation for P.
• Find the SVFB u = −K ∙ x, where K = R−1BTP
Solve LQR
• Some commonly used tools for solving LQR
• MATLAB
• https://www.mathworks.com/help/control/ref/lti.lqr.html
• PYTHON
• https://web.math.princeton.edu/~cwrowley/python-control/generated/control.lqr.html

自动驾驶之心
• Bicycle model
Case Study
• LQR-based Path Tracking
Kinematic bicycle model
Gu T. Improved trajectory planning for on-road self-driving vehicles via combined graph search, optimization & topology analysis[D]. Carnegie Mellon University.

自动驾驶之心
Case Study
• LQR-based Path Tracking
• The lateral offset d is :
• Taking the derivative of each dimension of x, and
substitute the bicycle model into it.
• For lateral control, define the state vector as :

自动驾驶之心
Case Study
• LQR-based Path Tracking
• To construct the linear state equation, some assumptions
need to be made.
• assuming θ∗ − θ is small
• assuming small steering angle δ

自动驾驶之心
Case Study
• LQR-based Path Tracking
• The LQR-based path tracking formulation

自动驾驶之心
Case Study
• LQR-based Speed Tracking
• The LQR-based speed tracking formulation
Gu T. Improved trajectory planning for on-road self-driving vehicles via combined graph search, optimization & topology analysis[D]. Carnegie Mellon University.

自动驾驶之心
Case Study
• LQR-based Trajectory Tracking
LQR-based trajectory tracking for smooth and aggressive trajectories.

Model Predictive Control (MPC)
自动驾驶之心

自动驾驶之心
• Model predictive control (MPC) is an optimal control technique in which the calculated control actions
minimize a cost function for a constrained dynamical system over a finite, receding, horizon.
MPC Basis
• Model : given the dynamic system model.
• Prediction : predict future states.
• Control : generate the optimal policy.

自动驾驶之心
• Objective that is minimized
• Error to reference, Energy, ...
• System model to predict system states
• Linear, Nonlinear, ...
• Constraints that need to be satisfied
• Controls, States, Linear, Nonlinear, ...
MPC Basis
• Mathematical Formulation

自动驾驶之心
• At each time step, compute control by solving an open-loop optimization problem for the prediction horizon.
• Apply the first value of the computed control sequence.
• At the next time step, get the system state and re-compute.
MPC Basis
A discrete MPC scheme.

自动驾驶之心
• MPC and LQR are both expressions of optimal control, with different schemes of
setting up optimization costs.
• LQR optimizes across the entire time window (horizon) whereas MPC optimizes in
a receding time window.
• LQR has better global stability properties, but MPC often has more locally optimal.
• MPC makes no assumptions about linearity, it can handle hard linear/nonlinear
constraints as well as migration of a nonlinear system away from its linearized
operating point, both of which are major drawbacks to LQR.
MPC vs LQR
MPC LQR

自动驾驶之心
MPC Controller in Autonomous Driving
• System Model
xk+1 = xk + vkcosθk ∗ ∆t
yk+1 = yk + vksinθk ∗ ∆t
θk+1 = θk + vktanδk/L ∗ ∆t
vk+1 = vk + ak ∗ ∆t
xk+1
yk+1
θk+1
vk+1
= f(
xk
yk
θk
vk
, ak δk )
x
u

自动驾驶之心
• Given the planned trajectory and current state of vehicle, generate reference
states within prediction horizon.
MPC Controller in Autonomous Driving
• Generate Reference States

自动驾驶之心
MPC Controller in Autonomous Driving
• Mathematical Formulation
J = min
x,u
෍
i=0
N−1
q x, u + qN x, u
s. t. x0 = init_state
xk+1 = f xk, uk k = 0, ... , N − 1
xmin ≤ xk ≤ xmax k = 0, ... , N
umin ≤ uk ≤ umax k = 0, ... , N − 1
g x, u ≤ 0
xo
x1
x2
x3
x4
x5
refo
u4
u3
u2
u1
uo
ref1
ref5
ref4
ref3
ref2
ref states
mpc traj
applied control

自动驾驶之心
MPC Controller in Autonomous Driving
Cost Function Design
position x error qx_err = ෍
i=0
N
xi − ref_xi 2
position y error qy_err = ෍
i=0
N
yi − ref_yi 2
heading error qθ_err = ෍
i=0
N
θi − ref_θi 2
velocity error qv_err = ෍
i=0
N
vi − ref_vi 2
steering angle qsteer = ෍
i=0
N−1
δi 2
acceleration qacc = ෍
i=0
N−1
ai2
steering rate qdelta_steer = ෍
i=0
N−2
δi+1 − δi 2
jerk qdelta_acc = ෍
i=0
N−2
ai+1 − ai 2
Tracking Error Cost Smoothness Cost

自动驾驶之心
MPC Controller in Autonomous Driving
Constraints Design
• Bicycle model dynamic constraints :
xk+1 = xk + vkcosθk ∗ ∆t
yk+1 = yk + vksinθk ∗ ∆t
θk+1 = θk + vktanδk/L ∗ ∆t
vk+1 = vk + ak ∗ ∆t
• Initial state constraints :
x0 = initial_x
y0 = initial_y
θ0 = initial_θ
v0 = initial_v

自动驾驶之心
MPC Controller in Autonomous Driving
Constraints Design
• State/Control boundary constraints:
min_v ≤ vk ≤ max _v
min_a ≤ ak ≤ max _a
min_δ ≤ δk ≤ max _δ
min_ ሶδ ∗ ∆t ≤ δk+1 − δk ≤ max _ ሶδ ∗ ∆t
min_jerk ∗ ∆t ≤ ak+1 − ak ≤ max _jerk ∗ ∆t

自动驾驶之心
MPC Controller in Autonomous Driving

自动驾驶之心
CasADi Introduction
https://web.casadi.org/

自动驾驶之心
CasADi Introduction
https://web.casadi.org/blog/opti/
• Easy NLP modeling in CasADi with Opti

References
1. Snider J M. Automatic steering methods for autonomous automobile path tracking[J]. Robotics Institute, Pittsburgh, PA,
Tech. Rep. CMU-RITR-09-08, 2009.
2. Thrun S, Montemerlo M, Dahlkamp H, et al. Stanley: The robot that won the DARPA Grand Challenge[J]. Journal of field
Robotics, 2006, 23(9): 661-692.
3. https://en.wikipedia.org/wiki/Proportional%E2%80%93integral%E2%80%93derivative_controller
4. https://www.mathworks.com/discovery/optimal-control.html
5. https://lewisgroup.uta.edu/Lectures/lqr.pdf
6. Gu T. Improved trajectory planning for on-road self-driving vehicles via combined graph search, optimization & topology
analysis[D]. Carnegie Mellon University, 2017.
7. Zak S H. An introduction to model-based predictive control (mpc)[J]. lecture notes on ECE680, Purdue University, 2017.
8. https://en.wikipedia.org/wiki/Model_predictive_control
9. https://optimization.cbe.cornell.edu/index.php?title=Model_predictive_control
10. https://ceid.utsa.edu/ataha/wp-content/uploads/sites/38/2017/10/MPC_Intro.pdf
11. https://web.casadi.org/
自动驾驶之心

Thanks

<!-- course-full-migration:phyai:15-工业机器人控制课程-276473d8 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第十二讲_非线性系统控制-6.7 (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第十二讲:非线性系统控制

1. 回顾
线性系统控制
• 几种稳定
• 基于模型的控制
• 非线性→线性
• 动力学模型 mm ̈xx tt + bb ̇xx tt + kkxx(tt) = uu
• 轨迹跟踪 xxdes(tt)
• uu = mm ̈xxdes tt + KKppee tt + KKdd ̇ee tt + bb ̇xx tt + kkxx(tt)
• ̈ee + KKdd ̇ee + KKppee = 0

2. 机械臂位置控制
• 动力学模型 MM qq ̈qq + CC qq, ̇qq ̇qq + NN qq = ττ
• 控制
• 系统输入 ττ
• 轨迹跟踪 qqdes(tt)
• 误差 ee tt = qqdes tt − qq(tt)
• ττ = MM(qq) ̈qqdes tt + KKppee tt + KKdd ̇ee tt + CC(qq, ̇qq) ̇qq tt + NN qq MM qq 正定
• ττ = MM(qq) ̈qqdes tt + KKppee tt + KKdd ̇ee tt + KKii ∫0
tt
ee ττ ddττ + CC(qq, ̇qq) ̇qq tt + NN qq
• 使qqdes tt = qqdes,那么 ̈qqdes tt = ̇qqdes tt = 0
ττ = KKppee tt + KKdd (− ̇qq) + NN qq 定点位置伺服控制
Computed Torque Control
NN(qq, ̇qq) 考虑关节处所受外力

直流有刷电机
2. 机械臂位置控制
+
−
VV+
VV−
VVcommand

线性时不变自治系统 (LTI Autonomous System)
• ̇xx = AAxx, xx ∈ Rnn AA ∈ Rnn×nn
• 局部稳定也是全局稳定
• 渐进稳定 ⟺ AA特征值的实部均为负数
非线性系统
• ̇xx = ff(xx), xx ∈ Rnn ff: Rnn → Rnn
• 对平衡点 xx∗ = 0 进行线性化
• ̇xx = �∂∂∂∂ ∂∂∂∂ ∂∂=0 xx = AAxx
• AA特征值都在左半复平面, xx∗ = 0是局部渐进稳定
• AA某个特征值在右半复平面, xx∗ = 0不稳定
3. 李雅普诺夫稳定性原理

• Locally positive definite functions (lpdf)
• VV: Rnn → R
• If for some εε > 0 and some continuous, strictly increasing function αα: R+ → R,
VV 0, tt = 0 and VV(xx, tt) ≥ αα( xx ) ∀xx ∈ BBεε ∀tt ≥ 0
• BBεε = xx ∈ Rnn| xx < εε a ball of size εε around the origin
• VV 连续可微
1. VV 0 = 0
2. VV xx > 0 ∀xx ∈ BBεε and xx ≠ 0 e.g. VV xx = 1 − cos(xx)
• If VV xx ≥ 0, positive semi-definite function (psdf)
• Positive definite functions (pdf)
• VV: Rnn × R+ → R is a lpdf
• αα(pp) → ∞ aaaa pp → ∞
• e.g. VV xx = 1 2 xx2
• (Locally) Negative (semi-)definite functions ( (l)n(s)df )
3. 李雅普诺夫稳定性原理

李雅普诺夫定理
• ̇xx = ff(xx) xx ∈ Rnn ff: Rnn → Rnn ff 0 = 0 平衡点
• DD ⊂ Rnn domain containing the equilibrium point
• pdf VV: DD → R such that ̇VV is nsdf in DD
then equilibrium point is stable (Lyapunov) 李雅普诺夫稳定
• ̇VV is ndf ( ̇−VV is pdf)
then equilibrium point is asymptotically stable in DD 局部渐进稳定
3. 李雅普诺夫稳定性原理
DD = Rnn
Globally asymptotically stable 全局渐进稳定
构造Lyapunov is hard! Very hard!

李雅普诺夫定理
3. 李雅普诺夫稳定性原理
xx = 0 全局渐进稳定 xx = 0 渐进稳定

3. 李雅普诺夫稳定性原理
拉萨尔不变性原理 (LaSalle’s Invariance Principle)
• ̇xx = ff(xx) xx ∈ Rnn ff: Rnn → Rnn ff 0 = 0
• VV: DD ⊂ Rnn → R
• VV 0 = 0
• VV > 0 ∀xx ∈ DD\ 0
• ̇VV ≤ 0 ∀xx ∈ DD
• SS ⊆ DD ∀xx ∈ EE, ̇VV = 0
then Every solution in DD will converge to SS --- the largest invariant set
• If SS = 0 , 那么 xx∗ = 0 渐进稳定
pdf 正定函数

3. 李雅普诺夫稳定性原理
AA
线性系统
渐进稳定,也是指数稳定

3. 李雅普诺夫稳定性原理
不是lndf
Large invariant set SS 只包括了平衡点 xx = 0 渐进稳定

3. 李雅普诺夫稳定性原理
Computed torque
• ττ = MM(qq) ̈qqdes tt + KKppee tt + KKdd ̇ee tt + CC(qq, ̇qq) ̇qq tt + NN qq
• Convert a nonlinear system into a linear system ̈ee + KKdd ̇ee + KKppee = 0
PD control
• Design a linear controller based on the system linearization
• Locally stable
• Could be proved to be global stability by constructing a Lyapunov function
• ττ = KKppee tt + KKdd ̇ee tt

3. 李雅普诺夫稳定性原理
PD control
• Design a linear controller based on the system linearization
• Locally stable
• Could be proved to be global stability by constructing a Lyapunov function
• ττ = KKppee tt + KKdd ̇ee tt
• If ̇qqdes ≡ 0, MM qq ̈qq + CC qq, ̇qq ̇qq + KKdd ̇qq + KKpp qq − qqdes = 0
Skew symmetric
0Lyapunov + LaSalle’s
nsdf
pdf
qq = 0 稳定 渐进稳定关心原点处

3. 李雅普诺夫稳定性原理
PD control
• Design a linear controller based on the system linearization
• Locally stable
• Could be proved to be global stability by constructing a Lyapunov function
• ττ = KKppee tt + KKdd ̇ee tt
• If ̇qqdes ≡ 0, MM qq ̈qq + CC qq, ̇qq ̇qq + KKdd ̇qq + KKpp qq − qqdes = 0
then qq = qqdes 全局渐进稳定
• Trajectory tracking – augmented PD control law
ττ = MM qq ̈qqdes + CC qq, ̇qq ̇qqdes + NN qq, ̇qq + KKppee tt + KKdd ̇ee tt
在某个状态附近线性化,但是轨迹未必在这个点附近,因此KKpp和KKdd未必始终合适

4. 工作空间控制
Trajectory tracking control
• Computed torque
ττ = MM(qq) ̈qqdes tt + KKppee tt + KKdd ̇ee tt + CC(qq, ̇qq) ̇qq tt + NN qq
• Augmented PD control law
ττ = MM qq ̈qqdes + CC qq, ̇qq ̇qqdes + NN qq, ̇qq + KKppee tt + KKdd ̇ee tt
• Track 关节变量
• 比如控制机械臂的每个关节变量
• 直接以工作空间的视角来控制
• 比如直接控制手爪在空间中的位置

4. 工作空间控制
动力学方程
• MM qq ̈qq + CC qq, ̇qq ̇qq + NN qq, ̇qq = ττ
• ̇xx = JJ(qq) ̇qq 雅各比矩阵
• ̇qq = JJ−1 ̇xx ̈qq = JJ−1 ̈xx + dd ddtt (JJ−1) ̇xx
• MM qq JJ−1 ̈xx + MM qq dd ddtt JJ−1 + CC(qq, ̇qq)JJ−1 ̇xx + NN qq, ̇qq = ττ
• (JJT)−1MM qq JJ−1 ̈xx + (JJT)−1 MM qq dd ddtt JJ−1 + CC(qq, ̇qq)JJ−1 ̇xx + (JJT)−1NN qq, ̇qq = (JJT)−1ττ
�MM ̃CC �NN FF
�MM qq ̈xx + ̃CC qq, ̇qq ̇xx + �NN qq, ̇qq = FF

4. 工作空间控制
�MM qq ̈xx + ̃CC qq, ̇qq ̇xx + �NN qq, ̇qq = FF
• �MM(qq) symmetric and positive definite
• ̇�MM − 2 ̃CC ∈ Rnn×nn is a skew-symmetric matrix
Computed torque
Augmented PD control

4. 工作空间控制
�MM qq ̈xx + ̃CC qq, ̇qq ̇xx + �NN qq, ̇qq = FF
• �MM(qq) symmetric and positive definite
• ̇�MM − 2 ̃CC ∈ Rnn×nn is a skew-symmetric matrix
Computed torque
Augmented PD control

6. 总结
Lyapunov Control

感谢聆听
Thanks for Listening

