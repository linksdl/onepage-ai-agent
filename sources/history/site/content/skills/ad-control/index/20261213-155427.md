+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "控制理论（车辆）"
skill_id = "ad-control"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "车辆控制：PID 与抗饱和、LQR/Riccati、纯追踪/Stanley 横向控制、ACC 与串稳定性，含对比表与面试追问链。"
math = false
+++

# 控制理论（车辆）

> **等级**：基础 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`ad-control`

## 技能概述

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

## PID 与抗饱和

$$u(t)=K_p e(t)+K_i\int_0^t e(\tau)d\tau+K_d\frac{de(t)}{dt}$$

- **P（比例）**：响应快，但有余差；
- **I（积分）**：消除稳态误差，但易引起超调与**积分饱和**（执行器饱和时误差持续累积，退饱和后大幅超调）；
- **D（微分）**：预测趋势、抑制超调，但对噪声敏感，常加低通滤波。

**抗饱和（anti-windup）**：检测到执行器饱和时，冻结或回退积分项（clamping / back-calculation），防止积分器"憋"出大超调。这是工程落地必备。

## LQR 与 Riccati 方程

对线性系统 $\dot x=Ax+Bu$，LQR 求反馈 $u=-Kx$ 使二次代价 $J=\int (x^TQx+u^TRu)dt$ 最小：

- $K=R^{-1}B^TP$，其中 $P$ 解**连续代数 Riccati 方程（CARE）**：
  $$A^TP+PA-PBR^{-1}B^TP+Q=0$$
- **Q** 权衡状态偏差权重，**R** 权衡控制能量；调 Q/R 是控制性能与能耗/平顺性的折中；
- 优点：有稳定性保证、计算量小（$K$ 可离线算）；缺点：依赖线性模型与全状态可测（或配观测器，见 `ad-filter`）。

## 横向控制：纯追踪与 Stanley

| 方法 | 核心思想 | 特点 |
| --- | --- | --- |
| 纯追踪 Pure Pursuit | 在后轴前方取"前视点"，计算到达该点的圆弧曲率 $\kappa=2y/L_d^2$ | 简单鲁棒，前视距离影响稳定性；高速易切弯 |
| Stanley | 综合**航向误差**与前轴**横向误差** $\delta=\psi_e+\arctan(k e_{ct}/v)$ | 低速稳定、收敛快，适合精确跟踪 |
| LQR 横向 | 基于误差状态空间模型求最优反馈 | 系统性、可处理动力学，依赖模型 |

前视距离 $L_d$ 常随速度增大（高速看远、低速看近），否则高速时容易震荡或切弯。

## 纵向 ACC 与串稳定性

自适应巡航（ACC）根据前车距离/相对速度调节自身加速度，常用间距策略：

$$d_{des}=d_0+T\cdot v$$

（期望间距 = 静止间距 + 时距 × 自车速度）再用 PID/LQR 跟踪该间距。

**串稳定性（string stability）**：车队中前车的扰动沿队列传播时不应被放大。判据是传递函数的幅值 $|G(s)|\le 1$（扰动不放大）。时距 $T$ 是平衡点：$T$ 太小易不稳定、太大通行效率低。这是协同自适应巡航（CACC）和编队控制的核心指标。

## 面试追问链

1. **Q**：PID 的积分项有什么作用，为什么要抗饱和？
   **A**：积分消除稳态误差；但执行器饱和后误差持续积分会"憋"出很大积分值，退饱和时造成大超调。抗饱和在饱和时冻结/回退积分避免这一情况。
2. **Q**：LQR 中 Q 和 R 怎么调？
   **A**：Q 加大状态误差惩罚，响应快但控制激进；R 加大控制代价，更省能量/平顺但响应慢。通过试凑或权重归一化在性能与能耗间折中。
3. **Q**：纯追踪的前视距离如何影响控制？
   **A**：前视距离大，跟踪平滑、稳定但会切弯、响应慢；太小则震荡甚至不稳定。通常随车速增大而增大。
4. **Q**：什么是串稳定性，为什么 ACC 关注它？
   **A**：指前车速度扰动沿车队向后传播时不被逐级放大。若不串稳定，轻微刹车会被放大成后车急刹甚至追尾，是编队/巡航安全的关键。

## 推荐学习资源

- [Modern Robotics 控制章节](https://modernrobotics.northwestern.edu/)
- [MPC 综述 (arXiv:1907.06709)](https://arxiv.org/abs/1907.06709)
- [Stanley 控制器论文 (PDF)](https://www.sciencedirect.com/science/article/pii/S1474667016434211)
- [车辆动力学与控制教材](https://www.amazon.com/Vehicle-Dynamics-Control-Thomas-Gillespie/dp/1111346969)

## 关联技能点

→ `ad-filter`、`slam`、`ad-guardrail`、`ad-hw`、`ad-percep-lib`、`mpc`

