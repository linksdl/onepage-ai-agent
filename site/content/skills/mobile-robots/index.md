+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "移动机器人"
skill_id = "mobile-robots"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "移动机器人：差速/阿克曼/全向底盘运动学、四足步态与 WBC、人形 ZMP/MPC、自主导航分层架构，含运动学推导、对比表、代码与面试追问链。"
math = true
+++

# 移动机器人

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`mobile-robots`

## 技能概述

移动机器人按底盘形态分为轮式（差速/阿克曼/全向）和足式（四足/双足人形）。轮式底盘运动学简单、效率高，适合平坦环境；足式能跨越复杂地形但控制难度大。自主导航则是把"从 A 到 B"拆解成定位→全局规划→局部避障→控制的**分层架构**。本技能把这些本体形态的建模与控制放在一个框架下对比。

```mermaid
flowchart TD
    A[底盘形态] --> B[轮式: 差速/阿克曼/全向]
    A --> C[足式: 四足/双足]
    B --> D[运动学模型 → 速度指令]
    C --> E[步态/平衡控制: WBC/ZMP/MPC]
    D & E --> F[自主导航分层]
    F --> G[定位 → 全局规划 → 局部避障 → 控制]
```

## 轮式底盘运动学

| 底盘 | 自由度 | 运动学特点 | 场景 |
|---|---|---|---|
| 差速（两轮） | 2（v, ω） | $v_L,v_R$ 决定线速度/角速度，$v=(v_L+v_R)/2,\ \omega=(v_R-v_L)/L$ | 室内 AGV、原地转向 |
| 阿克曼（汽车） | 2（v, δ） | 前轮转向、最小转弯半径约束，非完整 | 室外车辆、自动驾驶 |
| 全向（麦轮） | 3（vx, vy, ω） | 轮子 45° 布置，可横向平移 | 狭窄空间、灵活对接 |

非完整约束（阿克曼/差速不能横向平移）是路径规划要考虑的核心限制。

## 足式控制要点

- **四足**：步态（Trot/Walk/Gallop）+ 全身控制（WBC），用 QP 分配接触力，MPC 预测质心轨迹（详见 `quadruped-rl`、`mpc`）。
- **双足人形**：ZMP/ Capture Point 判平衡，MPC 生成步态，全身协调上下半身（详见 `zmp`、`humanoid-wholebody`）。
- 足式的关键难点：接触切换的非光滑动力学、实时性要求高、Sim2Real gap。

## 自主导航分层架构

1. **定位**：AMCL / SLAM / GNSS+IMU 融合，给出机器人在地图中的位置。
2. **全局规划**：A*/Dijkstra 在拓扑或栅格地图上找全局路径。
3. **局部规划/避障**：TEB/DWA/动态窗口法，结合实时障碍物生成局部轨迹。
4. **控制**：跟踪局部轨迹，输出底盘速度或关节力矩。

层与层之间通过频率分层解耦：规划低频（事件级）、控制高频（见 `rt-loop`）。

## 代码：差速底盘运动学逆解

```python
import math
def diff_drive_inverse(v, omega, wheel_base=0.5, wheel_radius=0.1):
    """由期望线速度v、角速度omega求左右轮速"""
    v_l = (v - omega * wheel_base / 2) / wheel_radius
    v_r = (v + omega * wheel_base / 2) / wheel_radius
    return v_l, v_r   # rad/s

# 圆弧运动：给定转弯半径R，omega = v / R
v_l, v_r = diff_drive_inverse(v=0.5, omega=0.5/2.0)
print(f'左轮 {v_l:.2f} rad/s, 右轮 {v_r:.2f} rad/s')
```

## 面试追问链

- **Q：差速和阿克曼底盘的核心区别？** → 差速靠左右轮速差转向、可原地旋转；阿克曼靠前轮转角、受最小转弯半径约束、不能原地转向。
- **Q：什么是非完整约束？** → 约束速度而非位置的约束（如车不能横移）；影响可达位形与路径规划方式。
- **Q：为什么导航要分层？** → 全局规划保证最优路径但慢，局部避障快但短视；分层兼顾全局最优与实时避障。
- **Q：轮式和足式怎么选？** → 平坦高效场景选轮式；复杂地形、台阶、越障选足式，代价是控制复杂度和能耗。
- **Q：WBC 在足式机器人里做什么？** → 把高层任务（质心轨迹、末端位姿）和平衡/接触约束一起用优化（QP）分配到全身关节力矩。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](https://modernrobotics.northwestern.edu/)
- [ROS2 Navigation Stack 文档](https://navigation.ros.org/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)

## 关联技能点

→ `path-planning`（路径规划）、`slam`（定位与建图）、`zmp`（双足平衡）、`mpc`（模型预测控制）、`quadruped-rl`（四足 RL）、`humanoid-wholebody`（人形全身控制）、`motion-control`（底层运动控制）
