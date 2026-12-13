+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "跨本体动作重定向"
skill_id = "retarget"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "人体动作到机器人本体的重定向：运动学映射、约束优化、接触一致性与安全过滤。"
math = true
+++

# 跨本体动作重定向

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`retarget`

## 技能概述

动作重定向把人类示教或视频估计出的人体骨架轨迹，转换成目标机器人可执行的关节/末端轨迹。难点不在"名字对应"，而在本体差异：自由度数量、连杆长度、关节限位、质量分布、接触方式和动力学能力都不同。成熟方案通常是**稀疏关键点对齐 + 逆运动学初值 + 带约束优化 + 安全滤波器**。

主线：**人体骨架 → 语义对应 → 目标位姿求解 → 动力学可行化 → 控制器执行**。

```mermaid
flowchart TD
    A[人体视频/动捕] --> B[姿态估计与骨架标准化]
    B --> C[关键点语义映射]
    C --> D[末端/质心/朝向目标]
    D --> E[IK 初值求解]
    E --> F[带约束轨迹优化]
    F --> G[碰撞/关节限位/速度检查]
    G --> H[关节轨迹]
    H --> I[阻抗/力矩控制器]
```

## 核心机制

### 1. 对应关系

常用对应点包括头、手、脚、骨盆、肘膝和躯干朝向。映射策略：
- **直接关节映射**：适合人形且自由度接近的机器人，简单但泛化差。
- **末端约束映射**：只约束手/脚位姿，中间关节交给 IK 或优化器。
- **任务空间映射**：约束质心、支撑多边形、视线方向和接触时序。
- **学习式映射**：用成对数据训练 human-to-robot 的姿态翻译网络。

### 2. 优化目标

设机器人构型为 $q$，人类关键点目标为 $g_i(p)$，机器人对应点正运动学为 $f_i(q)$，一种典型目标为：
$$
\min_q \sum_i w_i\lVert f_i(q)-g_i(p)\rVert^2+\lambda_1\lVert q-q_{\mathrm{prev}}\rVert^2+\lambda_2\lVert q-q_{\mathrm{neutral}}\rVert^2
$$
约束包括：
- 关节角、速度、加速度限位。
- 自碰撞与环境碰撞。
- 脚底接触与支撑稳定性。
- 质心投影位于支撑域内。
- 力矩和摩擦锥可行。

### 3. 动力学可行化

人能做出的动作机器人未必能做得到。重定向之后常接：
- 轨迹平滑与时间重参数化。
- 速度/加速度限幅。
- ZMP 或捕获点稳定性修正。
- 接触事件重定时，例如把腾空阶段拉长。
- 低层控制器跟踪，而不是直接位置开环执行。

## 代码骨架

```python
def human_to_robot_pose(human_keypoints, robot_model):
    targets = {
        "left_wrist": human_keypoints["left_wrist"],
        "right_wrist": human_keypoints["right_wrist"],
        "pelvis": human_keypoints["pelvis"],
        "heading": human_keypoints["shoulder_axis"],
    }
    q_init = robot_model.ik_seed(targets)
    q = robot_model.solve_ik(targets, q_init=q_init)
    return q

def retarget_traj(human_traj, robot_model, controller):
    out = []
    q_prev = robot_model.neutral()
    for frame in human_traj:
        q = human_to_robot_pose(frame, robot_model)
        q = robot_model.enforce_limits(q, q_prev=q_prev)
        if not robot_model.is_collision_free(q):
            q = robot_model.project_to_safe_set(q)
        cmd = controller.compute_command(q, q_prev)
        out.append(cmd)
        q_prev = q
    return out
```

关键工程经验：
- 先保证末端语义正确，再优化姿态自然度。
- 对抖动的人体姿态估计做时间滤波，否则会放大到关节速度。
- 接触阶段比空中阶段更重要的机器人，应优先约束脚底/手掌。
- 安全过滤器必须独立于优化器存在。

## 对比表

| 方法 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| 直接关节映射 | 实现最快 | 本体差异大时失真 | 同构人形 |
| IK 关键点映射 | 末端准确 | 中间姿态易奇异 | 抓取/挥手 |
| 全身优化 | 约束完整、自然度好 | 计算重、参数多 | 人形全身遥操作 |
| 学习式重定向 | 速度快、可学风格 | 依赖数据、安全性弱 | 高频遥操作 |

## 面试追问链

- **Q：重定向和模仿学习的区别？** → 重定向解决"人体动作如何变成机器人动作"的表示转换；模仿学习解决"如何从示范中学策略"。
- **Q：为什么不能逐关节等比缩放？** → 连杆比例、自由度、关节限位和动力学能力不同，等比缩放会破坏末端位置与平衡。
- **Q：如何处理人手和机器人夹爪的形态差异？** → 约束到夹爪中心、指尖接触法向或可抓取位姿，而不是逐指照搬。
- **Q：重定向结果为什么还要安全过滤？** → 感知噪声和优化奇异解可能产生越界、碰撞或不可跟踪轨迹。
- **Q：人形机器人重定向最难的部分是什么？** → 接触时序与动态平衡，尤其是从行走到支撑切换时。
- **Q：如何评估重定向质量？** → 看任务成功率、末端误差、接触一致性、关节限位违反率、轨迹平滑度和人工自然度评分。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [ROS 2 Control 官方文档](https://control.ros.org/)
- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)
- [Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/)

## 关联技能点

→ `kinematics`、`coord`、`humanoid`、`humanoid-wholebody`、`motion-control`、`dexterous`

