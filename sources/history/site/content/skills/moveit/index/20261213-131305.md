+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MoveIt2"
skill_id = "moveit"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "MoveIt2：运动规划栈（OMPL 采样式、CHOMP/STOMP 优化式、cuRobo GPU 加速）、碰撞检测、场景配置与轨迹执行，含规划器对比、代码与面试追问链。"
+++

# MoveIt2

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`moveit`

## 技能概述

MoveIt2 是 ROS2 生态里机械臂运动规划与执行的核心框架：给定目标位姿，它负责在关节空间/笛卡尔空间找一条无碰撞、满足约束的轨迹，并送控制器执行。核心组件：规划场景（机器人 + 障碍物）、运动规划器（OMPL/CHOMP/STOMP/cuRobo）、碰撞检测、逆运动学、轨迹后处理与执行。

```mermaid
flowchart TD
    A[目标位姿/关节目标] --> B[规划场景<br/>机器人状态 + 碰撞世界]
    B --> C[IK 求解目标构型]
    C --> D[运动规划器<br/>OMPL / CHOMP / STOMP / cuRobo]
    D --> E[碰撞检测 + 约束检查]
    E -->|碰撞| D
    E -->|通过| F[轨迹时间参数化]
    F --> G[控制器执行 + 反馈]
```

## 规划器对比

| 规划器 | 类型 | 思路 | 特点 |
|---|---|---|---|
| OMPL（RRT*/PRM） | 采样式 | 随机采样构建路径图/树 | 通用、高维可用、路径不平滑 |
| CHOMP | 优化式 | 梯度下降优化轨迹代价（碰撞+平滑） | 轨迹平滑、需初值 |
| STOMP | 优化式 | 随机采样 + 噪声优化，无需梯度 | 可处理不可微约束 |
| cuRobo | GPU 优化 | 并行化轨迹优化 | 速度快，适合实时重规划 |

采样式保证概率完备但路径抖动；优化式轨迹平滑但依赖初值、可能陷局部最优。cuRobo 用 GPU 大规模并行克服速度瓶颈。

## 碰撞检测与场景

- **碰撞世界**：把环境物体加入规划场景，MoveIt 用 FCL 做碰撞检测（机器人自碰撞 + 与物体碰撞）。
- **允许碰撞矩阵（ACM）**：声明哪些连杆对允许接触（如末端夹爪与物体），避免误判。
- **规划组（Planning Group）**：预先定义关节组（arm/gripper），规划时指定组与目标。

## 代码：用 MoveIt2 Python API 规划

```python
from moveit.planner import MoveItPlanner

planner = MoveItPlanner(robot='panda', group='arm')
planner.set_pose_goal(position=[0.3, 0.0, 0.5],
                      orientation=[0, 0, 0, 1])   # 目标位姿
plan = planner.plan(planner_id='RRTstar')          # 选规划器
if plan.success:
    planner.execute(plan.trajectory)
else:
    print('规划失败：目标不可达或碰撞')
```

## 面试追问链

- **Q：OMPL 和 CHOMP 的区别？** → OMPL 是采样式（RRT*/PRM），概率完备但路径不平滑；CHOMP 是梯度优化式，轨迹平滑但依赖初值、可能局部最优。
- **Q：什么是允许碰撞矩阵（ACM）？** → 声明机器人连杆对之间哪些允许接触，避免把正常接触（如夹爪抓物体、相邻连杆）误判为碰撞。
- **Q：为什么需要轨迹时间参数化？** → 规划出的几何路径没有时间/速度信息，需加时间参数化（速度/加速度约束）才能被控制器平滑执行。
- **Q：cuRobo 为什么快？** → 把轨迹优化大规模并行化到 GPU，同时评估成千上万条候选轨迹，适合实时重规划。
- **Q：IK 和运动规划的关系？** → IK 把目标位姿解成关节构型（终点），运动规划找从起点到该构型的可行路径；IK 失败则目标不可达。

## 推荐学习资源

- [MoveIt2 官方文档](https://moveit.picknik.ai/main/doc/index.html)
- [OMPL：Open Motion Planning Library](https://ompl.kavrakilab.org/)
- [cuRobo: GPU Accelerated Motion Generation](https://curobo.org/)

## 关联技能点

→ `path-planning`（路径规划）、`geo-compute`（碰撞检测与空间索引）、`ro-kin`（运动学与 IK）、`motion-control`（底层控制）、`manipulation`（机械臂操作）、`ros2`（机器人中间件）
