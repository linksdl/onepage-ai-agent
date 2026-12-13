+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Gazebo"
skill_id = "gazebo"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Gazebo 仿真：与 ROS2 集成、SDF 世界建模、传感器插件、物理参数配置与真机对照，含代码与面试追问链。"
math = false
+++

# Gazebo

> **等级**：基础 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`gazebo`

## 技能概述

Gazebo 是 ROS 生态最成熟的通用机器人仿真器，用 **SDF（Simulation Description Format）** 描述世界（模型、材质、物理、光照），通过 ROS2 桥接（`ros_gz`）与真实 ROS 节点无缝通信。它 CPU 仿真、物理真实、传感器插件齐全（相机/ LiDAR/IMU/力），常用于算法验证、SLAM/导航测试、以及真机部署前的"数字孪生"。

主线：**SDF 世界建模 → ROS2 集成 → 传感器插件 → 物理与真机对照 → 局限**。

```mermaid
flowchart TD
    A[SDF 世界文件<br/>模型/材质/物理/光照] --> B[Gazebo 仿真引擎<br/>物理+渲染 CPU]
    B --> C[ros_gz 桥接]
    C --> D[ROS2 节点<br/>话题/服务]
    D --> E[算法: SLAM/导航/控制]
    B --> F[传感器插件<br/>相机/LiDAR/IMU/力]
    F --> C
    E --> G[控制指令 → 仿真执行]
    G --> B
    B --> H[与真机对照/参数标定]
```

## SDF 世界建模

SDF（类似 URDF 但更通用）描述：
- **model**：机器人（link/joint/惯性/碰撞）、静态物体；
- **world**：重力、光照、地面、物理引擎参数；
- 用 `ros2 launch` 启动并加载世界，`.sdf`/`.world` 文件定义场景。机器人模型常从 URDF 转 SDF，或直接用 `xacro` 生成。

## ROS2 集成

`ros_gz_bridge` 把 Gazebo 的话题桥接到 ROS2（如 `/scan`、`/camera/image`、`/cmd_vel`、`/odom`），让仿真里的传感器数据与控制指令走标准 ROS 话题。**同一套算法节点不用改**就能在仿真和真机间切换——这是 Gazebo 的最大价值（见 `robot-sdk`/`slam`）。

```bash
# 启动 Gazebo 与 ROS2 桥接（概念）
ros2 launch ros_gz_sim gz_sim.launch.py gz_args:=my_world.sdf
ros2 run ros_gz_bridge parameter_bridge /scan@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan
```

## 传感器插件

Gazebo 通过插件模拟传感器：
- 相机（RGB/depth/camera_info）、LiDAR（ray cast → `/scan` 或点云）、IMU、GPS、接触/力矩；
- 插件参数在 SDF `<sensor>` 标签配（分辨率/噪声/频率）；
- 可加噪声模型模拟真实传感器缺陷。

## 物理与真机对照

Gazebo 用 ODE/Bullet 等物理引擎，参数（质量、摩擦、阻尼、关节限制）要按真机标定，否则"仿真跑得好、真机翻车"。域随机化（随机化物理/视觉参数）提升策略鲁棒性（见 `isaac`）。

**局限**：CPU 仿真，一次一个或少量环境，速度远慢于 GPU 并行的 Isaac（见 `isaac`），不适合大规模 RL 采样；渲染真实感弱于 Isaac/CARLA。

| 平台 | 特点 | 适用 |
| --- | --- | --- |
| Gazebo | ROS 集成成熟、CPU、物理真实 | 算法验证、导航/SLAM |
| Isaac | GPU 并行、渲染强 | 大规模 RL、Sim2Real |
| CARLA | 城市场景、自动驾驶 | 自动驾驶（见 `carla`） |

## 面试追问链

- **Q：Gazebo 和 Isaac 怎么选？** → Gazebo ROS 生态成熟、适合算法验证；Isaac GPU 并行、适合大规模 RL 与逼真渲染。
- **Q：ros_gz_bridge 的作用？** → 桥接 Gazebo 与 ROS2 话题，让算法节点仿真/真机无缝切换。
- **Q：SDF 和 URDF 区别？** → URDF 描述机器人运动学/外观；SDF 更通用，还能描述世界、环境、传感器。
- **Q：为什么仿真-真机有差距？** → 物理参数不准、未建模摩擦/延迟、传感器噪声分布不同、渲染差异。
- **Q：传感器插件为什么有用？** → 提供带真值的仿真数据，免费测试感知算法、可注入噪声模拟真实。
- **Q：怎么缩小 sim2real gap？** → 系统辨识标定参数、域随机化、真机数据微调（见 `isaac`/`il`）。
- **Q：Gazebo 为什么不适合 RL 大规模训练？** → CPU 串行仿速度慢，采样吞吐远低于 GPU 并行环境。
- **Q：Gazebo 的典型用途？** → SLAM/导航/控制算法验证、传感器标定、数字孪生、真机部署前测试。

## 推荐学习资源

- [Gazebo 官方文档](https://gazebosim.org/docs)
- [ros_gz 文档](https://github.com/gazebosim/ros_gz)
- [SDF 格式规范](http://sdformat.org/)

## 关联技能点

→ `robot-sdk`（ROS2 控制）、`isaac`（GPU 仿真对比）、`slam`（定位建图验证）、`sensors`（传感器模型）、`carla`（自动驾驶仿真）
