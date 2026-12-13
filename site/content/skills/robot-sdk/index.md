+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机器人本体 SDK"
skill_id = "robot-sdk"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "机器人本体 SDK：ROS2 通信（节点/话题/服务/动作）、ros2_control、unitree_sdk2 与 libfranka 机械臂控制，含代码与面试追问链。"
math = false
+++

# 机器人本体 SDK

> **等级**：进阶 ｜ **子领域**：机器人工具链 ｜ **技能 ID**：`robot-sdk`

## 技能概述

把算法接到真实机器人上，绕不开本体 SDK。核心三件套：**ROS2**（分布式通信中间件，节点通过话题/服务/动作交换数据）、**ros2_control**（统一的控制器/硬件接口框架）、以及厂商 SDK（如四足的 `unitree_sdk2`、机械臂的 `libfranka`）。它们解决的是"感知—规划—控制"闭环里的**实时通信与底层运动控制**。

主线：**ROS2 通信模型 → ros2_control 硬件抽象 → 厂商 SDK 直控（四足/机械臂）→ 实时性与同步**。

```mermaid
flowchart TD
    A[ROS2 节点] --> B[Topic 话题<br/>发布订阅 传感器/状态]
    A --> C[Service 服务<br/>请求响应]
    A --> D[Action 动作<br/>长任务+反馈+取消]
    A --> E[ros2_control]
    E --> E1[Controller Manager]
    E --> E2[Hardware Interface<br/>关节/IMU]
    E1 --> E2
    F[厂商SDK] --> F1[unitree_sdk2<br/>四足底层]
    F --> F2[libfranka<br/>Franka 机械臂]
    B & D & E & F --> G[控制闭环<br/>高频实时]
```

## ROS2 通信模型

ROS2 基于 DDS（Data Distribution Service），去中心化、无 master，比 ROS1 更适合实时与分布式。四种通信：
- **Topic**：发布/订阅，异步多对多，适合传感器数据流（图像 `/camera`、`/joint_states`）、控制指令 `/cmd_vel`；QoS（可靠性、历史深度、 deadline）可调。
- **Service**：同步请求/响应，一对多，适合短任务（如"重置里程计"）。
- **Action**：长任务，带目标/周期反馈/结果/可取消，适合导航到点、机械臂抓取序列。
- **Parameter**：节点运行时参数配置。

常用命令：`ros2 topic list/hz/echo`、`ros2 node list`、`ros2 run`、`ros2 launch`（批量启节点）、`ros2 bag record`（录包回放，见 `ad-datasets`）。

## ros2_control

ros2_control 把"控制器"和"硬件"解耦：Controller Manager 加载控制器（如 `joint_trajectory_controller`、`diff_drive_controller`），通过 **Hardware Interface** 读写关节状态/指令，经 **resource manager** 屏蔽底层硬件差异。这样同一控制器可换不同机器人硬件，仿真（Gazebo/Ignition）与真机共用一套接口——这对"仿真训练→真机部署"极关键（见 `carla`/`isaac`）。

配置用 URDF/xacro 描述机器人运动学与 `<ros2_control>` 标签，YAML 配控制器参数。

## 厂商 SDK

**unitree_sdk2**（宇树四足/人形）：C++ 底层通信 SDK，通过 DDS 直接收发高层/低层运动指令，支持关节级力矩/位置控制、获取 IMU/关节状态。相比 ROS 层，SDK 直控延迟更低，适合步态控制等高频场景。

**libfranka**（Franka Emika 机械臂）：C++ 库，提供关节/笛卡尔位姿控制、力矩控制、状态读取（1kHz 实时循环），配合 `franka_ros2` 接入 ROS2。实时控制要求严苛：控制循环必须稳定 1kHz，抖动会导致机器人急停。

```python
# ROS2 发布速度指令（rclpy）
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

class CmdNode(Node):
    def __init__(self):
        super().__init__("cmd_node")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.timer = self.create_timer(0.02, self.tick)   # 50Hz
    def tick(self):
        msg = Twist(); msg.linear.x = 0.3; msg.angular.z = 0.1
        self.pub.publish(msg)

rclpy.init(); rclpy.spin(CmdNode())
```

## 实时性与工程要点

- **实时性**：控制循环要硬实时（避免 GC/阻塞 IO），C++ 优先于 Python；设置 CPU 亲和性、PREEMPT_RT 内核可降低抖动。
- **时钟同步**：仿真用 `/clock` 或 `use_sim_time`，真机用系统/硬件时间戳，多传感器需对齐（见 `proprio-fusion`/`slam`）。
- **安全**：急停、限位、碰撞检测必须有；力矩/速度限幅防止伤人损机。
- **仿真到真机**：先在 Gazebo/Isaac 里调通控制与状态接口，再切 hardware 上真机，参数循序渐进。

## 面试追问链

- **Q：ROS2 相比 ROS1 的改进？** → 去中心化（无 master）、基于 DDS、QoS 可配、实时性与分布式更好。
- **Q：Topic / Service / Action 怎么选？** → 持续数据流用 Topic，短请求用 Service，长任务带反馈/取消用 Action。
- **Q：QoS 是什么？** → DDS 的通信质量策略（可靠性/历史/生存期等），如传感器用 best effort 降延迟、关键指令用 reliable。
- **Q：ros2_control 为什么重要？** → 控制器与硬件解耦，仿真和真机共用接口，便于算法迁移。
- **Q：为什么底层控制常用 C++/SDK 而非 ROS Python？** → 高频控制（1kHz 级）要硬实时低抖动，Python 的 GIL/GC 不确定。
- **Q：libfranka 的 1kHz 循环抖动会怎样？** → 可能触发机器人安全急停，需实时系统保障。
- **Q：unitree_sdk2 和 ROS 层的区别？** → SDK 直连底层、延迟低、可做关节级控制；ROS 层便于模块化但多一层开销。
- **Q：仿真训练如何迁移真机？** → 统一控制接口、域随机化、渐进式参数迁移、真机数据微调（见 `carla`/`rlhf-robot`）。

## 推荐学习资源

- [ROS2 官方文档](https://docs.ros.org/en/rolling/index.html)
- [ros2_control 文档](https://control.ros.org/)
- [unitree_sdk2 GitHub](https://github.com/unitreerobotics/unitree_sdk2)
- [libfranka 文档](https://frankaemika.github.io/docs/)

## 关联技能点

→ `jetson`（边缘计算平台）、`isaac`（仿真）、`slam`（定位建图）、`proprio-fusion`（本体感知融合）、`ad-control`（控制基础）、`rlhf-robot`（机器人学习）
