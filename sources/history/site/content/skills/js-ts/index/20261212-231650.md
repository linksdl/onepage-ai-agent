+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "JavaScript/TypeScript"
skill_id = "js-ts"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Node 生态、Web demo 与 Agent 前端"
math = false
source = "sources/content/skills/js-ts.md"
+++

# JavaScript/TypeScript

> **等级**：进阶 ｜ **子领域**：编程语言 ｜ **技能 ID**：`js-ts`

## 技能概述

Node 生态、Web demo 与 Agent 前端

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/AI-Agents-in-Depth-zh-CN.pdf | AI-Agents-in-Depth-zh-CN.pdf | PDF |
| LLMs/llm-cookbook | 7. 代理 Agent.md | MD |
| LLMs/llm-cookbook | 7.代理 Agent.ipynb | IPYNB |
| LLMs/LLMs | 55-大模型（LLMs）agent 面.pdf | PDF |
| AI Basics/动手学强化学习 | From Virtual Demonstration to Real-World using LSTM and MDN.pdf | PDF |
| AutoDrive/03-规划控制与预测 | CMakeLists.txt | TXT |
| AutoDrive/03-规划控制与预测 | CMakeLists.txt | TXT |
| Learning/03-规划控制与预测 | CMakeLists.txt | TXT |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/docs/index.md`（sha `86ae555017dd`）· Learn about the additional ROS bridge packages

- [__CARLA Spawn Objects__](carla_spawn_objects.md) - Provides a generic way to spawn actors
- [__CARLA Manual Control__](carla_manual_control.md)- A ROS-based visualization and control tool for an ego vehicle (similar to `carla_manual_control.py` provided by CARLA)
- [__CARLA Ackerman Control__](carla_ackermann_control.md) - A controller to convert ackermann commands to steer/throttle/brake
- [__CARLA Waypoint Publisher__](carla_waypoint.md) - Publish and query CARLA waypoints
- [__CARLA AD Agent__](carla_ad_agent.md) - An example agent that follows a route, avoids collisions and respects traffic lights
- [__CARLA AD Demo__](carla_ad_demo.md) - An example package that provides everything needed to launch a CARLA ROS environment with an AD vehicle
- [__CARLA ROS Scenario Runner__](carla_ros_scenario_runner.md) - A wrapper to execute OpenScenarios with the CARLA Scenario Runner via ROS
- [__CARLA Twist to Control__](carla_twist_to_control.md) - Convert twist controls to CARLA vehicle controls
- [__RVIZ plugin__](rviz_plugin.md) - An RVIZ plugin to visualize/control CARLA
- [__RQT Plugin__](rqt_plugin.md) - A RQT plugin to control CARLA
- [__PCL Recorder__](pcl_recorder.md) - Create point cloud maps from data captured from simulations

---

### 来源：`PhyAI-shenlan/18-移动机器人运动规划新版/第十三章/13.pdf`（sha `238fffdc84cc`）· 第9页

Single-Agent A* 1. Multi-Agent Path Finding (MAPF)
• Treat the individual agents as a single ‘joint agent’.
• The state-space includes all permutations of placing 𝑘𝑘 agents in 𝑉𝑉 locations.
• Node number of the new graph: 𝑉𝑉 𝑘𝑘 = 𝑉𝑉 × 𝑉𝑉 − 1 × 𝑉𝑉 − 2 × ⋯ 𝑉𝑉 − 𝑘𝑘 + 1 , complexity: 𝑂𝑂(𝑉𝑉𝑘𝑘).
• 5 Agents in a 10*10 grid: New node number ≈ 1𝑒𝑒1𝑒.
• Scales poorly.
A B C D
1
2
3
4
1
2
2
A B C D
1
2
3
4
1
1
2
2
A B C D
1
2
3
4
1
2
2
A B C D
1
2
3
4
1
2
2
A B C D
1
2
3
4
1
1
2
A B C D
1
2
3
4
1
2
1
1
1
2 2
1
Note: we ignore the Wait action for clarity
Open
List
…

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/CHANGELOG.md`（sha `47c0c8ad2108`）· CARLA-ROS-Bridge 0.9.8

*   change Lidar range in meters
*   add new attributes for Gnss and Camera sensor
*   add IMU and Radar sensor
*   Fix tf publishing in synchronous mode
*   Add node to convert a twist to a vehicle control command
*   Add node carla_spectator_camera
*   Update carla_waypoint_publisher
*   Add carla_ros_scenario_runner
*   Add rviz_carla_plugin
*   Add carla_ad_agent
*   Add carla_ad_demo

