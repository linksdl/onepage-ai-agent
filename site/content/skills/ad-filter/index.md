+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "贝叶斯滤波与状态估计"
skill_id = "ad-filter"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "KF/EKF/UKF/ESKF、因子图优化、IMU 预积分、多传感器融合"
math = false
source = "sources/content/skills/ad-filter.md"
+++

# 贝叶斯滤波与状态估计

> **等级**：进阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`ad-filter`

## 技能概述

KF/EKF/UKF/ESKF、因子图优化、IMU 预积分、多传感器融合

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/02-传感器标定与融合 | 008.第2节-目标跟踪中的状态估计PPT.pdf | PDF |
| AutoDrive/02-传感器标定与融合 | 第2节-目标跟踪中的状态估计PPT.pdf | PDF |
| PnC_Codes/PythonRobotics-master | ekf_slam_main.rst | RST |
| AI Basics/动手学强化学习 | Simulation Tools for Model-Based Robotics.pdf | PDF |
| AI Basics/动手学强化学习 | Comparative Analysis Between Gazebo and V-REP Robotic Simulators.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | A Survey of Embodied AI：From Simulators to Research Tasks.pdf | PDF |
| PhyAI-shenlan/09-机器人学中的状态估计 | 第2讲 线性系统中的状态估计.pdf | PDF |
| PhyAI-shenlan/09-机器人学中的状态估计 | 第5讲三维几何学基础.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- ◼ 狭义：一组完整描述它随时间运动的物理量（位置、速度、加速度等）。
- ◼ 广义：一组完整描述它的固有和动态特性的物理量（运动、轮廓、类别等）。
- ◼ 往往是抽象的和数学意义上的，一般无法直接测量。
- ◼ 传感器的观测/测量（Measurements/Observations）
- ◼ 传感器以主动或被动的方式获取的环境信息（直尺读数、相机曝光、天线收到的回波信号）。
- ◼ 根据目标的先验模型和观测序列，对目标的状态进行估计。
- ◼ 观测直尺的读数，估计桌子的长度。
- ◼ 观测太阳的方位，估计船在大海中的位置。
- ◼ 观测雷达接收到的回波信号，估计反射体距离雷达的距离。
- ◼ 观测GNSS接收机与位置之间的距离，估计接收机的位置。
- ◼ 估计值与真实状态之间的误差最小；
- ◼ 随机现象/试验/事件中各种结果的实值单值函数，本质上是从事件到实值的映射。
- ◼ 离散随机变量：取值是有限的或者可数的，例如骰子的点数，自车周围的行人数量。
- ◼ 连续随机变量：取值由全部实数或部分区间组成，例如自车的海拔高度，前车到自车的距离。
- ◼ 概率：描述随机事件发生的可能性大小，取值在[0, 1]。
- ◼ 概率密度函数𝑝(𝑥)，描述连续随机变量在某个确定取值点附近的可能性。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
