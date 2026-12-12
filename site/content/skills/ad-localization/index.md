+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "高精度定位"
skill_id = "ad-localization"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "GNSS/RTK/PPP-RTK、组合导航、VIO、LiDAR 定位（ICP/NDT/Scan Context）"
math = false
source = "sources/content/skills/ad-localization.md"
+++

# 高精度定位

> **等级**：基础 ｜ **子领域**：定位 ｜ **技能 ID**：`ad-localization`

## 技能概述

GNSS/RTK/PPP-RTK、组合导航、VIO、LiDAR 定位（ICP/NDT/Scan Context）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 24 实践：宇树 G1 人形机器人激光雷达建图与定位.pdf | PDF |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 19. 人形机器人的建图与定位（第二期）_扫描版.pdf | PDF |
| LLMs/LLMs | How Contextual are Contextualized Word Representations.pdf | PDF |
| LLMs/LLMs | What Makes Good In-Context Examples for GPT-3.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 24 3.4_MiniCPM-V.pdf | PDF |
| AI Basics/动手学强化学习 | Modeling Purposeful Adaptive Behavior with.pdf | PDF |
| AI Basics/动手学强化学习 | Robust Imitation of Diverse Behaviors.pdf | PDF |
| AutoDrive/03-规划控制与预测 | The Scenario Approach for Stochastic Model Predictive Control with Bounds on Closed-Loop Constraint Violations.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 3实践：宇树G1⼈形机器⼈激光雷达建图与定
- 通过在Gazebo仿真环境中进⾏室内、室外场景下的建图和定位实践，包括仿真环境运⾏、算法执
- ⾏、数据录取等详细的实践过程，掌握本章节所学的建图和定位算法在不同场景中的实际效果与差
- 下载基于Gazebo的G1机器⼈室内、室外仿真环境：
- 下载基于FastLIO的建图算法和基于NDT、GICP的定位算法：
- 注意：代码是2个⼯作空间，不要放⼀起，会冲突，分别编译即可。
- 下载Gazebo仿真环境robocup_g1后，按照robocup_g1中的readme进⾏编译和运⾏。
- launch后出现以下场景，说明启动成功：
- ⿏标缩放、转换、平移视⻆可以看到机器⼈：
- 进⼀步缩放调整视⻆可以看到全局场景：
- launch所在终端，修改gazebo.
- 按照robocup_g1的readme控制机器⼈站⽴进⼊运控模式后，
- 下载适配仿真环境的建图和定位算法程序，执⾏catkin_ws的readme的编译和运⾏。
- 按robocup_g1的代码⾥readme控制机器⼈落地⾏⾛后，启动建图程序后可以看到如下的indoor或
- 接下来通过xbox控制漫游室内或室外场景，⼀边漫游⼀边建图。
- rosbagrecord/livox/lidar/livox/imu可以录制建图数据bag⽂件。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
