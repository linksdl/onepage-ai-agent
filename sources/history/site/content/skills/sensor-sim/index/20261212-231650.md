+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "传感器仿真"
skill_id = "sensor-sim"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "相机-LiDAR 联合生成、多视角同步与传感器噪声建模"
math = false
source = "sources/content/skills/sensor-sim.md"
+++

# 传感器仿真

> **等级**：进阶 ｜ **子领域**：数字孪生与仿真 ｜ **技能 ID**：`sensor-sim`

## 技能概述

相机-LiDAR 联合生成、多视角同步与传感器噪声建模

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学计算机视觉 | 16-camera-calibration.ipynb | IPYNB |
| AutoDrive/02-传感器标定与融合 | 面向工程和量产级的相机标定与实战教程（视频+答疑）.pdf | PDF |
| AutoDrive/02-传感器标定与融合 | 10_第二节 相机内参标定PPT.pptx | PPTX |
| AutoDrive/01-感知与融合 | 12_第三章 相机模型与IPM PPT.pdf | PDF |
| AutoDrive/01-感知与融合 | 12.【文档】Lidar和Camera融合感知算法PPT.pdf | PDF |
| PnC_Codes/PythonRobotics-master | lidar_to_grid_map_tutorial_main.rst | RST |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 45.6 基于 RealSense 深度相机的人形机器人感知系统（第二期）_扫描版.pdf | PDF |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 24 实践：宇树 G1 人形机器人激光雷达建图与定位.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/1.0-第一章课件.pdf`（sha `5c8390484132`）· 第22页

开源数据集：Bench2Drive
• 上海交通大学
• 13638 clips，200万完整标注的frame
• 测试集包含220段路线，每段长度约150米，场
景各不相同，涵盖44种驾驶技巧
• 提供开环、闭环测试工具
• 可以进行传感器仿真
自动驾驶之心

