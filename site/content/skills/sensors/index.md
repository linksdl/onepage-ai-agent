+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "传感器与标定"
skill_id = "sensors"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "相机/激光雷达/毫米波特性，内外参标定"
math = false
source = "sources/content/skills/sensors.md"
+++

# 传感器与标定

> **等级**：基础 ｜ **子领域**：感知 ｜ **技能 ID**：`sensors`

## 技能概述

相机/激光雷达/毫米波特性，内外参标定

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/03-规划控制与预测 | ros_sensors.md | MD |
| AutoDrive/03-规划控制与预测 | ros_sensors.md | MD |
| Learning/03-规划控制与预测 | ros_sensors.md | MD |
| Learning/03-规划控制与预测 | ros_sensors.md | MD |
| AI Basics/动手学计算机视觉 | 16-camera-calibration.ipynb | IPYNB |
| AutoDrive/02-传感器标定与融合 | 面向工程和量产级的相机标定与实战教程（视频+答疑）.pdf | PDF |
| AutoDrive/02-传感器标定与融合 | 10_第二节 相机内参标定PPT.pptx | PPTX |
| AutoDrive/01-感知与融合 | 12_第三章 相机模型与IPM PPT.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- The tf data for the ego vehicle is published when this pseudo sensor is spawned.
- Note: Sensors publish the tf data when the measurement is done.
- The child_frame_id corresponds with the prefix of the sensor topics.
- If attached to a parent, the parent is not contained.
- This pseudo-sensor allows to control the position and velocity of the actor it is attached to (e.
- It allows movements impossible in the real world, like flying or rotating.
- Currently this sensor applies the complete linear vector, but only the yaw from angular vector.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
