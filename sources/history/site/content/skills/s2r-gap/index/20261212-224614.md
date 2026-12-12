+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "仿真—现实差距度量"
skill_id = "s2r-gap"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "仿真-真机指标差距度量与追踪（Reality Gap：SRCC、离线回放误差、轨迹 MAE/RMSE、视觉 FID/SSIM）"
math = false
source = "sources/content/skills/s2r-gap.md"
+++

# 仿真—现实差距度量

> **等级**：高阶 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`s2r-gap`

## 技能概述

仿真-真机指标差距度量与追踪（Reality Gap：SRCC、离线回放误差、轨迹 MAE/RMSE、视觉 FID/SSIM）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学强化学习 | 基于深度强化学习的机械臂轨迹规划仿真_郑钧天.caj | CAJ |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 机器人轨迹规划.pdf | PDF |
| PhyAIs/20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） | 2_基准介绍和仿真.pdf | PDF |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 55.7 视觉空间定位及RoboCup仿真足球赛（第二期）_扫描版.pdf | PDF |
| AI Basics/动手学计算机视觉 | 6-corner-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 8-stitch-notebook.ipynb | IPYNB |
| AI Basics/Deep-Learning-Interview-Book | 计算机视觉.md | MD |
| AI Basics/动手学强化学习 | 基于Q学习算法的机械臂轨迹规划研究_赵辉.caj | CAJ |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 4 机器人Moveit运动控制轨迹规划简介
- l 机器人轨迹是指机器人在运动过程中的位移、速度和加速度，确定了机器人的轨迹便
- 轨迹规划是指根据作业任务的要求，计算出机器人实现预期动
- l 基于关节空间轨迹规划，针对的是关节位置从起始位置到终点位置进行位移、速度和加速度规划，机械臂末端位姿只确
- 定了起始点和终点，机械臂末端中间运行轨迹不关心，所以只需做2次逆运动学解算。
- l 基于笛卡尔空间轨迹规划，针对的是机械臂末端整个运动轨迹位置位移、速度和加速度规划，机械臂末端轨迹每一个点
- 位都要进行逆运动学实时解算到关节角度。
- 基于关节空间轨迹规划 基于笛卡尔空间轨迹规划
- l 可以看出三次多项式只能保证规划的起始速度为0，无法保证起始加速度给定。
- l 可以看出五次多项式可以保证起始加速度给定。
- l 基于旋转矩阵有9个元素，各行各列之间满足正交关系。
- 机械臂关节空间与笛卡尔空间轨迹规划区别。
- 三次多项式、五次多项式、贝塞尔曲线插值区别。
- 使用Ros Moveit中rviz工具进行机械臂轨迹规划。
- Where Do Language Instructions Come From?
- In R2R, paths are relatively short, with detailed descriptions.

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
