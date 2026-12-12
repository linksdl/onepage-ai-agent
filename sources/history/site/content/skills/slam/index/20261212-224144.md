+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SLAM"
skill_id = "slam"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "前端-后端-回环架构、视觉 SLAM（ORB-SLAM3/VINS）、LiDAR SLAM（LOAM/LIO-SAM）、多传感器融合、离线 SfM/MVS 管线（COLMAP）对照"
math = false
source = "sources/content/skills/slam.md"
+++

# SLAM

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`slam`

## 技能概述

前端-后端-回环架构、视觉 SLAM（ORB-SLAM3/VINS）、LiDAR SLAM（LOAM/LIO-SAM）、多传感器融合、离线 SfM/MVS 管线（COLMAP）对照

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/Deep-Learning-Interview-Book | SLAM.md | MD |
| PnC_Codes/PythonRobotics-master | slam_main.rst | RST |
| PnC_Codes/PythonRobotics-master | iterative_closest_point_matching_main.rst | RST |
| AI Basics/动手学深度学习 | 第十八章_后端架构选型、离线及实时计算.md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |
| AI Basics/DeepLearning-500-questions | 第十八章_后端架构选型、离线及实时计算.md | MD |
| AI Basics/DeepLearning-500-questions | modify_log.txt | TXT |
| AutoDrive/02-传感器标定与融合 | 多传感器融合：毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式）.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 随着路径的不断延伸，机器人在建图过程中会存在一些累计误差，除了利用局部优化、全局优化等来调整之外，还可以利用回环检测来优化位姿。
- 回环检测，又称闭环检测，是指机器人识别曾到达某场景，使得地图闭环的能力。
- 说的简单点，就是机器人在左转一下，右转一下建图的时候能意识到某个地方是“我”曾经来过的，然后把此刻生成的地图与刚刚生成的地图做匹配。
- 回环检测之所以能成为一个难点，是因为：如果回环检测成功，可以显著地减小累积误差，帮助机器人更精准、快速的进行避障导航工作。
- 而错误的检测结果可能使地图变得很糟糕。
- 因此，回环检测在大面积、大场景地图构建上是非常有必要的 。
- 那么，怎么才能让机器人的回环检测能力得到一个质的提升呢？
- 0 算是提升机器人回环检测能力的一大突破。
- 0采用图优化的方式进行建图，进行了图片集成与优化处理，当机器人运动到已经探索过的原环境时，SLAM 3.
- 0可依赖内部的拓扑图进行主动式的闭环检测。
- 当发现了新的闭环信息后，SLAM 3.
- 0使用Bundle Adjuestment(BA)等算法对原先的位姿拓扑地图进行修正（即进行图优化），从而能有效的进行闭环后地图的修正，实现更加可靠的环境建图。
- 0环路闭合逻辑：先小闭环，后大闭环 ；选择特征丰富的点作为闭环点；多走重合之路，完善闭环细节。
- 除了SLAM算法的升级和优化之外，现在还有很多系统采用成熟的词袋模型方法来帮助机器人完成闭环，说的简单点就是把帧与帧之间进行特征比配。
- 从每幅图像中提取特征点和特征描述，特征描述一般是一个多维向量，因此可以计算两个特征描述之间的距离；
- 将这些特征描述进行聚类（比如k－means），类别的个数就是词典的单词数，比如1000；也可以用Beyes、SVM等；

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
