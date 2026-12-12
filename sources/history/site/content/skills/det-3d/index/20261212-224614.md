+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "3D 目标检测"
skill_id = "det-3d"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "DETR3D/PETR 系列、多视角融合、时序融合、LiDAR 体素路线（VoxelNet/SECOND 稀疏卷积/PointPillars 柱编码）"
math = false
source = "sources/content/skills/det-3d.md"
+++

# 3D 目标检测

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`det-3d`

## 技能概述

DETR3D/PETR 系列、多视角融合、时序融合、LiDAR 体素路线（VoxelNet/SECOND 稀疏卷积/PointPillars 柱编码）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/01-感知与融合 | 1.7 课件-目标检测简介.pptx | PPTX |
| AutoDrive/01-感知与融合 | 12.【文档】Lidar和Camera融合感知算法PPT.pdf | PDF |
| LLMs/LLMs | 14-CRAMMING TRAINING A LANGUAGE MODEL ON A.pdf | PDF |
| LLMs/LLMs | 18-Training Compute-Optimal Large Language Models.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 目标检测高频知识点.md | MD |
| AI Basics/动手学计算机视觉 | 12-object-detection.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 12-object-detection-checkpoint.ipynb | IPYNB |
| AI Basics/动手学深度学习 | 第八章_目标检测.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- ➢ BEV感知是一个建立在众多子任务上的
- ➢ 包括毫米波雷达、激光雷达点云、相机
- ➢ 依照输入的不同，BEV感知算法有进一
- ➢ 多模态传感器融合意味着信息互补、稳定，是自动驾驶感知的重要一环。
- ➢ 前融合（数据级融合）指通过空间对齐直接融合不同模态的原始传感器数据。
- ➢ 深度融合（特征级融合）指通过级联或者元素相乘在特征空间中融合跨模态数据。
- ➢ 后融合（目标级融合）指将各模态模型的预测结果进行融合，做出最终决策。
- ➢ 包括相机模块Camera Stream，点云模块LiDAR Stream以及融合模块
-  mean Average Precision mAP：最常用的评价指标之一了，不过nuScenes使用的是距离度量，而非IoU
-  mean Average Translation Error (mATE)：平均平移误差，单位是m
-  mean Average Scale Error (mASE)：平均尺寸误差，以IoU作为度量
-  mean Average Orientation Error (mAOE)：平均角度误差，以弧度值作为度量
-  mean Average Velocity Error (mAVE)：平均速度误差，m/s
-  mean Average Attribute Error (mAAE)：平均属性错误，1−acc, 其中acc 为类别分类准确度
-  nuScenes detection score (NDS)：一半基于检测性能（mAP），而另一半基于检测性能根据位置、大

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
