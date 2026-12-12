+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "目标跟踪"
skill_id = "cv-track"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "单目标跟踪、相关滤波、SDE/判别式跟踪（多目标跟踪见 mot）"
math = false
source = "sources/content/skills/cv-track.md"
+++

# 目标跟踪

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`cv-track`

## 技能概述

单目标跟踪、相关滤波、SDE/判别式跟踪（多目标跟踪见 mot）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/Interview-for-Algorithm-Engineer | 目标跟踪高频知识点.md | MD |
| AI Basics/动手学强化学习 | Learning human behaviors from motion capture by adversarial imitation.pdf | PDF |
| AI Basics/动手学强化学习 | Motion-Control-of-a-Ball-Throwing-Robot-with-a-Flexible-Robotic-Arm.pdf | PDF |
| AutoDrive/03-规划控制与预测 | Local_Path_Planning_And_Motion_Control_For_Agv_In_Positioning.pdf | PDF |
| AutoDrive/03-规划控制与预测 | A Survey of Motion Planning and Control Techniques for Self-driving Urban Vehicles 2016.pdf | PDF |
| AutoDrive/02-传感器标定与融合 | 016.第3节-目标跟踪中的数据关联PPT.pdf | PDF |
| AutoDrive/02-传感器标定与融合 | 第3节-目标跟踪中的数据关联PPT.pdf | PDF |
| AutoDrive/01-感知与融合 | 22_第四章 毫米波雷达目标跟踪PPT.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20231115-国内首门毫米波&4D毫米波雷达理论实战教程/13.国内首门毫米波&4D毫米波雷达理论实战教程/四． 毫米波雷达目标跟踪/22_第四章 毫米波雷达目标跟踪PPT.pdf`（sha `f267a2e224d2`）· 第23页

Internal
基于概率数据的关联PDA&JPDA
自动驾驶之心
• 4D毫米波雷达所采用的关联方法，关联逻辑能处理更复杂的场景
• PDA：Probabilistic Data Association 概率数据关联
• JPDA：Joint Probabilistic Data Association 联合概率数据关联
• PDA与JPDA的差异：前者只能处理单目标跟踪问题，后者可处理多目标跟踪问题
• PDA&JPDA工作思路：通过大量的相关计算给出每个有效观测值的概率加权系数，
从而计算所有有效观测值的加权和作为真实目标观测值的估计，从而来更新目标状态
• 流程图：
• （1）预测Innovation矩阵；（2）计算可行联合事件概率；（3）评估关联概
率；（4）更新Innovation矩阵
PDA和JPDA的差别

### 来源：`AutoDrive/01-感知与融合/20230820-多模态融合3D目标检测教程（视频+答疑）/5.多模态融合3D目标检测教程（视频 答疑）/一、多模态感知基础介绍/1_多模态感知基础介绍PPT.pdf`（sha `be2e69b7b8f8`）· 第5页

个人介绍
1. 华中科技大学博士在读
2. 目前主要研究方向：三维目标检测、三维多目标跟踪、多模态融合
3. 研究成果：以主要作者（一作/共一/通讯）在相关顶级期刊/会议TPAMI、
AAAI、ECCV、ICRA等发表6篇，Google scholar引用量600+
4. 担任ICCV，AAAI，IJCAI，ICRA，RAL，TCSVT等众多顶级会议或期刊的
审稿人
5. 授课内容：多模态融合的三维目标检测
自动驾驶之心

### 来源：`AutoDrive/01-感知与融合/20231115-国内首门毫米波&4D毫米波雷达理论实战教程/13.国内首门毫米波&4D毫米波雷达理论实战教程/四． 毫米波雷达目标跟踪/22_第四章 毫米波雷达目标跟踪PPT.pdf`（sha `f267a2e224d2`）· 第4页

Internal
二维平面运动模型
自动驾驶之心
目标跟踪的核心任务：对目标的位置、速度、加速度、角度等状态量进行估计。
二维平面运动假设
• 只考虑纵向（X轴）和横向（Y轴）的运动
• 一般在跟踪时把目标看作是一个点目标
• 运动学模型（kinematic model）：牛顿运动定律
• 动力学模型（dynamic model）：轮胎模型、自行车模型
y
x
(x,y)
v
?
(x’,y’)
V’ ? + ωt
二维平面运动
二维平面运动微分方程

### 来源：`AutoDrive/01-感知与融合/20231115-国内首门毫米波&4D毫米波雷达理论实战教程/13.国内首门毫米波&4D毫米波雷达理论实战教程/四． 毫米波雷达目标跟踪/22_第四章 毫米波雷达目标跟踪PPT.pdf`（sha `f267a2e224d2`）· 第21页

Internal
目标点云关联的意义
自动驾驶之心
关联的意义：
• 在目标检测的基础上寻找最优的关联目标对。
• 确定传感器接收到的量测和目标源之间的对应关系，这种关系在传感器观测过程和目标跟踪环境中存在
着各种不确定性和随机性。
• 计算当前帧中，从检测器检测到的每一个观测值与前一帧跟踪器中可能的各种跟踪目标之间的关联概率，
通过概率的匹配度去关联前后帧之间的信息。
预测 关联 更新

### 来源：`AutoDrive/01-感知与融合/20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）/18.BEV模型部署全栈教程(3D检测+车道线+Occ)/0. 资料/pdf/第七章/基于bev模型障碍物跟踪实战.pdf`（sha `94861232bbab`）· 第5页

1）障碍物跟踪任务介绍
自动驾驶之心
www.zdjszx.com
多目标跟踪，一般简称为MOT(Multiple
Object Tracking)，也有一些文献称作
MTT(Multiple Target Tracking)。在事先不
知道目标数量的情况下，对视频中的行
人、汽车、动物等多个目标进行检测并
赋予ID进行轨迹跟踪。不同的目标拥有
不同的ID，以便实现后续的轨迹预测、
精准查找等工作。
MOT是计算机视觉领域的一项关键技术
，在自动驾驶、智能监控、行为识别等
方向应用广泛。如左图所示，对于输入
视频，输出目标的跟踪结果，包括目标
包围框和对应的ID编号。理论上，同一
个目标的ID编号保持不变。

