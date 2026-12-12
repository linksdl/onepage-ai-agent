+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多目标跟踪"
skill_id = "mot"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "数据关联（匈牙利/JPDA）、卡尔曼滤波轨迹、ReID 关联"
math = false
source = "sources/content/skills/mot.md"
+++

# 多目标跟踪

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`mot`

## 技能概述

数据关联（匈牙利/JPDA）、卡尔曼滤波轨迹、ReID 关联

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学强化学习 | Learning human behaviors from motion capture by adversarial imitation.pdf | PDF |
| AI Basics/动手学强化学习 | Motion-Control-of-a-Ball-Throwing-Robot-with-a-Flexible-Robotic-Arm.pdf | PDF |
| AutoDrive/03-规划控制与预测 | Local_Path_Planning_And_Motion_Control_For_Agv_In_Positioning.pdf | PDF |
| AutoDrive/03-规划控制与预测 | A Survey of Motion Planning and Control Techniques for Self-driving Urban Vehicles 2016.pdf | PDF |
| Learning/03-规划控制与预测 | Local_Path_Planning_And_Motion_Control_For_Agv_In_Positioning.pdf | PDF |
| Learning/03-规划控制与预测 | A Survey of Motion Planning and Control Techniques for Self-driving Urban Vehicles 2016.pdf | PDF |
| PnC_Codes/python_motion_planning | requirements.txt | TXT |
| PnC_Codes/python_motion_planning | reference.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- The problem of building a programmable humanoid dates back centuries.
- Yet current methods for humanoid control fall short of our desires.
- Figure 2: GAIL framework with the addition of context variable, c, for multi-behavior policies.
- We describe our variant of generative adversarial imitation learning (GAIL,).
- To train this policy, we use the adversarial imitation learning algorithm.
- Input: Set of demonstration observations {zd t,cd t}t=1.
- Execute policy rollouts to collect Tg timestep observations, {zg t,cg t}t=1.
- Compute rewards {rt = − log(1 −Dφ(zg t,cg t ))}t=1.
- Simulation: All simulations make use of the physics engine MuJoCo ().
- Policies are successfully trained with partial states and across bodies.
- This robot throws a ball at a set speed with a proper control torque.
- Hamilton’s principle.
- Open Science Index, Computer and Information Engineering Vol:7, No:7, 2013 waset.
- This location is called “gbest”.
- Authorized licensed use limited to: BEIJING INSTITUTE OF TECHNOLOGY.
- Downloaded on November 17,2022 at 11:01:19 UTC from IEEE Xplore.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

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

### 来源：`AutoDrive/02-传感器标定与融合/20230810-多传感器融合跟踪全栈教程/多传感器融合跟踪全栈教程（视频 答疑）/2 （一）自动驾驶中的融合跟踪/003.第1节-自动驾驶中的融合跟踪PPT.pdf`（sha `48fbfbd9a004`）· 第24页

自动驾驶之心
多目标跟踪的数据集与性能指标
◼ KITTI（Karlsruhe Institute of Technology and Toyota Technological Institute）
◼ 2011年由德国卡尔斯鲁厄理工学院和丰田美国技术研究院联合创办
◼ 移动机器人和自动驾驶领域最常用的数据集之一
◼ 包含市区、乡村和高速公路等场景采集的真实图像数据
◼ 传感器包括彩色（双目）相机，激光雷达，GPS及惯导系统等
◼ KITTI：Tracking Benchmark
◼ 包括21个训练场景/视频/序列和29个测试场景/视频/序列
◼ Object Tracking Evaluation (2D bounding-boxes）
◼ Multi-Object Tracking and Segmentation (MOTS) Evaluation
◼ Segmenting and Tracking Every Pixel (STEP) Evaluation

### 来源：`AutoDrive/02-传感器标定与融合/20230810-多传感器融合跟踪全栈教程/多传感器融合跟踪全栈教程（视频 答疑）/2 （一）自动驾驶中的融合跟踪/003.第1节-自动驾驶中的融合跟踪PPT.pdf`（sha `48fbfbd9a004`）· 第25页

自动驾驶之心
多目标跟踪的数据集与性能指标
◼ nuScenes Dataset
◼ 2019年由Motional团队（前nuTonomy公司）公布的超大规模自动驾驶公共数据集
◼ 包括在波士顿和新加坡采集的1000个驾驶场景、140万帧图像和39万帧激光雷达点云数据
◼ 标注了23个物体类别和140万个三维检测框
◼ 传感器包括1个激光雷达，5个毫米波雷达，6个摄像头，GPS及IMU
◼ Tracking Task
◼ 3D Multi Object Online Tracking with inputs of camera, lidar and radar.
sample_result {
"sample_token":   <str>         -- Foreign key. Identifies the sample/keyframe for which objects are detected.
"translation":    <float> [3]   -- Estimated bounding box location in meters in the global frame: center_x, center_y, center_z.
"size":           <float> [3]   -- Estimated bounding box size in meters: width, length, height.
"rotation":       <float> [4]   -- Estimated bounding box orientation as quaternion in the global frame: w, x, y, z.
"velocity":       <float> [2]   -- Estimated bounding box velocity in m/s in the global frame: vx, vy.
"tracking_id":    <str>         -- Unique object id that is used to identify an object track across samples.
"tracking_name":  <str>         -- The predicted class for this sample_result, e.g. car, pedestrian.
Note that the tracking_name cannot change throughout a track.
"tracking_score": <float>       -- Object prediction score between 0 and 1 for the class identified by tracking_name.
We average over frame level scores to compute the track level score.
The score is used to determine positive and negative tracks via thresholding.
}

