+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "移动机器人"
skill_id = "mobile-robots"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "差速/阿克曼/全向底盘、四足步态与 WBC、人形 ZMP/MPC、自主导航分层架构"
math = false
source = "sources/content/skills/mobile-robots.md"
+++

# 移动机器人

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`mobile-robots`

## 技能概述

差速/阿克曼/全向底盘、四足步态与 WBC、人形 ZMP/MPC、自主导航分层架构

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 6G内生AI架构及AI大模型.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 视频理解典型模型与架构.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 视频生成典型模型与架构.md | MD |
| AI Basics/动手学深度学习 | 第十八章_后端架构选型、离线及实时计算.md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |
| AI Basics/DeepLearning-500-questions | 第十八章_后端架构选型、离线及实时计算.md | MD |
| AI Basics/DeepLearning-500-questions | modify_log.txt | TXT |
| AutoDrive/03-规划控制与预测 | L5 MPC.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第3章、占用网络的应用/14_第三章PPT.pdf`（sha `aa30dea9cd91`）· 第9页

移动机器人/自动驾驶
自动驾驶之心
移动机器人和自动驾驶领域的关系
共同点：
• 自动驾驶车辆可以看作是一种大型的移动机器人，如果假设接触水平地面的话，都是4DoF位姿。自
动驾驶技术让车辆能够感知环境并进行自主导航,这需要移动机器人技术作为支持。
• 自动驾驶技术借鉴并应用了移动机器人在环境感知、路径规划、自主导航等方面的算法与技术。比
如激光雷达、视觉传感、规划路径算法等。
• 移动机器人研究为自动驾驶技术积累了大量的基础研究成果。自动驾驶车在一开始阶段很大程度上
依靠移动机器人的理论和技术支撑。最近的就是embodied intelligence（具身智能）
• 移动机器人为自动驾驶技术提供了一个研究和试验平台。在自动驾驶车上搭载各种算法和设备进行
测试需要大量资源,而移动机器人提供了一个更为经济和方便的试验平台。
• 两者在技术路线和应用领域有交叉。比如自动驾驶车技术可以应用于机器人快递车,移动机器人中的
自主导航技术也可应用于自动驾驶车辆。
区别：
• 自动驾驶车辆是一种特殊的移动机器人，4个轮子固定了自动驾驶车辆的动力学和运动学模型。
•  自动驾驶的速度一般远高于移动机器人。一些低速送货无人车，或者自动驾驶里面的泊车等低速场
景，其技术栈更接近传统意义上的移动机器人。
• 移动机器人还可能配置有机械臂，机械臂部分就不属于移动机器人的范畴了。

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第3章、占用网络的应用/14_第三章PPT.pdf`（sha `aa30dea9cd91`）· 第11页

移动机器人/自动驾驶
自动驾驶之心
自动驾驶领域一些大厂商的occupancy networks应用
华为GOD
从公开资料来看，华为的GOD网络和Tesla的方案原理上并无明显区别。其白名单障碍物
就是能识别boundingbox的物体，异形障碍物就是Occupancy的世界表征。
不同点在于华为用的是前融合方案，传感器是有激光雷达。

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第3章、占用网络的应用/14_第三章PPT.pdf`（sha `aa30dea9cd91`）· 第13页

移动机器人/自动驾驶
自动驾驶之心
自动驾驶领域的
occupancy networks相关
papers。
大致可以分为2个部分，
一个是使用BEV架构下的
Occupancy networks来回
归Occupancy的如
SurroudOcc，OccFormer等。
另一类是使用Occupancy
来进行语义场景补全的，
如MonoScene，VoxFormer
等。
其他场景还有最近出现的
单目Occ等。这个自动驾
驶之心另有一门课程，这
里不做赘述了。

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第3章、占用网络的应用/14_第三章PPT.pdf`（sha `aa30dea9cd91`）· 第14页

移动机器人/自动驾驶
自动驾驶之心
Occupancy - Occupancy 表征用于其他任务
之前讲到Occupancy Networks接
Occupancy Head. 其实，这种Occupancy的
3D表征也可用于其他任务当中，比如目
标检测/场景补全/运动规划等。
OccNet （Scene as occupancy）
采用ViDAR(a)或3D占用空间(b)来表示物体,
已经得到了行业的认可[1,2],因为传统的
3D边界框无法详细描述日常驾驶场景中不
规则的车辆,例如(a)或(c)中的突出尾部。
如(d)中所示,将3D世界定义为占用空间更
有利于表示障碍物和避免碰撞。在本文中,
我们将占用空间视为如(e)所示的一种通用
的场景描述符,适用于检测之外的广泛驾
驶任务,如规划,并与以前的替代方案相比,
证明了其性能提升。

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第3章、占用网络的应用/14_第三章PPT.pdf`（sha `aa30dea9cd91`）· 第16页

移动机器人/自动驾驶
自动驾驶之心
Occupancy - Occupancy networks语义补全
的一篇比较出名的论文是旷视科技的
OccDepth。
本项工作借鉴了“人类使用双眼能比单
眼更好地感知3D世界中的深度信息”的
思想，提出了名为 OccDepth 的语义场景
补全⽅法。它分别显式和隐式地利⽤图
像中含有的深度信息，以帮助恢复良好
的 3D ⼏何结构。
在 SemanticKITTI 和 NYUv2 等数据集上的
⼤量实验表明，与当前基于纯视觉的 SSC
⽅法相⽐，提出的 OccDepth ⽅法均达到
了 SOTA，在 SemanticKITTI 上整体实现了
+4.82% mIoU 的提升，其中+2.49% mIoU
的提升来⾃隐式的深度优化，+2.33%
mIoU 提升来⾃于显式的深度蒸馏。 在
NYUv2 数据集上，与当前基于纯视觉的
SSC ⽅法相⽐， OccDepth 实现了+4.40%
mIoU 的提升。 甚⾄相⽐于所有 2.5D 、
3D 的⽅法， OccDepth 仍然实现了
+1.70% mIoU 的提升。

