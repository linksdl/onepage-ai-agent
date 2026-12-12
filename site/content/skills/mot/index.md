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
