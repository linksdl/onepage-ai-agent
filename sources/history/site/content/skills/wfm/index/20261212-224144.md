+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界基础模型（WFM）"
skill_id = "wfm"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "面向物理 AI 的世界基础模型；NVIDIA Cosmos 3 全模态 WFM 与后训练、仿真、合成数据"
math = false
source = "sources/content/skills/wfm.md"
+++

# 世界基础模型（WFM）

> **等级**：高阶 ｜ **子领域**：世界基座模型 ｜ **技能 ID**：`wfm`

## 技能概述

面向物理 AI 的世界基础模型；NVIDIA Cosmos 3 全模态 WFM 与后训练、仿真、合成数据

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学强化学习 | 基于深度强化学习的机械臂轨迹规划仿真_郑钧天.caj | CAJ |
| PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑） | 机器人遥操作技术与实践_第二章.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | A Survey of Embodied AI：From Simulators to Research Tasks.pdf | PDF |
| PhyAIs/20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） | 2_基准介绍和仿真.pdf | PDF |
| PhyAI-shenlan/40-人形机器人运动控制 | 9实践1：宇树G1仿真环境（Isaac Sim_Lab_MuJoCo）搭建与基础功能验证.pdf | PDF |
| PhyAI-shenlan/39-四足机器人从动力学建模到强化学习 | 9.1Project1：仿真环境搭建与动力学验证作业说明.pdf | PDF |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 44.5 实践：仿真环境中的机器人自主探索实践 (1).pdf | PDF |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 55.7 视觉空间定位及RoboCup仿真足球赛（第二期）_扫描版.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 2 基于 MuJoCo 的机器人仿真
- GPU加速仿真、Sim-to-Real迁移
- 真实机器人实验存在碰撞风险，硬件昂贵且维护成本高。
- 支持一键重置环境，精确控制光照、物体位置等变量，便
- 通过域随机化 (Domain Randomization) 技术，在仿真中训
- 年份 仿真环境 建模 物理系统 对象属性 控制器 动作能力
- 2016 DeepMind Lab 虚拟 - - Python、虚拟机器人控制器 导航
- 2017 AI2-THOR 虚拟 基础 多状态交互 Python、虚拟机器人控制器 导航，元动作
- 2018 CHALET 虚拟 基础 多状态交互 Python 导航，元动作
- 2018 VirtualHome 虚拟 - 多状态交互 虚拟机器人控制器 导航，元动作
- 2019 VRKitchen 虚拟 基础 多状态交互 Python、虚拟现实控制器 导航，元动作，人机交互
- 2019 iGibson 真实 基础 单状态交互 Python、虚拟机器人控制器 导航，元动作
- 2020 SAPIEN 虚拟 基础 多状态交互 Python、虚拟机器人控制器 导航，元动作
- 2020 Mujoco 虚拟 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器 导航，元动作，人机交互
- 2021 Robohive 虚拟 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器、空间鼠标 元动作，人机交互
- 2021 Robomimic 虚拟 高级 多状态交互 Python、虚拟机器人控制器 元动作，人机交互

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
