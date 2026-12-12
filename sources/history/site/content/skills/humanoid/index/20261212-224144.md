+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "人形机器人"
skill_id = "humanoid"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "双足/全身控制/整机 RL 训练栈"
math = false
source = "sources/content/skills/humanoid.md"
+++

# 人形机器人

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`humanoid`

## 技能概述

双足/全身控制/整机 RL 训练栈（GR00T 基座与数据管线）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 遥操作课程-完结.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Teleoperation of Humanoid Robots：A Survey.pdf | PDF |
| AI Basics/动手学强化学习 | 基于深度强化学习的双足机器人步行运动控制_王志夫.caj | CAJ |
| PhyAI-shenlan/40-人形机器人运动控制 | 17深蓝学院-人形机器人运动控制-第3章-课件_学员版.pdf | PDF |
| PhyAI-shenlan/40-人形机器人运动控制 | 21-2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设计.pdf | PDF |
| RL Books/RLbook2020.pdf | RLbook2020.pdf | PDF |
| LLMs/LLMs | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf | PDF |
| LLMs/LLMs | 37-大模型（LLMs）强化学习——RLHF及其变种面.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 求知AI——你的AI求职、科研助手！
- 本课程为讲解目前机器人模仿学习采集数据过程中广泛使用的遥操
- 基于复现开源项目Open-TeleVision了解实战中的工程经验
- 了解一种基于MR技术的统一人形机器人遥操作解决方案
- 本课程提供代码和资料，主要有目前主流的遥操作方案相关论文与
- 代码，以及Open-TeleVision开源项目复现中缺少的数据采集与模型部
- 希望通过本课程的学习，都能够将遥操作技术应用到自己正在研究
- 本科就读机械电子工程专业，在校期间学习机器人相关技术，参与RoboMaster、数学建模等赛事并获奖，申请实用
- 曾就职于九号机器人有限公司，任嵌入式软件工程师，负责电机控制相关嵌入式软件研发。
- XX机器人有限公司，任软件工程师，负责机器人电控、通信系统等相关软件研发工作。
- 司，任软件工程师，负责机器人应用软件、具身智能等研发工作。
- 本节课为求知AI遥操作课程系列第四节，主要内容为构建一个统一人形机器人遥操作系统——UHR-T
- 根据前三节的内容分析，综合考虑下来，决定使用VR设备来完成遥操作系统。
- 本系统使用低成本的VR设备实现机器人的全身遥操
- 为了达到通用的目的，提出了一种基于3DSkeleton构建数字人体中间层的方案
- VR设备首先控制数字人体中间层，再通过重映射到机器人的数字孪生体，进而控制机器人

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
