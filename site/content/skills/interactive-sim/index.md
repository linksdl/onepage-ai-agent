+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "交互式世界仿真"
skill_id = "interactive-sim"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "闭环可用的生成式环境、实时 rollout 进入观测-动作-反馈回路（Cosmos 3 Sim 系）"
math = false
source = "sources/content/skills/interactive-sim.md"
+++

# 交互式世界仿真

> **等级**：高阶 ｜ **子领域**：世界基座模型 ｜ **技能 ID**：`interactive-sim`

## 技能概述

闭环可用的生成式环境、实时 rollout 进入观测-动作-反馈回路（Cosmos 3 Sim 系）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/40-人形机器人运动控制 | 16-1实践3：人形机器人动作空间 HoST Sim2Sim 部署.pdf | PDF |
| LLMs/llm-cookbook | 3. 用一个简单的界面完成NLP任务 NLP tasks with a simple interface.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 15-action-recognition.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 15-action-recognition-checkpoint.ipynb | IPYNB |
| AI Basics/动手学强化学习 | Simulation Tools for Model-Based Robotics.pdf | PDF |
| AI Basics/动手学强化学习 | Comparative Analysis Between Gazebo and V-REP Robotic Simulators.pdf | PDF |
| AI Basics/动手学深度学习 | 第十八章_后端架构选型、离线及实时计算.md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 实践3：⼈形机器⼈动作空间HoSTSim2Sim部
- 深蓝学院《⼈形机器⼈运动控制》课程第1章
- 已完成实践1中MuJoCo+PyTorch环境配置
- 本作业对应课程第2章第2节：⼈形机器⼈动作空间（ActionSpace）。
- 境中，为23⾃由度UnitreeG1⼈形机器⼈部署HoST预训练策略，完成Sim2Sim站起控制。
- 理解增量动作空间设计 掌握HoST增量动作空间与标准残差动作空间的设计差
- 组装76维单步观测 o_t ，并维护6步历史 O_t （共
- 部署预训练策略 在MuJoCo中运⾏TorchScript策略，实现G1从躺倒姿
- 录制仿真视频 通过配置⽂件开启视频保存，⽤于作业提交
- 你需要完成的代码： deploy_mujoco_host_student.
- py 中的4个TODO（其余框架代码已提
- 4个TODO分别对应下⽂中的四个理论环节——状态读取、观测构建、历史维护、
- 动作映射——将在后续展开具体实现要求。
- 本节完整介绍HoST⽅法的理论背景，内容对应课程讲义第2章第2节。
- 阅读后续的环境配置与代码实现部分——理论中的每个公式，都将在后续的TODO中有直接的代码对
- 符号说明：下⽂公式均⽤纯⽂本表⽰，变量与代码/config的对应关系⻅各节表格。

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
