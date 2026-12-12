+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Isaac Sim/Gym"
skill_id = "isaac"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "GPU 并行仿真、Isaac Lab RL 训练环境"
math = false
source = "sources/content/skills/isaac.md"
+++

# Isaac Sim/Gym

> **等级**：进阶 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`isaac`

## 技能概述

GPU 并行仿真、Isaac Lab RL 训练环境

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/40-人形机器人运动控制 | 9实践1：宇树G1仿真环境（Isaac Sim_Lab_MuJoCo）搭建与基础功能验证.pdf | PDF |
| LLMs/LLMs | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf | PDF |
| AI Basics/动手学强化学习 | simplified_ppo_objective.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | VLA-RL_Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning.pdf | PDF |
| Learning/LLMs | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf | PDF |
| Learning/LLMs-Interview | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf | PDF |
| PhyAI-shenlan/40-人形机器人运动控制 | 16-1实践3：人形机器人动作空间 HoST Sim2Sim 部署.pdf | PDF |
| RL Books/RLbook2020.pdf | RLbook2020.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 实践1：宇树G1仿真环境（Isaac
- Sim/Lab/MuJoCo）搭建与基础功能验证
- 搭建宇树G1⼈形机器⼈强化学习环境
- 跑通UnitreeRLLab训练与Sim2Sim实验
- 为后续运动控制算法开发与验证打好基础
- 显卡(GPU)：NVIDIARTX系列(显存≥8GB)
- 显卡驱动：版本≥525，必须与CUDA版本匹配（如果 Ubuntu 22.
- 在开始安装前，请在终端执⾏以下命令验证系统基础条件：
- 04上，IsaacSim⽀持pip安装和⼆进制安装两种⽅式。
- 具备直观清晰的⽬录结构，便于问题定位
- sh 实现与IsaacLab的⽆缝对接
- 更便于管理路径、缓存、扩展及环境变量
- 与官⽅⽂档完全⼀致，减少兼容性问题
- 为保持环境⼀致性，建议统⼀使⽤以下⽬录布局：
- IsaacLab官⽅⼆进制安装⽂档：
- 从官⽅下载⻚获取 Isaac Sim 5.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok/自动驾驶之心具身智能VLA算法与实战课程/课程PPT/1.0 第一章 VLA基础介绍.pdf`（sha `9c48993b9d49`）· 第25页

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
Isaac Sim/Gym 是 NVIDIA Omniverse 平台的分布
式模拟器，提供了针对机器人模拟的强大功能
，并与现有的 ROS 和 ROS2 兼容，能够通过
ROS/ROS2 进行与仿真相关的操作。
仿真环境

