+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SAPIEN"
skill_id = "sapien"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "PartNet-Mobility 铰链物体、物理交互仿真"
math = false
source = "sources/content/skills/sapien.md"
+++

# SAPIEN

> **等级**：进阶 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`sapien`

## 技能概述

PartNet-Mobility 铰链物体、物理交互仿真

## 关键要点（联网核实）

SAPIEN 是斯坦福 Hao Su 团队的机器人仿真平台，以 PartNet-Mobility 铰链物体物理交互仿真见长；其继任者 ManiSkill3（2024，RSS 2025）基于 SAPIEN 做 GPU 并行：单张 4090 采集 RGBD+分割 30000+ FPS，比多数仿真器快 10–1000×，支持异构并行（每个环境不同场景）、Real2Sim 真机策略加速评测（60–100×），内置 PPO/SAC/Diffusion Policy/Octo 等基线。

## 知识点拆解

- **PartNet-Mobility 铰链物体**
- **物理交互仿真**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「PartNet-Mobility 铰链物体」的原理与适用场景？
- 能否说清「物理交互仿真」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/第七章/第七章第六次课/Dataset.pdf`（sha `4250c923fcb2`）· 第12页

Evaluation
pManiSkills2&3
• Unified Benchmark for Generic and Generalizable
Manipulation skills, with simulation, data and
benchmark tasks
• ManiSkill2 includes 20 manipulation task families with
2000+ object models and 4M+ demonstration frames
• Based on SAPIEN simulator
• Gym-interface for learning workflows
• GPU acceleration for vectorized env (Maniskills3)
• Soft-body support

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/第七章/第七章第六次课/Dataset.pdf`（sha `4250c923fcb2`）· 第13页

Evaluation
pSimplerEnv
• Simulation for VLA
• Try to match the simulation and real-world
performance
• Based on SAPIEN simulator
• Real-to-sim evaluation
• Goole robot and bridgedata setup
• Simple interface

### 来源：`PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok/自动驾驶之心具身智能VLA算法与实战课程/课程PPT/1.0 第一章 VLA基础介绍.pdf`（sha `9c48993b9d49`）· 第24页

VLA的数据基础1--仿真环境
具身智能之心
www.zdjszx.com
渲染
引擎
SAPIEN是一款先进的物理模拟器，支持强化学习
和机器人技术，提供了纯Python接口。它能够模
拟机器人、刚体及关节对象，并支持多种视觉
效果如深度图、法线图等。
Maniskill系列
Robotwin系列
仿真环境

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大小脑算法综述/具身多模态大模型/Exploring Embodied Multimodal Large Models Development, Datasets, and Future Directions.pdf`（sha `86b92f501889`）· 第14页

Table 1: Embodied perception large models
Model Architecture Size Platform Dataset Hardware Year
Octopus [59] MPT-7B, CLIP VIT-L/14 [37] - (Sim) OctoGibson [60], OctoGTA OctoGibson, OctoGTA - 2025
AlphaBlock [61] Vicuna [62], ViT-G/14 [63] - Franka Emika Research 3 robot arm AlphaBlock 2 RTX A6000 2023
CoPa [64] GraspNet [65], GPT-4V - Franka Emika Panda - - 2024
ReKep [66] DINOv2 [36], GPT-4o [67] -
Wheeled Single-Arm
Platform and
Stationary Dual-Arm
Platform
- - 2024
RobotGPT [68] - - PyBullet, MoveIt and ros franka - - 2024
Voxposer [69] - - Franka Emika Panda real, SAPIEN [70] - 2023
PaLM-E [47] ViT, OSRT [71] -
TAMP,
Language-Table,
Mobile Manipulation
- - 2023
RT-1 [72] EfficientNet-B3 [73] - Everyday Robots RT-1 - 2022
RT-2 [74] PaLI-X, PaLM-E - 7DoF mobile manipulator - - 2023
RT-H [75] ViT [32], PaLI-X [76] 55B - - - 2024
RoboFlamingo [77] OpenFlamingo [78] - Franka Emika Panda CALVIN [79] 8 NVIDIA Tesla A100 2023
Openvla [80] Prismatic-7B [81] 7B WidowX robot BridgeData V2 [82]
21,500
A100-hours and
RTX 4090
(6HZ)
2024
RoboMamba [83] Mamba [84] - Franka Emika Panda, SAPIEN
LLaVA-LCS [85],
LLaVA-v1.5 [85],
LRV-INSTRUCT [86],
RoboVQA [87]
NVIDIA A100 2024
Currently, there are two main types of large models for embodied per-
ception: one is based directly on GPT, and the other is based on other large
models. The detailed information of these models can be found in Table 1.
3.1.1. GPT-Based Large Models
The general large model can accept specific text instructions tailo

### 来源：`PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑）/二、夹爪遥操算法调试：MuJoCo仿真环境/机器人遥操作技术与实践_第二章.pdf`（sha `a64ed457fce0`）· 第6页

2.1.2 仿真平台概览
年份 仿真环境 建模 物理系统 对象属性 控制器 动作能力
2016 DeepMind Lab 虚拟 - - Python、虚拟机器人控制器 导航
2017 AI2-THOR 虚拟 基础 多状态交互 Python、虚拟机器人控制器 导航，元动作
2018 CHALET 虚拟 基础 多状态交互 Python 导航，元动作
2018 VirtualHome 虚拟 - 多状态交互 虚拟机器人控制器 导航，元动作
2019 VRKitchen 虚拟 基础 多状态交互 Python、虚拟现实控制器 导航，元动作，人机交互
2019 Habitat-Sim 真实 - - - 导航
2019 iGibson 真实 基础 单状态交互 Python、虚拟机器人控制器 导航，元动作
2020 SAPIEN 虚拟 基础 多状态交互 Python、虚拟机器人控制器 导航，元动作
2020 Mujoco 虚拟 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器 导航，元动作，人机交互
2021 Robohive 虚拟 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器、空间鼠标 元动作，人机交互
2021 Robomimic 虚拟 高级 多状态交互 Python、虚拟机器人控制器 元动作，人机交互
2021 Nvidia Issac 真实 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器、空间鼠标 导航，元动作，人机交互

