+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA"
skill_id = "vla"
level = "进阶"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "RT-1/RT-2/OpenVLA/π0 技术路线对比、残差 VLA（冻结骨干+RL 残差修正）"
math = false
source = "sources/content/skills/vla.md"
+++

# VLA

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla`

## 技能概述

RT-1/RT-2/OpenVLA/π0 技术路线对比、残差 VLA（冻结骨干+RL 残差修正）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok | 2.5 RT-2&OpenVLA算法详解.pptx | PPTX |
| PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok | 2.5 RT-2&OpenVLA算法详解.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | VLA+RL算法与实战课程（一年期）.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Refined Policy Distillation From VLA Generalists to RL Experts.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | 3d-vla A 3d vision-language-action generative world model.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 5 物理世界强化学习.pdf | PDF |
| PhyAI-shenlan/34-深蓝-机器人抓取与操作 | L7 sec5 VLA：RT系列、Octo与OpenVLA.pdf | PDF |
| Interview/VLA算法工程师面试题库.pdf | VLA算法工程师面试题库.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- RT-2的base基座大模型 OpenVLA的base基座大模型
- 给定问题（Language）,观测（Observation）,生成最后能够让
- Next token prediction!
- PALI-X的词表里面就有0-999的数字，
- word embedding 在这个过程中需要更新
- PALM-E的词表里面就有0-9的数字，
- VLA+RL算法与实战课程（⼀年期）
- 随着⼤模型能⼒的不断提升，VLM赋予了VLA模型跨模态感知的能⼒，能够理解复杂的视觉与语⾔场景，泛化能⼒较
- 然⽽，通⽤理解之外，VLA的缺点也⽐较明显：在执⾏复杂、精细化的任务时，也⾮常依赖数据的质量和分布，模
- 型缺乏基于环境反馈的持续修正能⼒，这使得传统的模仿学习⽅法难以在现实世界中⾼效应⽤。
- 强化学习（RL）已经存在多年，算不上⼀个新学科，因其具备极强的动作适应性，在机器⼈领域应⽤较多。
- 理解复杂的⾃然语⾔指令和常识，导致其不能单独完成各类复杂的动作。
- 值得庆幸的是，RL的策略优化能⼒为VLA提供了从“理解”⾛向“执⾏优化”的关键机制。
- 可以在保持VLA感知与语⾔能⼒的同时，对动作进⾏闭环优化，弥补模仿学习在OOD（分布外状态）和误差累积上的
- 也正是基于这个原因，不少团队开始将重点转向“VLA和RL”的结合，这也被认为是“解决具身复杂任务的关键”。
- ⽆论是国内的团队（⽐如清华推出Rlinf）还是国外的团队（如physical intelligence的pi0.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok/自动驾驶之心具身智能VLA算法与实战课程/第7章 大作业/VLA Project.pdf`（sha `2cc19d9b249c`）· 第2页

OpenVLA-OFT：
ILIAD/openvla-mini)，只有0.25B的Qwen-VL, 初步性能上和OpenVLA没有差异
数据和环境：
环境: libero
数据集下载: git clone git@hf.co:datasets/openvla/modified_libero_rlds

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/alvinn_self_driving.pdf`（sha `fe36c65932b6`）· 第1页

ALVINN:
AN AUTONOMOUS LAND VEHICLE IN A
NEURAL NETWORK
Dean A. Pomerleau
Computer Science Department
Carnegie Mellon University
Pittsburgh, PA 15213
ABSTRACT
ALVINN (Autonomous Land Vehicle In a Neural Network) is a 3-layer
back-propagation network designed for the task of road following. Cur­
rently ALVINN takes images from a camera and a laser range finder as input
and produces as output the direction the vehicle should travel in order to
follow the road. Training has been conducted using simulated road images.
Successful tests on the Carnegie Mellon autonomous navigation test vehicle
indicate that the network can effectively follow real roads under certain field
conditions. The representation developed to perfOIm the task differs dra­
matically when the networlc is trained under various conditions, suggesting
the possibility of a novel adaptive autonomous navigation system capable of
tailoring its processing to the conditions at hand.
INTRODUCTION
Autonomous navigation has been a difficult problem for traditional vision and robotic
techniques, primarily because of the noise and variability associated with real world
scenes. Autonomous navigation systems based on traditional image processing and pat­
tern recognition techniques often perform well under certain conditions but have problems
with others. Part of the difficulty stems from the fact that the processing performed by
these systems remains fixed across various driving situations.
Artificial neural networks have disp

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/alvinn_self_driving.pdf`（sha `fe36c65932b6`）· 第2页

306 Pomerleau
Road Intensity
Feedback Unit
30x32 Video
Input Retina
45 Direction
Output Units
8x32 Range Finder
Input Retina
Figure 1: AL VINN Architecture
(See Figure 1). The input layer is divided into three sets of units: two "retinas" and a
single intensity feedback unit. The two retinas correspond to the two forms of sensory
input available on the NAVLAB vehicle; video and range information. The first retina,
consisting of 3002 units, receives video camera input from a road scene. The activation
level of each unit in this retina is proportional to the intensity in the blue color band of
the corresponding patch of the image. The blue band of the color image is used because
it provides the highest contrast between the road and the non-road. The second retina,
consisting of 8x32 units, receives input from a laser range finder. The activation level of
each unit in this retina is proportional to the proximity of the corresponding area in the
image. The road intensity feedback unit indicates whether the road is lighter or darker
than the non-road in the previous image. Each of these 1217 input units is fully connected
to the hidden layer of 29 units, which is in tum fully connected to the output layer.
The output layer consists of 46 units, divided into two groups. The first set of 45 units
is a linear representation of the tum curvature along which the vehicle should travel in
order to head towards the road center. The middle unit represents the "travel straight
ahead" condit

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/alvinn_self_driving.pdf`（sha `fe36c65932b6`）· 第4页

· 308 Pomerleau
Figure 3: NAVLAB, the eMU autonomous navigation test vehicle.
propagation simulator described in [Pomerleau et al., 1988]. Training involves first cre­
ating a set of 1200 road snapshots depicting roads with a wide variety of retinal orienta­
tions and positions, under a variety of lighting conditions and with realistic noise levels.
Back-propagation is then conducted using this set of exemplars until only asymptotic
performance improvements appear likely. During the early stages of training, the input
road intensity unit is given a random activation level. This is done to prevent the net­
work from merely learning to copy the activation level of the input road intensity unit
to the output road intensity unit, since their activation levels should almost always be
identical because the relative intensity of the road and the non-road does not often change
between two successive images. Once the network has developed a representation that
uses image characteristics to determine the activation level for the output road intensity
unit, the network is given as input whether the road would have been darker or lighter
than the non-road in the previous image. Using this extra information concerning the
relative brightness of the road and the non-road, the network is better able to determine
the correct direction for the vehicle to trave1.
After 40 epochs of training on the 1200 simulated road snapshots, the network correctly
dictates a tum curvature within two units of

### 来源：`AutoDrive/03-规划控制与预测/20250615-自动驾驶端到端与规划控制小班课（第三期）-ok/自动驾驶端到端与规划控制小班课（第三期）.pdf`（sha `eed6d1ae3620`）· 第13页

第五章：端到端⾃动驾驶
近两年端到端⾃动驾驶爆⽕以后，很多传统规控的⼩伙伴都在担忧会不会被端到端替代，后⾯该找什么样的出路。为了回答
这个问题，本次⼩班课的第五章我们新增了端到端⾃动驾驶的章节。这⼀章节宁⽼师将会带领⼤家全⾯了解⼀段式端到端、
⼆段式端到端以及当下最⽕的⾃动驾驶和⼤语⾔模型的结合VLM & VLA。从传统规控的⻆度深⼊分析这些⼯作有什么优势和
局限性，传统规控的壁垒到底在哪⾥！内容主要包括：

