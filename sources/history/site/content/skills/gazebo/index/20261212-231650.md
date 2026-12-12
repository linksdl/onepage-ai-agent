+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Gazebo"
skill_id = "gazebo"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Gazebo/ROS 集成仿真、传感器插件与世界建模"
math = false
source = "sources/content/skills/gazebo.md"
+++

# Gazebo

> **等级**：基础 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`gazebo`

## 技能概述

Gazebo/ROS 集成仿真、传感器插件与世界建模

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学强化学习 | Comparative Analysis Between Gazebo and V-REP Robotic Simulators.pdf | PDF |
| LLMs/llm-cookbook | 5. 交叉编码器的重排序 Cross-encoder re-ranking.ipynb | IPYNB |
| LLMs/llm-cookbook | microsoft_annual_report_2022.pdf | PDF |
| LLMs/LLMs | ChatLog- Recording and Analyzing ChatGPT Across Time.pdf | PDF |
| AI Basics/动手学强化学习 | Software Manual, UR.pdf | PDF |
| AutoDrive/03-规划控制与预测 | introduction.ipynb | IPYNB |
| AutoDrive/03-规划控制与预测 | requirements.txt | TXT |
| AutoDrive/05-仿真开发 | 24_第三章课件.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- All content following this page was uploaded by Lucas Nogueira on 12 March 2019.
- The user has requested enhancement of the downloaded file.
- Email: lucas afonso@hotmail.
- Pioneer 2DX robot.
- In Section III, some details of both simulators are presented.
- Finally, in Section VI, I present my conclusions.
- Cognition and Dynamicist cognitive paradigms.
- In this section, I point out these features.
- It is also possible to use Fig.
- Gazebo and V-REP simulators.
- Robotics, which are based on Zurich, Switzerland.
- The consequent has 4 granules.
- They were performed on a Ubuntu 14.
- How easy it was to create world models like the labyrinth.
- How much CPU power does the simulator needs.
- Gazebo is the default simulator used in ROS framework.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/ROS/ROS2Learn.pdf`（sha `c488084268b1`）· 第6页

6
Algorithm 3 Actor Critic using Kronecker-Factored
Trust Region (ACKTR)
1: Assume shared parameter vector for the actor a and
v for the critic.
2: Assume global shared counter T = 0
3: Initialize step counter t← 1
4: repeat
5: Reset action a← 0 and state s← 0
6: tstart = t
7: Get state st
8: repeat
9: Perform action at according to policy
π(at|st; θ′)
10: Receive reward rt and new state st+1
11: t←t + 1
12: T ←T + 1
13: until terminal st or t−tstart == tmax
14: R =



0, for terminal st
V (st,θ′ v), for non − terminal st.
15: for i = t− 1,tstart do
16: R←ri + γR
17: Calculate natural gradient for the actor:
18: Fa = Ep(τ )[∇θ log π(at|st)(∇θ log π(at|st))T ]
19: p(τ ) = p(s0) ∏T t=0 π(at|st)p(st+1|st,at),
20: with p(τ ) as distribution of trajectories col-
lected during training
21: if a and v are joint then
22: Output of the critic v is deﬁned to be a Gaus-
sian distribution: p(v|st) ∼N (v; V (st)σ2)
23: Apply Fisher matrix for the critic
24: end if
25: if a and v are disjoint then
26: Apply K-FAC to approximate Fisher matrix
for the critic
27: Fv = Ep(τ )[∇ log p(a,v|s)∇ log p(a,v|s)T ]
28: end if
29: end for
30: until T >Tmax
orient environments might be due to the fact that those
could be more dependant on the random initialization.
ACKTR does not seem to be an efﬁcient learner for this
task. See more details in Section A. It can be due to the
used hyperparameters, which were all the same in the
three different algorithms in order to compare them.
V. CONCLUSION AN

### 来源：`PhyAI-shenlan/38-人形机器人系统：理论与实践第五期/第3章 基于Lidar的人形机器人建图与定位/24 实践：宇树 G1 人形机器人激光雷达建图与定位.pdf`（sha `5dd9a4128472`）· 第2页

1编译&运⾏
下载Gazebo仿真环境robocup_g1后，按照robocup_g1中的readme进⾏编译和运⾏。
1.1加载室内场景
启动gazebo.launch后出现以下场景，说明启动成功：
⿏标缩放、转换、平移视⻆可以看到机器⼈：

### 来源：`PhyAI-shenlan/38-人形机器人系统：理论与实践第五期/第6章 基于RealSense的人形机器人感知系统/54.6 实践：基于YOLO11的足球、球门、球场标线检测和识别 (1).pdf`（sha `57e7d8f0f321`）· 第2页

• 图像采集：订阅⽔平相机和倾斜相机topic，按照距离或⻆度选择保存某些图像，筛选出包含⾜球、
标线、球⻔的图像。
• 图像标注：使⽤labelImg⼯具对采集的图像进⾏标注，并划分到训练和验证数据集中。
• 模型训练：使⽤⾃定义数据集对YOLO11模型进⾏训练和推理，在predict视频上进⾏验证。
代码运⾏（完成作业后，才能运⾏成功）
编译&运⾏
下载Gazebo仿真环境robocup_g1后，按照robocup_g1中的readme进⾏编译和运⾏。
加载球场场景
终端1：
cd robocup_g1
source devel/setup.bash
roslaunch unitree_guide gazebo.launch
终端2：
cd robocup_g1
source devel/setup.bash
./devel/lib/unitree_guide/junior_ctrl
采集数据
写脚步订阅RGB图像，根据距离或⻆度间隔，保存其中的⼀些图像。
数据标注
安装与启动
终端
1
2
3
1
2
3

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/PyRoboLearn.pdf`（sha `ad8c85efc009`）· 第12页

Appendix A: Comparison with other Environment Frameworks
A table summarizing parts of the different characteristics of current robot learning frameworks that
provide environments is depicted in Table 3. Note that MuJoCo [21] is not open-source, requires a
license, and depending on that last one might not be free. Also note that while the support for Python
2.7 will end in 2020, some simulators such as Gazebo-ROS and some libraries are still dependent
on Python 2.7.
Name OS Python Simulator Paradigm Robot Problem
Open-AI Gym [2] OSX, Linux 2.7, 3.5 MuJoCo RL 3D chars Manip./Loco.
Gym-Gazebo [3] Ubuntu 18.04 3 Gazebo+ROS RL <5 robots Manip./Nav.
DeepMind Control Suite [5] Ubuntu 14.04/16.04 2.7, 3.5 MuJoCo RL 3D chars Loco./Control
Roboschool [4] OSX, Ubuntu/Debian 3 Bullet RL 3D chars Loco./Control
Pybullet Gym [6, 7] OSX, Linux, Windows 2.7, 3.5 PyBullet RL 3d chars/Atlas Manip./Loco./Control
GibsonEnv [24] Ubuntu 3.5 Bullet PL/RL 3D chars/5 robots Perception/Nav.
Airsim [22] Linux, Windows 3.5+ Unreal Engine/Unity IL/RL AV Nav.
Carla [10] Ubuntu 16.04+, Windows 2.7, 3.5 Unreal Engine IL/RL AV Nav.
Surreal Robotics Suite [23] OSX, Linux 3.5, 3.7 MuJoCo IL/RL Baxter/Sawyer Manip.
S-RL Toolbox [25] N/S 3.5+ PyBullet RL/SRL Kuka/OmniRobot Manip./Nav.
PyRoboLearn Ubuntu 16.04/18.04 2.7, 3.5, 3.6 Agnostic (PyBullet) IL/RL 60+ Manip./Loco./Control
Table 3: Comparisons between different robot learning frameworks that provide environments. PL
stands for perception learning, SRL for s

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/ROS/Comparative Analysis Between Gazebo and V-REP Robotic Simulators.pdf`（sha `70b685cdfffc`）· 第1页

Comparative Analysis Between Gazebo and V-REP Robotic Simulators
Research · December 2014
DOI: 10.13140/RG.2.2.18282.36808
CITATIONS
10
READS
932
1 author:
Some of the authors of this publication are also working on these related projects:
DRONI –Robotic Airship with Innovative Conception View project
VISIOTEC View project
Lucas Nogueira
University of Campinas
8 PUBLICATIONS   13 CITATIONS
SEE PROFILE
All content following this page was uploaded by Lucas Nogueira on 12 March 2019.
The user has requested enhancement of the downloaded file.

