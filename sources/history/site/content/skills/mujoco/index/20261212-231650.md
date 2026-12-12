+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MuJoCo"
skill_id = "mujoco"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "MJCF 建模、接触精度、MJX 并行、DM Control/RoboSuite/robomimic/MetaWorld 基准"
math = false
source = "sources/content/skills/mujoco.md"
+++

# MuJoCo

> **等级**：基础 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`mujoco`

## 技能概述

MJCF 建模、接触精度、MJX 并行、DM Control/RoboSuite/robomimic/MetaWorld 基准

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250715-MuJoCo实战：强化学习与Sim2Real（视频+答疑） | MuJoCo实战：强化学习与Sim2Real（视频+答疑）.pdf | PDF |
| PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑） | 机器人遥操作技术与实践_第二章.pdf | PDF |
| PhyAI-shenlan/40-人形机器人运动控制 | 9实践1：宇树G1仿真环境（Isaac Sim_Lab_MuJoCo）搭建与基础功能验证.pdf | PDF |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| LLMs/LLMs | 45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 类ControlNet技术基础.md | MD |
| AI Basics/动手学强化学习 | control.pdf | PDF |
| AI Basics/动手学强化学习 | DeepMind Control Suite.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- MuJoCo实战：强化学习与Sim2Real（视频+答疑）
- 在近20年AI发展的路线上，我们正站在⼀个前所未有的转折点。
- 从早期的符号推理到深度学习的突破，再到如今⼤语⾔
- 模型的惊艳表现， AI 技术 的每⼀次⻜跃都在重新定义着⼈类与机器的关系。
- 想象⼀下这样的场景：⼀个机器⼈不仅能够理解你的语⾔指令，还能在复杂的现实环境中灵活移动，精确操作各种物
- 体，甚⾄在⾯对突发情况时做出智能决策。
- 这不再是科幻电影中的幻想，⽽是正在快速成为现实的技术⾰命。
- Optimus⼈形机器⼈到Boston Dynamics的Atlas，从OpenAI的机械⼿到Google的RT-X项⽬，全球顶尖的科技公司都在
- 具身智能的核⼼理念在于让AI系统不仅拥有"⼤脑"，更要拥有能够感知和改变物理世界的"身
- 这种AI不再局限于虚拟的数字空间，⽽是能够真正理解物理定律、掌握运动技能、适应复杂环境。
- 中进⾏精密装配，在医院⾥协助⼿术操作，在家庭中提供贴⼼服务，在危险环境中执⾏救援任务。
- ⼒是⾰命性的：它将彻底改变制造业、服务业、医疗健康、太空探索等⼏乎所有⾏业。
- 然⽽，要实现真正的具身智能，还⾯临着前所未有的技术挑战。
- 机器⼈需要在复杂的物理世界中学习和适应，这要求我
- 们不仅要掌握先进的具身算法，更要深⼊理解物理仿真、机器⼈控制、感知融合等多个技术领域。
- ⼼位置，有⼀个名字正在被越来越多的研究者和⼯程师所熟知：MuJoCo 。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_theories/DeepMind Control Suite.pdf`（sha `e8ffc82aeb7f`）· 第7页

Swimmer (2k+4, k−1, 4k+1): This procedurally generated k-link
planar swimmer is based on (Coulom, 2002) but using MuJoCo’s high-
Reynolds ﬂuid drag model. A reward of 1 is provided when the nose is
inside the target and decreases smoothly with distance like a Lorentzian.
The two instantiations provided in the benchmarking set are the 6-link
and 15-link swimmers.
Humanoid (54, 21, 67): A simpliﬁed humanoid with 21 joints, based
on the model in (Tassa et al., 2012). Three tasks: stand, walk and run
are diﬀerentiated by the desired horizontal speed of 0, 1 and 10m/s, re-
spectively. Observations are in an egocentric frame and many movement
styles are possible solutions e.g. running backwards or sideways. This
facilitates exploration of local optima.
Humanoid_CMU (124, 56, 137): A humanoid body with 56 joints,
adapted from (Merel et al., 2017) and based on the ASF model of sub-
ject #8 in the CMU Motion Capture Database. This domain has the
same stand, walk and run tasks as the simpler humanoid. We include
tools for parsing and playback of the CMU MoCap data, see below.
LQR (2n, m, 2n): n masses, of which m ≤ n are actuated, move on
linear joints which are connected serially. The reward is a quadratic in
the position and controls. Analytic transition and control-gain matrices
are extracted from MuJoCo and the optimal policy and value functions
are computed in lqr_solver.py using Riccati iterations. Since both
controls and reward are unbounded, LQR is not in the benchmarking set.


### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第2章 机器人建模：URDF与浮动基座动力学/6.2第2章 机器人建模：URDF与浮动基座动力学-电子书.pdf`（sha `f7ac716b4ef4`）· 第18页

动手学四足机器人 第 2 章 机器人建模：URDF 与浮动基座动力学
§2.6 URDF 与 MJCF 字段解析
前几节建立的所有数学量——M, C, g, Jc,i——都需要从机器人模型文件中读取参数构造而
成。本节把这些抽象量与具体的 URDF 字段对应起来，并对 xg 模型做批判性走查。
2.6.1 URDF 与 MJCF：两套描述同一对象
URDF（Unified Robot Description Format，ROS 生态原生）与 MJCF（MuJoCo XML）是两
种主流的机器人模型描述格式。二者本质相同——都是描述刚体的物理属性与关节的连接关系的
XML 文件——但语法不同。后续章节所用的 MJX 仅接受 MJCF 格式，故工程上常需将 URDF 通
过 mujoco.urdf2mjcf 工具转换。两种格式在动力学上等价，转换时不损失物理信息；差异
主要在字段命名与少数高级特性。本节以 URDF 为主轴讲解，并在表格中给出 MJCF 对应字段。
2.6.2 核心字段
URDF 中两类核心元素：<link>（刚体）与 <joint>（关节）。
<link> 的字段. 描述单个刚体的物理属性：
• <inertial>：质量 <mass value=...> 、质心 <origin xyz=...> 、惯量张量 <inertia
ixx ixy ixz iyy iyz izz>。直接进入 式 (2.12) 中 M 的构造。
• <visual>：仅供可视化，不影响动力学。
• <collision>：碰撞几何，决定接触检测——影响 fc 何时非零。
<joint> 的字段. 描述两个 link 间的连接关系：
• type：revolute（旋转关节，xg 全部为此类）/ prismatic（平动关节）/ floating（六
自由度浮动，用于 base）。
• <origin xyz rpy>：父子 link 间的固定变换 Tj 的常数部分——直接进入 式 (2.8) 的 FK 计
算。
• <axis xyz>：旋转轴（在父 link 系下）。
• <limit lower upper effort velocity>：关节限位与力矩/速度上界——进入 式 (1.2)
的硬约束。
• <dynamics damping friction>：黏滞阻尼 bi 与库仑摩擦 fc,i，作为额外项进入 式 (2.15)
右端：τjoint − bi ˙θi − fc,isgn( ˙θi)。
32

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_theories/DeepMind Control Suite.pdf`（sha `e8ffc82aeb7f`）· 第10页

The Physics class
The Physics class encapsulates MuJoCo’s most commonly used functionality.
Loading an MJCF model
The Physics.from_xml_string() method loads an MJCF model and returns a
Physics instance:
s i m p l e _ M J C F = """
< mujoco >
< worldbody >
< light name =" top " pos ="0 0 1.5"/ >
< geom name =" floor " type =" plane " size ="1 1 .1"/ >
< body name =" box " pos ="0 0 .3" >
< joint name =" up_down " type =" slide " axis ="0 0 1"/ >
< geom name =" box " type =" box " size =".2 .2 .2" rgba ="1 0 0 1"/ >
< geom name =" sphere " pos =".2 .2 .2" size =".1" rgba ="0 1 0 1"/ >
</ body >
</ worldbody >
</ mujoco >
"""
physics = mujoco . Physics . f r o m _ x m l _ s t r i n g ( s i m p l e _ M J C F )
Rendering
The Physics.render() method outputs a numpy array of pixel values.
pixels = physics . render ()
Optional arguments to render can be used to specify the resolution, camera ID
and whether to render RGB or depth images.
Physics.model and Physics.data
MuJoCo’s mjModel and mjData structs, describing static and dynamic simulation
parameters, can be accessed via the model and data properties of Physics. They
contain NumPy arrays that have direct, writeable views onto MuJoCo’s internal
memory. Because the memory is owned by MuJoCo an attempt to overwrite an
entire array will fail:
# This will fail :
physics . data . qpos = np . random . randn ( physics . model . nq )
# This will succeed :
physics . data . qpos [:] = np . random . randn ( physics . model . nq )
Setting the

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第2章 机器人建模：URDF与浮动基座动力学/9.1Project1：仿真环境搭建与动力学验证作业说明.pdf`（sha `ada324b02dcc`）· 第9页

MuJoCo提供了内置的编译⼯具，可以直接将URDF转换为MJCF。
本项⽬提供了⼀个转换演⽰脚本，可以直接运⾏：
代码块
cd project_1_freefall_verification
python convert_urdf_to_mjcf.py
运⾏后会在resources/xg/⽬录下⽣成xg_from_urdf.xml⽂件。
重要提⽰：
1. MuJoCo加载URDF时，要求mesh⽂件（STL）与URDF⽂件在同⼀⽬录下，所以urdf/⽬录中
包含了STL⽂件的副本
2. URDF默认是固定基座模型（nv=12），没有浮动基座的6个⾃由度。要模拟⾃由落体，需要在
MJCF中⼿动添加freejoint标签

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第6章 Sim-to-Real 迁移/44-1Project5：策略部署与摩擦补偿.pdf`（sha `b7b8fe4a6bb3`）· 第3页

3.1Python环境
代码块
conda create -n proj5 python=3.10 -y
conda activate proj5
cd project_5_Matrix_deploy/code
3.2验证安装
代码块
python -c "import mujoco; print(f'MuJoCo {mujoco.__version__}'); import numpy;
print('OK')"
3.3模型⽂件
XG机器⼈模型( assets/xg.xml + assets/meshes/ )已包含在本项⽬中。⽆需额外下载。
4项⽬⽂件结构
代码块
project_5_Matrix_deploy/
├── README.md                              ← 本⽂档
└── code/
    ├── requirements.txt                   ← Python 依赖（mujoco, numpy,
scipy, matplotlib）
    ├── scripts/
    │   └── run_all.sh                     ← ⼀键运⾏完整流⽔线
    ├── assets/
    │   ├── xg.xml                         ← XG 机器⼈ MJCF 模型
    │   └── meshes/                        ← 17 个 STL ⽹格⽂件
    ├── results/                           ← 实验输出⽬录（⾃动⽣成）
    │   ├── metrics_summary.json
    │   ├── logs_config_{A,B,C}.npz
    │   ├── sysid_params.json
    │   └── figures/
    └── src/
        ├── deploy.py                      ← 【核⼼】主实验脚本（A/B/C 三配置运
⾏ + 指标计算）
        ├── friction_model.py              ← 【核⼼】摩擦模型 + 前馈补偿器实现
1
2
3
4
1
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17

