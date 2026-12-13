+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLN"
skill_id = "vln"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 12
description = "视觉语言导航：指令-路径对齐、R2R/REVERIE、地图记忆与前瞻探索。"
math = false
+++

# VLN

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vln`

## 技能概述

VLN（Vision-Language Navigation）要求智能体根据自然语言指令在未知环境中导航，例如"走到厨房门口的桌子旁"。它连接语言 grounding、视觉感知、空间记忆和动作规划：模型既要理解指令中的物体/方向/顺序，又要把这些语义对齐到当前观察和可走路径。R2R、REVERIE 等基准分别强调路径跟随与远程目标定位。

主线：**语言指令解析 → 视觉观察编码 → 指令-路径对齐 → 地图记忆 → 前瞻探索与执行**。

```mermaid
flowchart TD
    A[语言指令] --> B[指令编码与子目标拆分]
    C[RGB/深度观察] --> D[视觉/空间特征]
    B --> E[跨模态对齐]
    D --> E
    E --> F[地图记忆/拓扑图]
    F --> G[候选方向评分]
    G --> H[前瞻模拟/探索]
    H --> I[动作执行]
    I --> C
```

## 核心机制

### 1. 任务形态

- R2R：按详细路径指令走到目标视点。
- REVERIE：从高层目标描述找到远处物体。
- VLN-CE：连续环境中导航，动作更接近真实机器人。
- Room-to-Room / ObjectNav：目标粒度不同。

### 2. 指令-路径对齐

模型需要把语言片段对齐到时间步或视点：
- "左转后经过第二个门"对应路径阶段。
- 方向词需要转换到当前朝向坐标系。
- 物体名词需要 grounding 到观察或地图节点。

常用监督包括路径-指令匹配损失、进度预测和对比学习。

### 3. 地图记忆

- 拓扑图：节点是视点，边是可走连接。
- 语义地图：节点带物体/房间标签。
- 度量地图：带真实几何坐标。
- 记忆更新： visited、已探索、目标候选概率。

### 4. 前瞻探索

在没有明确目标位置时，需要评估候选方向的未来收益：
- 看一步/多步后的观察。
- 估计目标出现概率。
- 平衡探索新区域与回到语言提示区域。
- 避免循环和重复访问。

## 代码骨架

```python
def vln_step(obs, instruction, memory, encoder, planner):
    lang = encoder.encode_instruction(instruction)
    vis = encoder.encode_observation(obs)
    memory.update(vis, pose=obs.pose)

    candidates = memory.neighbor_nodes(obs.current_node)
    scores = [planner.score(node, lang, memory) for node in candidates]
    target = candidates[int(np.argmax(scores))]

    if memory.visited_loop(target):
        target = planner.explore_unvisited(memory)
    return target.action
```

工程要点：
- 指令和动作坐标系必须统一。
- 低层避障与高层导航决策要分层。
- 断线/回环是常见失败，需显式惩罚重复访问。
- 从仿真到真机要处理视觉差异和定位误差。

## 对比表

| 方法 | 记忆 | 优点 | 局限 |
|---|---|---|---|
| 序列决策 | 隐式 | 简单 | 易忘历史 |
| 拓扑图 VLN | 显式节点 | 可解释 | 依赖视点图 |
| 语义地图 | 物体/房间 | 适合高层指令 | 构建误差 |
| 端到端多模态 | 隐式/混合 | 表达强 | 数据需求高 |

## 面试追问链

- **Q：VLN 与普通导航的区别？** → VLN 必须把语言语义与空间路径对齐，不只是找最短路径。
- **Q：R2R 和 REVERIE 有什么不同？** → R2R 指令更细、路径明确；REVERIE 目标更抽象、需要远程物体定位。
- **Q：为什么需要地图记忆？** → 指令常引用过去/远处信息，单帧观察不足。
- **Q：前瞻探索如何避免循环？** → 维护 visited 状态并对重复节点惩罚。
- **Q：方向词如何落地？** → 必须转换到当前 agent 朝向坐标系。
- **Q：VLN 到真机的最大差距？** → 视觉分布、定位误差和连续动作控制。

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-fbf532f5 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · VLN基础介绍

视觉语言导航
第一章、基础介绍
主  讲:Conner QIU
公众号:具身智能之心

主要内容
1 主讲人介绍
2 VLN为什么重要?
3 VLN任务有什么特点?
4 VLN算法的范式是什么?

主讲人介绍01

自我介绍 www.zdjszx.com
具身智能之心
Conner QIU:
• 本科就读于中山大学
• 硕士与博士就读于香港科技大学(广州)
• 主要研究方向:具身智能中的导航问题,移动抓取
• 机器人创始公司合伙人
• 其他领域:中国注册会计师,持有中国法律职业资格证,

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

VLN为什么重要?02

具身智能背景下的VLN www.zdjszx.com
具身智能之心
具身智能
抓取 - VLA
移动 - VLN
移动抓取 –
Mobile
Manipulation
• 抓取解决机器人“手”相关的问题,移动解决机器人“脚”相关的问题。
• 抓取和移动面临着相似的挑战,长时序的推理问题,陌生环境的泛化性,视觉语言对齐...
• 移动抓取问题结合了抓取与移动,目前已有的探索较少,会是下一阶段的热点。
视觉语言导航(VLN)就是为了研究机器人基于人类指令的移动问题

视觉语言导航与传统导航问题的区别 www.zdjszx.com
具身智能之心
属性 传统导航 视觉语言导航
地图形式 预建图/SLAM建图 无图端到端模型/语义图
环境类型 已知和结构化环境 未见和动态环境
目标定义 静态目标点 语言描述的动态目标
任务复杂性 不涉及多模态信息融合 结合视觉、语言和动作推理
适用场景 自动驾驶、室外导航 服务机器人、室内任务
• 传统导航着重从空间信息上解决问题,
• 依据深度、雷达、里程计信息建立地图,形成机器人对环境的几何理解
• 对于目标的描述是空间中的点坐标
• 视觉语言导航关注语义信息上的问题:
• 直接采用无图的端到端模型或者构建语义拓扑图作为机器人对环境的语义理解
• 目标是通过语言来描述的,强调视觉和语言信息的交互

视觉语言导航的业界现状 www.zdjszx.com
具身智能之心
物流配送
仓内配送
终端配送
服务机器人
医疗系统
餐饮系统
家庭机器人
VLN应用场景

VLN任务有什么特点?03

这门课程讨论的VLN www.zdjszx.com
具身智能之心
任务定义:
给定一个描述目标或路径的语言指令,机器人在一个陌生的环境里,根据环境中的视觉信息导航到目
的位置。
核心拆解:
• V:视觉信息的格式可以为单目视觉照片或者360度照片
• L:语言指令可以描述一条路径或者一个目标,语言指令可以精细或者简洁(模糊)
• N:机器人无法预先得知环境的空间或语义信息,它需要探索环境以获得对环境的理解

怎么开展VLN研究? www.zdjszx.com
具身智能之心
研究的两个阶段:
• 训练,主要考虑数据来源,监督信号的获取。
• 离线数据集
• 仿真环境
• 测试,考虑评测标准,如果在对比不同方法的效果。
• 实机测试: 解决Sim-to-real Gap,需要复现对比的方法,难以建立统一评测标准
• 仿真环境评测:统一评测标准,轻松对比不同方法,方法迁移到实机的效果难以保证。
仿真? 实机?

VLN最初在仿真中开展研究 www.zdjszx.com
具身智能之心
导航任务三个要素:
1. 场景
1. 室内/室外
2. 3D场景数据集,与模拟器需要互相匹配
2. 任务
1. 目标描述:如何描述任务? 例子:“帮我找一个玻璃杯”
2. 初始状态:如何采样出合理的初始状态?
3. 成功状态:如何判定成功与失败? 如何评价机器人的表现?
3. 机器人 Agent
1. 构型:四足,人形,轮式
2. 动作空间:离散/连续,轨迹控制/速度方向
3. 传感器:RGB,Depth,Lidar

3D场景数据集
VLN的场景 – 聚焦室内场景 www.zdjszx.com
具身智能之心
MP3D
Habitat
Issac Gym
模拟器

VLN的任务 – 以R2R为例 www.zdjszx.com
具身智能之心
任务描述:一段描述路径的文字,限定了途径点,以及结束的位置。
起始条件: 机器人预先不知道环境的任何信息,从描述的起点出发。
成功条件:机器人到目标点,做出结束动作,即为成功。
导航任务有各种不同的Benchmark,第二章将会进行详细介绍。

VLN的Agent – 以R2R为例 www.zdjszx.com
具身智能之心
构型:虚拟的Agent
观测空间:360°RGB 图像,深度图像
动作空间:前进,左转,右转,停止
Agent在空间里遵循预定义的拓扑图运动

用人类的视角来完成一次VLN任务 www.zdjszx.com
具身智能之心

VLN的任务特点 www.zdjszx.com
具身智能之心
• 视觉的理解、语言的理解、视觉与语言的匹配
(对于人类来说,非常简单)
• 记忆历史信息,走过了哪些地方
• 预测动作的结果,预测未来信息
• 执行正确的导航动作
• 编码视觉信息,构建环境的表征
• 编码语言信息,与视觉信息交互
• 训练场景,训练数据的有限性
• 泛化到新的场景
VLN的任务性质 VLN的挑战

算法如何学习? www.zdjszx.com
具身智能之心
模仿学习 强化学习
• 需要示范数据:最短路径,人类标注
• 监督信号:是否和示范路径一致
• 训练速度快
• 存在错误的累积风险
• 通过与环境的交互来学习,获取奖励
• 监督信号:奖励的最大化。 巴普洛夫的狗
• 数据效率低
• 可以学习自我纠正

VLN算法的范式是什么?04

VLN算法的范式 www.zdjszx.com
具身智能之心
目前VLN算法的根本驱动来自于应对数据的匮乏
VLN 是一个 多模态的时序决策问题
?
• 理解这个范式,你会发现VLN各种论文的算法,创新点,都在这个框架之下
• 课程的内容也依据这个框架进行展开
• 解决看过很多论文,却依然无法形成系统性认知的痛点
• 再阅读新论文时,可以迅速对其进行归类
• 帮助你认识到领域内未解决的问题,构建自己的创新点

课程希望达到的效果 www.zdjszx.com
具身智能之心
• 传授思维框架,不仅仅是零碎的算法知识
• 对领域形成系统性认知,看清领域如何而来,将向哪里发展
• 理论与实践结合,Make your hands dirty

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-17cf72ed -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · 基准介绍和仿真

VLN Tutorial
Chapter2 Benchmarks and
Simulators
Conner QIU

Content
1 R2R Introduction
2 Simulators
3 Benchmarks
4 Practice

R2R Introduction01

R2R benchmark www.zdjszx.com
具身智能之心
• R2R is based on the MP3D scene dataset,
• It uses the MP3D simulator,
• The navigation space is a pre-defined graph.
• It provides annotated instructions and path
A navigation benchmark = scene dataset + simulator + task dataset

Scene Dataset www.zdjszx.com
具身智能之心
Type of scene datasets
• Scan and then reconstruction: MP3D, HM3D
• Synthetic scene datasets: HSSD, ProcTHOR
Visualization:
ProcTHOR
Links:
MP3D: https://niessner.github.io/Matterport/
HM3D: https://aihabitat.org/datasets/hm3d/
HSSD: https://3dlg-hcvc.github.io/hssd/
ProcTHOR: https://procthor.allenai.org/
HSSDHM3DMP3D
Think:Pros and cons of reconstruction and
synthetic datasets?

MP3D – The one R2R uses www.zdjszx.com
具身智能之心
Information contatined:
• panoramic views – 360 degree view
• 12 * 3 RBG-D images
• RGB-D images
• Does not contain category label

MP3D Simulator www.zdjszx.com
具身智能之心
Core Features:
•Discretize scenes into a topological graph.
•Agent navigates only through graph nodes.
Simulation Observation Space:
•12 RGB-D images (30° FOV each).
•Current position in space.
•Nearby navigable points (sorted by angle relative to current orientation).
• First point: current position.
Simulation Action Space:
•Select a nearby navigable point (can stay at current point).
•Choose target rotation angle.
Model Action Space:
•Low level action: Move forward, turn left, turn right, look up, look down, stop.
•Navigable point / direction
VLN task require the agent to make STOP action in the  goal position

R2R benchmark www.zdjszx.com
具身智能之心
Task Execution Process:
• Initialization:
• Receive a language instruction L of length T
x
̄
= ⟨x1, x2, ... , xL⟩
• Start at initial position
s0 = ⟨v0, ψ0, θ0⟩ (3D position: xyz, rotation, elevation)
• First Action:
• Capture an RGB image s0 and generate the first action a0.
• Action Execution:
• Each action a_t moves the agent to a new position:
st+1 = ⟨vt+1, ψt+1, θt+1⟩
• Obtain new observation s_(t+1).
• Action Sequence:
• Execute a series of actions:
⟨s0, a0, s1, a1, ... , sT, aT⟩
• Success Condition:
• Perform "Stop" action within 3m of the target point.

R2R 案例 www.zdjszx.com
具身智能之心
穿过泳池并使用双层玻璃门进入室内。
经过带椅子的大桌子,然后左转,在有
葡萄图案的酒瓶旁边等待。直走穿过房
间,从左侧的门出去。继续经过大桌子,
然后左转。沿着走廊走,当你到达两个
入口时停下,一个在你面前,一个在你
的右边。酒吧区在你的左边。通过双层
门进入房子,直走穿过餐厅,左转进入
酒吧,并停在地面上的圆圈处。
站在家庭照片前,向左转,直走穿过
浴室,经过浴缸和镜子。穿过门口,
当浴室门在你的右边,而衣橱门在你
的左边时停下。行走时,让家庭照片
保持在你的右侧。继续直走进入浴室。
走过浴缸。停在浴室和厕所门之间的
走廊上。直走经过浴缸,停在衣橱在
左边、厕所在右边的位置。

R2R Dataset www.zdjszx.com
具身智能之心
Where Do Language Instructions Come From?
1.Instruction Collection:
1. A path is predefined, and humans describe it in detail.
2. In R2R, paths are relatively short, with detailed descriptions.
2.Dataset Statistics:
1. Total of 21,567 language instructions collected.
2. Average instruction length: 29 words.
3. Multiple language instructions may describe the same path.
R2R Dataset Format:
1. Each episode is a pair:
⟨Instruction, Image and Action Sequence⟩.
2. Training can be performed offline.

Simulators02

Summary of simulators www.zdjszx.com
具身智能之心

Habitat www.zdjszx.com
具身智能之心
1.What is Habitat?
1. A simulation platform for training embodied AI agents.
2. Designed for tasks like navigation, interaction, and scene understanding.
3. Supports both real-world and synthetic 3D environments.
2.Key Features of Habitat:
1. High-performance rendering: Fast and scalable simulations.
2. Support for multiple datasets:
1. Real-world: Matterport3D (MP3D), HM3D.
2. Synthetic: ProcTHOR, HSSD.
3. Sensor simulation: RGB, depth, semantic segmentation, etc.
4. Task support: Object Navigation, VLN, Mobile Manipulation
5. Supports Continuous Navigation Space
3.Core Components of Habitat:
1. Habitat Simulator: The engine for simulating environments and agents.
2. Habitat API: Tools for defining tasks, agents, and sensors.
3. Habitat Lab: A library for training and evaluating agents.

AI-THOR www.zdjszx.com
具身智能之心
1. What is AI-THOR
• Another embodied AI  simulation platform in interactive 3D environments.
• Built on the Unity engine, providing high-quality visuals and physics.
• Quite like Habitat in terms of task
• The related community is operated by Allenai
2. ProcTHOR
• A large scale procedurally synthetic scene dataset

Isaac Lab www.zdjszx.com
具身智能之心
1. What is Isaac Lab/Gym/Sim?
• A suite of tools developed by NVIDIA for robotics simulation and reinforcement learning (RL).
• Built on the NVIDIA Omniverse platform, leveraging high-performance GPU acceleration.
• Designed to train and evaluate robotic agents in realistic, physics-based environments.
2. Key Components
A. Isaac Sim: A high-fidelity robotics simulator for creating and testing robotic systems.
B. Isaac Gym: A reinforcement learning framework for training robotic agents. #Not longer supported
C. Isaac Lab: Built on Isaac Sim, A lightweight, task-focused simulation environment for robotics research.
3. Why Use Isaac Lab/Gym/Sim?
• High Performance: GPU-accelerated simulations for faster training.
• Realism: High-fidelity physics and rendering for accurate robotic training.
• Scalability: Run thousands of environments in parallel for efficient RL.
• Integration: Seamless integration with ROS, Omniverse, and machine learning frameworks.

Comparison Different Simulators www.zdjszx.com
具身智能之心
•AI-THOR: Focused on interactive tasks in fixed environments; less scalable.
•Habitat: Optimized for navigation and exploration; lacks high-fidelity physics.
•Isaac Suite: Combines high-fidelity physics, scalability, and GPU acceleration, making it
ideal for robotics research

Benchmarks03

Structure of VLN benchmark www.zdjszx.com
具身智能之心

Overview of Benchmarks www.zdjszx.com
具身智能之心

Timeline of Benchmarks www.zdjszx.com
具身智能之心

Summary of Benchmarks www.zdjszx.com
具身智能之心

R*R Serious www.zdjszx.com
具身智能之心
1. R4R (Room-for-Room)
•Goal: Makes R2R paths longer and harder.
•How: Combine R2R paths into 3× longer routes.
•Why: Tests if agents can follow twisting paths without mistakes.
2. RxR (Room-across-Room)
•Goal: Add 3 languages (English, Hindi, Telugu) to R2R.
•How: 126,000 instructions with step-by-step human examples.
•Why: Helps agents understand different languages and details.
4. Landmark-RxR
•Goal: Add landmarks (e.g., sofa, table) to RxR.
•How: Instructions include landmarks to guide agents.
•Why: Helps agents find places faster using objects.

VLN CE www.zdjszx.com
具身智能之心
What is VLN-CE?
• Goal: Train AI agents to follow language instructions in realistic 3D environments (like homes) using free
movement, not fixed paths.
• Key Idea: Remove "cheats" like pre-made maps or teleportation to mimic real-world robot challenges.
Key Features of VLN-CE:
1.No Fixed Paths:
1. Agents move step-by-step (e.g., "turn left 15°," "move forward 0.25m").
2. No teleporting between pre-defined points.
2.Longer & Harder Paths:
1. Average path: 55 actions (vs. 4-6 steps in older benchmarks like R2R).
2. Paths are 3x longer and more complex.
3.Dataset:
1. Built from R2R data but adjusted for continuous movement.
2. Includes 4,475 paths with human-written instructions.
Why VLN-CE Matters:
• Real Robots: Prepares AI for real-world tasks (no shortcuts like fixed maps).
• Harder Tests: Forces agents to actually navigate (not just follow a map).

REVERIE www.zdjszx.com
具身智能之心
What is REVERIE?
• Goal: Train AI agents to find and point to objects in 3D homes using high-level language
instructions (e.g., “Bring me the cushion near the sofa”).
Key Features
1.Two Tasks in One:
1. Navigate to the target room.
2. Identify the correct object using a bounding box.
2.Real-World Complexity:
1. Objects are not visible at the start.
2. Instructions are short and practical (no step-by-step directions).
3.Dataset:
1. 21,702 instructions in 86 real 3D homes.
2. 4,140 objects (489 categories like chairs, lamps, etc.).
3. Split into train, validation (seen/unseen), and hidden test.
Success Rules
• Correct Object: Select the right bounding box.
• Within 3 Meters: Agent must be near the target.
• One Guess Only: Agent can’t try multiple times.

REVERIE www.zdjszx.com
具身智能之心
Evaluation Metrics
1.Remote Grounding Success (RGS):
1. Main metric: % of tasks where the agent finds and correctly IDs the object.
2.Navigation Metrics:
1. Success Rate (SR): % of tasks reaching the goal.
2. SPL: Success weighted by path efficiency.
3. Path Length (PL): Average distance traveled.
Why REVERIE is Hard
• No Step-by-Step Help: Instructions are vague (e.g., “Find the lamp near the bed”).
• Realistic: Mimics how humans ask robots for help.
• Unseen Homes: Tested in new environments to check if agents generalize.
Difference from Other Benchmarks
• R2R/VLN: Focus on detailed navigation instructions.
• REVERIE: Combines navigation + object finding with high-level commands.

Other Becnmarks www.zdjszx.com
具身智能之心
•TOUCHDOWN:
• Navigation task in city streets using real images from New York City.
• TOUCHDOWN happens outdoors, making it more complex due to varied visuals.
•SOON:
• Agents must find a target object in a house using only a description, with no given route.
• SOON requires agents to plan their own routes and explore.
•VNLA:
• Agents navigate indoor environments to find objects, getting instructions along the way.
• VNLA provides ongoing guidance during navigation.
•CVDN:
• Agents use past conversations with a human guide to navigate to a goal.
• CVDN involves dialogues over multiple turns to assist navigation.
•RoomNav:
• Agents are told to go to a type of room, like "Go to the kitchen," and must find it.
• RoomNav requires understanding room types without guided paths.

Other Becnmarks www.zdjszx.com
具身智能之心
•Just Ask:
• Agents can ask questions to a human guide when they are unsure.
•Talk the Walk:
• A task where a tourist and a guide talk to navigate a virtual city and reach a destination.
• it uses dialogues between two agents and takes place in outdoor city environments.
•EQA:
• Agents explore environments to find answers to questions.
• EQA emphasizes exploration and reasoning to answer questions.
•LANI:
• Agents follow instructions to reach goals in simple, synthetic environments.
• LANI focuses on mapping instructions to actions in simpler places.
•HANNA:
• Agents receive simple commands like "find an object" and navigate to locate it.
• HANNA emphasizes agents deciding their own paths with minimal instructions.

Future Direction www.zdjszx.com
具身智能之心
• Unified and Realistic Tasks and Platforms
• Add manipulation
• Dynamic Environment.
• Indoors to Outdoors.

Summary www.zdjszx.com
World in Which Navigation Occurs:
• Domain (Indoors or Outdoors): inside buildings or outside.
• Environment: Dataset
Type of Human Interaction Involved:
• Turns: Whether interaction is once or multiple exchanges.
• Format of Communication: freeform dialogue, set dialogue patterns, or multiple
instructions.
• Language Granularity: Level of detail in instructions—specific actions or overall
goals.
Action Space and Tasks Assigned to the VLN Agent:
• Agent Types: The kind of agent—household robot, self-driving
car, or drone.
• Action Space: How the agent can move—along predefined paths
(graph-based), with limited moves (discrete), or freely
(continuous).
• Additional Tasks: Other tasks like manipulating objects or
detecting items.
Methods of Dataset Collection:
• Text Collection: How instructions are gathered—written by
humans or generated from templates.
• Route Demonstrations: How navigation paths are obtained—
from human demonstrations or algorithmic planning.

Practice04

ALFRED www.zdjszx.com
具身智能之心

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-14f06994 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · 1_概述

VLN Tutorial
Chapter3.1 Overview of VLN
methods
ConnerQIU

Content
1VLN Paradigm
2
Methodology3
ReinforcementLearning

VLN Paradigm 01

VLNParadigm -Motivation www.zdjszx.com
具身智能之心
Why we need to have a frameworkinmind when learning an area:
1.Tocompressdifferentpaperina unified framework
2.To quickly understand new methods
3.Todiscovermethodsthathas not been addressed
Notes:
This framework serve as coordinate system for your learning.
Do go back to check this chapter from time to time!

VLNParadigm –Callback www.zdjszx.com
具身智能之心
Task Definition:
Given a language instruction that describes a target or a path, the robot navigates to the desired location in an
unfamiliar environment using visual information from that environment.
Breakdown:
•V: The format of visual information can be either monocular images or 360-degree images.
•L: The language instruction can describe either a path or a target, and it may be detailed or concise (vague).
•N: the environment is new to the agent; it needs to explorethe environment to gain an understanding of it.
Input:
Visual + Language + Odometry(conditional)
Output:
Navigation Direction

VLNParadigm –modelstructure www.zdjszx.com
具身智能之心
view!⋯view"⋯view#
step!
⋮
step$%!
[cls]Turn right and head towards the
kitchen. Then turn left, pass a table and
enter the hallway. Walk down the hallway
and turn into the entry way to right without
doors. Stop in front of the toilet[sep]
Observation History Instruction Multimodal scene representation
Visual Encoder Environment Processing Language Encoder Action Policy
Visual loss
o$
Auxillary Loss Language Loss Policy Loss
Visual representation Scene Representation Language Representation Action
a$
World Model Human Model Agent Model

VLNParadigm –Algorithm www.zdjszx.com
具身智能之心
•Behavior cloning(imitation learning)
•Teacher-forcing: Offline demonstrator
•Student-forcing: Interactive demonstrator
•Reinforcement Learning

VLN Paradigm –Behavior Cloning www.zdjszx.com
具身智能之心
o&
o!
o’
o(
o( )
o*
g
o
a
g
o*
‘
)
a!
a’ a(
a* a,
a! )
a’ )
a( )
a* )
a, )
o&
o!
o’
o(
o*
g
a!
a’ a( a* a,
Groud TruthTeacher Forcing
•Teacher Forcing is trained on the collected offline dataset
•The algorithm focus on single-step action prediction
•In each step, the agent’s goal is to predict the action that is close the ground truth action
•You can treat it like supervised learning in image classification
Limitation
•No matter what action is taken in previous step, we start from the ground truth trajactory
•The agent did not learn how to correct itself from errors
•The agent only see a limited space in the environment during training
Teacher Forcing

VLN Paradigm –Behavior Cloning www.zdjszx.com
具身智能之心
o&
o!
o’
o(
o*
g
a!
a’ a( a* a,
Groud TruthStudent Forcing
•It is designed to address the limitation of Teacher Forcing
•If the agent make a wrong action, in the next step, it continuesfrom the state after the wrong action
•The problem is how does the ground truth action comes from?
•Inside the simulator, we recompute the shortest path to the goal
•A popular setting is that the model is first pretrainedusing teacher forcing and then fintuned with student
forcing
Student Forcing
o&
o!
o’
o(
o( )
o*
g
o
a
g
o*
‘
)
a!
a’ a(
a* a,
a! )
a’ )
a( )
a* ) a, )
a( a*

VLN Paradigm –Behavior Cloning www.zdjszx.com
具身智能之心
o&
o!
o’
o(
o( )
o*
g
o
a
g
o*
‘
)
a!
a’ a(
a* a,
a! )
a’ )
a( )
a* )
a, )
o&
o!
o’
o(
o( )
o*
g
o
a
g
o*
‘
)
a!
a’ a(
a* a,
a! )
a’ )
a( )
a* ) a, )
a( a*
o&
o!
o’
o(
o*
g
o
a
g
a!
a’ a(
a* a,
Groud Truth
Teacher Forcing
Student Forcing

VLN Paradigm –Reinforcement learning www.zdjszx.com
具身智能之心
o&
o!
o’
o(
o*
g
o
a
g
a!
a’ a(
a* a,
Shortest Path
Reinforcement Learningo&
o! ) o( ) g
o
a
g
o*
‘
)
a! ) a’ )
a( )
a* )
a, )
o’ ) o,
‘
)
r!
r’ r’
r(
r*
a, )
r,
•In RL, there is no ‘ground truth actions’
•In each step, the agent will get a reward from the environment –a feedback
•The agent randomly explore the environment, learn to maximize the reward

Reinforcement learning02

What is Reinforcement Learning (RL) www.zdjszx.com
具身智能之心
•RL is about how an agentlearn a policythrough interactionwith the environmentby maximizingthe rewards
•Supervised Learning is about learning a modelthrough labeled data by minimizingthe loss function.

Comparison between RL and Supervised Learning www.zdjszx.com
具身智能之心
[1].https://datawhalechina.github.io/easy-rl/#/
•In RL, the supervised signal comes from the reward
•It is a sequential descision problem, current action will influence future

Elements in RL www.zdjszx.com
具身智能之心
[1].Shusen Wang -YouTube

Elements in RL www.zdjszx.com
具身智能之心
[1].https://datawhalechina.github.io/easy-rl/#/

Elements in RL www.zdjszx.com
具身智能之心

Elements in RL www.zdjszx.com
具身智能之心

Elements in RL www.zdjszx.com
具身智能之心
[1].https://datawhalechina.github.io/easy-rl/#/
•Environment Ε:
•The external system the agent interacts with,
defining rules and dynamics.
•Provides feedback (rewards, new states) based on
the agent’s actions.
•Policy π:
•The agent’s strategy to choose actions based on
states or observations.
•Can be deterministic or stochastic; optimized to
maximize cumulative rewards.
Episodes:
•A sequence of interactions from initial state to terminal state.
•State st:
•A complete description of the environment at a given
time.
•Observation ot:
•A partial or incomplete view of the state.
•Used as input to the policy in partially observable
environments.
•Action at:
•A decision made by the agent that influences the
environment.
•Can be discrete or continuous, depending on the
environment.
•Reward rt:
•A scalar feedback signal indicating the immediate value
of an action.
•The agent’s goal is to maximize cumulative rewards
over time.
(s$,o$,a$,r$)

Methodology03

How we introduce methods www.zdjszx.com
具身智能之心
1. Understand inference process(the model):
• What is the input and output?
• How is the intermediate information processed?
• Which parts are neural networks?
2. Understand training data:
• What is the dataset structure?
• What kind of distribution does the model essentially learn?
3. Understand the training paradigm (the algorithm):
• Is it supervised, self-supervised, or reinforcement learning?
• Is it a single-stage or multi-stage process?
• Which network is trainable?
• How is the supervision signal obtained (what is the loss function)?

Understand papers from its contribution www.zdjszx.com
具身智能之心
1. Motivation:
• What problem does the paper address?
• What was its initial insight?
2. Method:
• What solution does it propose?
• How does this solution differ from previous methods?
3. Experiment:
• Which evaluation benchmarks were used for testing?
• Which methods were compared?
• What were the results of the comparisons?

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-70e99375 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · 2_端到端基础方法

VLN Tutorial
Chapter3.2
End-to-End MethodsinVLN
ConnerQIU

Content 1Seq2Seq
2RCM
3 AuxRN

Seq2Seq01

Seq2Seq www.zdjszx.com
具身智能之心
CVPR 2017

Seq2Seq–Inputandoutput www.zdjszx.com
具身智能之心
Model Input:
•Language Instruction: "Head upstairs and walk past the piano"
•Panoramic Observation: 12 RGB images in current location from different angles
•Previous Action
Model Output:
•Probability Distribution over 6 discrete actions: Move Forward, Turn Left, Turn Right,
Look Up, Look Down, Stop
•Similar to a classification problem
For following method, some have 36 images in one observation, and the action space is the nearby navigable points

Seq2Seq –Model Structure www.zdjszx.com
具身智能之心
LSTM
Head
upstairs and
walk past
the piano
!h
⋯
⋮
ResNet
-152
a!"# EncoderEmbed ding
o!
LSTM
Attention
Decoder a!
h! $
⨂
ResNet-152 is pretrained on ImageNet
Very hard to train from scratch.
⨂
q!
Global alignment
function
Global alignment function: https://courses.grainger.illinois.edu/cs546/sp2018/Slides/Mar15_Luong.pdf#page=5.00

Seq2Seq –Training algorithm www.zdjszx.com
具身智能之心
•Teacher-Forcing
•Student-Forcing
Refer to Chapter 3.1: Overview

Seq2Seq –Experiment Results www.zdjszx.com
具身智能之心
•Val Seen: Training scene + New instructions
•Val Unseen: Validation scene + New instructions
•Test Unseen: Test scene + New instructions
In the implementation, we first compute the
navigation error and then select episodes with
a navigation error < 3m as successful.

Seq2Seq –Experiment Results www.zdjszx.com
具身智能之心
•The loss in the validation set increases during the late stage of training.
•The performance gap between Val-Seen and Val-Unseen is large.

Seq2Seq –Limitations www.zdjszx.com
具身智能之心
•The language dataset compares to human language complexity is small
•Generalization to unseen environments is limited
•?
•?

RCM02

RCM www.zdjszx.com
具身智能之心

RCM-Motivation www.zdjszx.com
具身智能之心
1.Reasoningover visual images and natural language instructions
2.ill-posed feedback
3.Generalization problem
Findawaytomeasuretheconsistencybetween
pathandinstructions

RCM–OverallFramework www.zdjszx.com
具身智能之心

RCM–Reward www.zdjszx.com
具身智能之心
Reward=Intrinsicreward+Extrinsicreward
ExtrinsicReward:
•Changeofrelativenavigationdistancetogoal
•SuccessReward
∗D!"#$%!s!isthedistancebetweens!ands!"#$%!

RCM–Reward www.zdjszx.com
具身智能之心
Reward=Intrinsicreward+Extrinsicreward
IntrinsicReward:
•DefineamatchingCriticV&
•V&reconstructing the language instruction X given the trajectory
•Therewardisthenormalizedprobabilityofgenerating each word of the instruction
*trajectory:
*instruction:χ
Intrinsicreward:
Thematching critic V&is pre-trained with human demonstrationsviasupervisedlearning

RCM–PolicyNetwork www.zdjszx.com
具身智能之心
*u!is the embedding that represents the k-thnavigable direction
u!= CNN feature vector + 4-dimensional orientation feature
The action space is the nearby navigable
points, choose current points means stop.

RCM–Experiment www.zdjszx.com
具身智能之心
Comparison on the R2R test set

AuxRN03

AuxRN www.zdjszx.com
具身智能之心

Auxiliary Tasks www.zdjszx.com
具身智能之心
•Secondary tasks used during training.
•Help improve the primary task's performance.
•Add extra lossto guide learning.
•Improve representation learningor act as regularization.
•Examples:
•Predict edges to assist image classification.
•Predict POS tags to improve sentiment analysis.

Key Points on Designing Auxiliary Tasks www.zdjszx.com
具身智能之心
•Not the main goal, but supports it.
•Must be relevantto the primary task.
•Helps the model generalize better.
•Decide which part is the loss imposed.
•Balance weights of losses carefully.
•Design tasks that encourage useful features

Four deep insights about VLN tasks www.zdjszx.com
具身智能之心
•Past actions affect the actions to be taken in the future.
•The agent is not able to explicitly align the trajectory with the instruction –-Trajectory Retelling Task
---Cross-modal Matching Task
•The agent is not able to accurately assess the progress it has made.   ---Progress Estimation Task
•The action space of the agent is implicitly limited since only neighbor
•nodes in the navigation graph are reachable. ---Angle Prediction Task

Four Auxiliary Task www.zdjszx.com
具身智能之心
•Trajectory Retelling Task: Recover language instruction from current trajectory
•Supervised Signal: Original instruction
•Cross-modal Matching Task: predict whether or not the trajectory matches the instruction
•Supervised Signal: Distinguish whether the feature has been shuffled or not
•Progress Estimation Task:  Predict a soft label of current step percentage.
•Supervised Signal: soft label {! ’,1−! ’,}, t is current step, T is total step
•Action Prediction Task: predict the orientation that the agent will turn to
•Supervised Signal: The ground truth angle towards the goal

Model Structure www.zdjszx.com
具身智能之心
The “P”, “S”, and “C” in the white circles stand for the mean pooling, random shuffle and concatenate operations
Q1: what is the network that L_Matching help to learn?
Q2: Why is learning predict progress helpful?

Experiment Results www.zdjszx.com
具身智能之心

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-acc9cf98 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · 3_预训练模型

VLN Tutorial
Chapter3.3 PretrainedModels
ConnerQIU

Content 1Transformer
2PREVALENT
3RecBERT
4ADAPT

Transformer01

Understand Transformer Encoder in High Level www.zdjszx.com
具身智能之心
Structure of Encoder
The main goal of Encoder is to:
•Learn a representation of input
•Output of self-attention has same shape with input
Encoder + Decoder
[1]. The Illustrated Transformer –Jay Alammar –Visualizing machine learning one concept at a time. (jalammar.github.io)

Understand Attention Weight www.zdjszx.com
具身智能之心
[1]. The Illustrated Transformer –Jay Alammar –Visualizing machine learning one concept at a time. (jalammar.github.io)
Note
•We have an input sequence.
•We measure how related each element is to every other
element.
•This relatedness is captured by the attention weights (softmax
values from Q·K).
•The attention module produces a weighted sum of the
elements’ features.
•The weights in this sum are the attention weights.
Problem:
1.How to compute the relatedness?
2.How to compute feature of the input?

How to Compute Attention Weight www.zdjszx.com
具身智能之心
[1]. The Illustrated Transformer –Jay Alammar –Visualizing machine learning one concept at a time. (jalammar.github.io)
Note:
•Attention weights are computed using Key and Value.
•If the Key and Value are from the same sequence, it’s
called self-attention.
•If the Key and Value are from different sequences, it’s
called cross-attention.
•Key and Value must have the same shape.
•The sum of the attention weights equals 1 (because of
softmax).
•Dividing the score by the square root of the dimension
helps stabilize gradients.

Matrix Calculation of Self-Attention www.zdjszx.com
具身智能之心
[1]. The Illustrated Transformer –Jay Alammar –Visualizing machine learning one concept at a time. (jalammar.github.io)
1. Calculate the Query, Key, and Value matrices
The self-attention calculation in matrix form
(Q!∗#K$#∗% )/d&→M!∗%
M!∗%V%∗#→Z!∗#
Matrix Shape

Stack Many Heads and The Residuals www.zdjszx.com
具身智能之心
[1]. The Illustrated Transformer –Jay Alammar –Visualizing machine learning one concept at a time. (jalammar.github.io)

Positional Encoding www.zdjszx.com
具身智能之心
[1]. The Illustrated Transformer –Jay Alammar –Visualizing machine learning one concept at a time. (jalammar.github.io)
Note:
Design for account for the order in the input
sequence.
In previous version, “Machine Think” and “Think
Machine” has same feature for each element

PREVALENT02

PREVALENT www.zdjszx.com
具身智能之心
CVPR 2020

Motivation www.zdjszx.com
具身智能之心
1.Transformer effectively captures sequence features.
2.Pretraining visual and language encoders on web datasets enhances understanding.
3.Encodes environment representation using a dedicated token.
Papers in this stage focus on structure design

Dataset Used www.zdjszx.com
具身智能之心
1.R2R training Dataset: 104K image-text-action triplets
2.A generated dataset by a Speaker Model: 1,020K instructions for the shortest-path trajectories
Total: 6,482K image-text-action triplets.
Question: What does image-text-action triplets mean?

Training Objectives www.zdjszx.com
具身智能之心
1.Image-attended masked language modeling (MLM)
1.Mark words in the instruction with a probalitiy
2.The objective it to predicted the masked word
3.This helps to learn a good understanding of language
2.Action Prediction (AP)
1.Use special token [CLS] to represent the fused representation of both modalities.
2.The objective is to predicted the ground truth actions
3.The action is conditioned on the current visual image and the instruction, without
referring to the trajectory history.

Structure of PREVALENT www.zdjszx.com
具身智能之心
Question: What should be the action space given this structure?
•A predefined action set( The navigation angle). ---Y
•Or choose the nearby navigable points

Experiments www.zdjszx.com
具身智能之心

RecBERT03

RecBERT www.zdjszx.com
具身智能之心

Add Historical Information in BERT Structure www.zdjszx.com
具身智能之心
The recurrent hidden state serve as a envrionment representation

Structure www.zdjszx.com
具身智能之心
1.Language Processing is computed at initialization step, after that, it reuse the language representation
2.The visual feature is computed by pretrained ResNet.

Structure www.zdjszx.com
具身智能之心
Action Space:
1.ActionSpace:the candidate navigable actions,
2.In the input: visual features at candidate directions
3.Output: Probability at each candidate directions
Environment Representation (state):
1.The leading input token: serves as implicit memory
Policy:
A’,& ),*isattentionscorebetweenenvironmentstateandtextfeature
A’,& ),+isattentionscorebetweenenvironmentstateandvisualfeature
Kisthenumberofattentionhead,ListhenumberofattentionLayer

Structure www.zdjszx.com
具身智能之心
Decision Making:
1.Use attention weights of the visual tokens in last layer as action probability
2.As there are many attention heads, use the mean weights over different heads
3.Action probabilities p! "=#A! #,%
Note that sum of attention weights equals to 1.

Training Algorithm and Experiment www.zdjszx.com
具身智能之心
Training Objective: RL+IL
The model is initialized with checkpoint from PREVALENT or OSCAR
Experiment

ADAPT04

ADAPT www.zdjszx.com
具身智能之心

CoreIdea www.zdjszx.com
具身智能之心
1.Breaktheinstruction into serval object-related action phrases
2.For each action phrase, provide action prompt example
Example: Turn around and walk out of the bathroom. Walk into the closet and wait there.
•Turn around –Not Object-related
•walk out of the bathroom–Object-related
•Walk into the closet-–Object-related
•Wait –Not Object-related
We focus on the inference pipeline for this paper:
1.Build Action Prompt
2.Retrieve Action Prompt
3.Action Prompt in the Model

What is Action Prompt www.zdjszx.com
具身智能之心
•An action prompt is a paired image sub-prompt and text sub-prompt
•In LLM , We also call it “In-context Learning”
•The action prompt is encoded and combined with original instruction
•The other structure is the same is RecBERT

How to Construct Action Prompt Base www.zdjszx.com
具身智能之心
Start Point: We have a instruction and a paired path with images
1.Identify objects in the instruction
2.Get the image of objects through similarity between imags and object text
3.Identify verbsthat is related to each objects
Question: How to get the paired instruction and
image sequence at the first point

How to Retrieve Action Prompt www.zdjszx.com
具身智能之心
1. Split Instructions into action phase, get p&
2. The key of action prompt in the base is the text: there is a list of p’ (
3. Compute similary between p&and p’ (
Select the top N p’ (with highest similary
Questions: How to compute the similary between two text?
One of the Answers: dot product of the features

Experiment Results www.zdjszx.com
具身智能之心

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-c09a9e6d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · 1-4.2_显示端到端VLN

VLN Tutorial
Chapter4 Graph Based Methods
Conner QIU

Content
1 Introduction
2 DUET
3 BSG
4 VER

Introduction01

VLN Paradigm – model structure www.zdjszx.com
具身智能之心
view1 ⋯ viewi ⋯ viewk
step1
⋮
stept−1
[cls]Turn right and head towards the
kitchen. Then turn left, pass a table and
enter the hallway. Walk down the hallway
and turn into the entry way to right without
doors. Stop in front of the toilet[sep]
Observation History Instruction Multimodal scene representation
Visual Encoder Environment Processing Language Encoder Action Policy
Visual loss
ot
Auxillary Loss Language Loss Policy Loss
Visual representation Scene Representation Language Representation Action
at
World Model Human Model Agent Model

Why do we want an explicit scene representation? www.zdjszx.com
具身智能之心
Benefits
1. For long term path planning
2. For error correction
3. For progress alignment
Different types of scene representation
1. Graph -DUET
2. Bird-eye view Graph -BSG
3. Voxel based Graph -VER

What is Graph? www.zdjszx.com
具身智能之心
A graph data structure is a non-linear data structure that represents a collection of nodes (also called vertices)
connected by edges

Construct Graph in Navigation www.zdjszx.com
具身智能之心
Three types of Nodes:
1. visited nodes
2. navigable nodes
3. current node
Use image of view angle to represent navigable nodes
Edges represents navigability

DUET02

DUET www.zdjszx.com
具身智能之心
CVPR 2022

Motivation www.zdjszx.com
具身智能之心
To complete VLN task, the agent needs to do:
1. Long-term action planning
2. Fine-grained local language grounding
Also,
1. VLN task can be formalized as a graph navigation task,
2. The action space is choose a node in the environment graph

Inference Stage www.zdjszx.com
具身智能之心
Stages:
1. Encode visual observation and language
2. Update topological map
3. Forward global policy, get global action
4. Forward local policy, get local action
5. Fuse global and local action to get final action (the node in
constructed graph)
Which part is neural network:
1. Visual encoder
2. Language encoder
3. Global/Local policy
4. Fusion parameter

Visual Encoding and Map Construction www.zdjszx.com
具身智能之心
• At each time step t, receive a panoramic view and position coordinates at node Vt
• The panorama is split into n images Rt = {ri}i=1 n
• Use ViT-B/16 pretrained on ImageNet to extract features Rt = {ri}i=1 n
• Use a self-attention module to model spatial relations among images, get Rt ′
Ot is negelected for R2R task
How to get the feature for each node?
1. Current node: average of all ri ′ in node Vt
2. Navigable node
1. A node can be seen in different steps, in this step, a ri ′ is assigned
to this node
2. ri ′ across different steps in averaged
For now, we get a graph G = (V, E) of the envrionment, each node is attained with a feature vector

Policy Overview www.zdjszx.com
具身智能之心

Local Policy www.zdjszx.com
具身智能之心
• Input:
• Image feature after self-attentionRt ′ = {ri ′}i=1 n at node Vt
• A special ‘stop’ token r0 is added for stop action.
• Language feature
• Output: local action probability so f, s1 f ⋯ sn f
• Positional Embedding:
• Global position in the map (relative to the start node)
• Local position of each neighboring node to the current node

Local Policy www.zdjszx.com
具身智能之心
If we only have Local policy, it is very similar to PREVALENT

Global Policy www.zdjszx.com
具身智能之心
• Input:
• Node feature in the graph vi
• A special ‘stop’ token r0 is added for stop action.
• Language feature
• Output: global action probability s0 c s1 c ⋯ sk c
• Positional Embedding:
• Location encoding: orientation and distance relative to the current node
• Navigation step encoding: latest visited time step for visited nodes and 0 for unexplored nodes

Global Policy www.zdjszx.com
具身智能之心
Graph-aware cross-modal encoding
• X denotes node representations,
• E is the pair-wise distance matrix obtained from Et,
• We, beare two learnable parameters.

Dynamic Fusion www.zdjszx.com
具身智能之心
• Input:
• global action probability s0 c s1 c ⋯ sk c
• local action probability so f, s1 f ⋯ sn f
• Output: final navigation action
Problem:
1. Local action only consider nearby nodes at current step
2. Global action contains navigable nodes at different step
3. Local action is a subset of global action
How to combine them?
Solution:
Convert local action space into global, set a fix value for nodes that are not currently navigable
Combine them:

Dynamic Fusion www.zdjszx.com
具身智能之心
Solution:
Convert local action space into global, set a fix value for nodes that are not
currently navigable
Combine them:
Dynamic Fusion means the weight is leanable:

Training Algorithm www.zdjszx.com
具身智能之心
Pretraining + Student Forcing training
• Loss During Pretraining
• Language loss:
• Masked language modeling (MLM)
• Masked region classification (MRC)
• Task loss:
• Single-step action prediction (SAP)
• Objective in Student Forcing training
• Predict the shortest action towards the goal from current position

Experiments www.zdjszx.com
具身智能之心

Experiments www.zdjszx.com
具身智能之心

Experiments www.zdjszx.com
具身智能之心

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-f2838ae4 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · 第四章

VLN Tutorial
Chapter4.4 Graph Based
Methods
Conner QIU

Content
1 Introduction
2 DUET
3 BSG
4 VER

Introduction01

VLN Paradigm – model structure www.zdjszx.com
具身智能之心
view1 ⋯ viewi ⋯ viewk
step1
⋮
stept−1
[cls]Turn right and head towards the
kitchen. Then turn left, pass a table and
enter the hallway. Walk down the hallway
and turn into the entry way to right without
doors. Stop in front of the toilet[sep]
Observation History Instruction Multimodal scene representation
Visual Encoder Environment Processing Language Encoder Action Policy
Visual loss
ot
Auxillary Loss Language Loss Policy Loss
Visual representation Scene Representation Language Representation Action
at
World Model Human Model Agent Model

Why do we want an explicit scene representation? www.zdjszx.com
具身智能之心
Benefits
1. For long term path planning
2. For error correction
3. For progress alignment
Different types of scene representation
1. Graph -DUET
2. Bird-eye view Graph -BSG
3. Voxel based Graph -VER

What is Graph? www.zdjszx.com
具身智能之心
A graph data structure is a non-linear data structure that represents a collection of nodes (also called vertices)
connected by edges

Construct Graph in Navigation www.zdjszx.com
具身智能之心
Three types of Nodes:
1. visited nodes
2. navigable nodes
3. current node
Use image of view angle to represent navigable nodes
Edges represents navigability

DUET02

DUET www.zdjszx.com
具身智能之心
CVPR 2022

Motivation www.zdjszx.com
具身智能之心
To complete VLN task, the agent needs to do:
1. Long-term action planning
2. Fine-grained local language grounding
Also,
1. VLN task can be formalized as a graph navigation task,
2. The action space is choose a node in the environment graph

Inference Stage www.zdjszx.com
具身智能之心
Stages:
1. Encode visual observation and language
2. Update topological map
3. Forward global policy, get global action
4. Forward local policy, get local action
5. Fuse global and local action to get final action (the node in
constructed graph)
Which part is neural network:
1. Visual encoder
2. Language encoder
3. Global/Local policy
4. Fusion parameter

Visual Encoding and Map Construction www.zdjszx.com
具身智能之心
• At each time step t, receive a panoramic view and position coordinates at node Vt
• The panorama is split into n images Rt = {ri}i=1 n
• Use ViT-B/16 pretrained on ImageNet to extract features Rt = {ri}i=1 n
• Use a self-attention module to model spatial relations among images, get Rt ′
Ot is negelected for R2R task
How to get the feature for each node?
1. Current node: average of all ri ′ in node Vt
2. Navigable node
1. A node can be seen in different steps, in this step, a ri ′ is assigned
to this node
2. ri ′ across different steps in averaged
For now, we get a graph G = (V, E) of the envrionment, each node is attained with a feature vector

Policy Overview www.zdjszx.com
具身智能之心

Local Policy www.zdjszx.com
具身智能之心
• Input:
• Image feature after self-attentionRt ′ = {ri ′}i=1 n at node Vt
• A special ‘stop’ token r0 is added for stop action.
• Language feature
• Output: local action probability so f, s1 f ⋯ sn f
• Positional Embedding:
• Global position in the map (relative to the start node)
• Local position of each neighboring node to the current node

Local Policy www.zdjszx.com
具身智能之心
If we only have Local policy, it is very similar to PREVALENT

Global Policy www.zdjszx.com
具身智能之心
• Input:
• Node feature in the graph vi
• A special ‘stop’ token r0 is added for stop action.
• Language feature
• Output: global action probability s0 c s1 c ⋯ sk c
• Positional Embedding:
• Location encoding: orientation and distance relative to the current node
• Navigation step encoding: latest visited time step for visited nodes and 0 for unexplored nodes

Global Policy www.zdjszx.com
具身智能之心
Graph-aware cross-modal encoding
• X denotes node representations,
• E is the pair-wise distance matrix obtained from Et,
• We, beare two learnable parameters.

Dynamic Fusion www.zdjszx.com
具身智能之心
• Input:
• global action probability s0 c s1 c ⋯ sk c
• local action probability so f, s1 f ⋯ sn f
• Output: final navigation action
Problem:
1. Local action only consider nearby nodes at current step
2. Global action contains navigable nodes at different step
3. Local action is a subset of global action
How to combine them?
Solution:
Convert local action space into global, set a fix value for nodes that are not currently navigable
Combine them:

Dynamic Fusion www.zdjszx.com
具身智能之心
Solution:
Convert local action space into global, set a fix value for nodes that are not
currently navigable
Combine them:
Dynamic Fusion means the weight is leanable:

Training Algorithm www.zdjszx.com
具身智能之心
Pretraining + Student Forcing training
• Loss During Pretraining
• Language loss:
• Masked language modeling (MLM)
• Masked region classification (MRC)
• Task loss:
• Single-step action prediction (SAP)
• Objective in Student Forcing training
• Predict the shortest action towards the goal from current position

Experiments www.zdjszx.com
具身智能之心

Experiments www.zdjszx.com
具身智能之心

Experiments www.zdjszx.com
具身智能之心

BSG03

BSG www.zdjszx.com
具身智能之心

Limitation of DUET www.zdjszx.com
具身智能之心
• The embdedding of each node  is a attention out over features of different views
• Does this attention outoput learns the spatial relation of different views?  --Hard to know

Spatial Relation Does Matter www.zdjszx.com
具身智能之心
1. Human offen specify objects based on spatial relation among objects
2. It is beneficial to enable a navigation agent with the spatial perception ability

BEV representation www.zdjszx.com
具身智能之心
First Recal How DUET built the representation.
• BSG argument DUET by using BEV representation as  the node representation
• Combining node representation, it builts a global graph of the scene.
• It also use a dual global and local policy to make actions, and then fuse them

Secret of BEV representation www.zdjszx.com
具身智能之心
• BEV-Former uses cross-attention between current and historical BEV features to
maintain scene consistency over time.
• Voxel queries in BEV-Former are optimized to capture spatial relationships and object
layouts, enabling the agent to reason about 3D geometry during navigation.

General Pipeline www.zdjszx.com
具身智能之心
1. Build BEV representation from panoramic view
2. Node Representation from BEV Grids
3. Global Policy Network based on Graph-level representation
4. Local Policy Network based on Grid-level representation

BEV Representation in One Step www.zdjszx.com
具身智能之心
Note: Here we only consider how to build BEV representation in one step.
Input:
• Multi-view images split from a panoramic image
• Corresponding depth images
Output:
•  Grid BEV representation: Bt ∈ RHW x D
Process:
1. We predefine a 3D voxel space P ∈ RHWZ, H,W,Z is the size of the space
2. Get image feature: F2D ∈ RHcWc x D,
Hc, Wc is size of image feature space, D is the feature dimension
3. Get 3D voxel feature: F3D ∈ RHWZ x D
• Do a cross attention over each feature point and voxel point
1. Voxel Sampling: Squeeze 3D voxel to 2D feature map by averaging points vertically
B h, w = Avg( {F3D(h, w, zi)}i=1 z )
Each grid corresponds to an area of the scene
Navigable points are in the grid.

Combine Different Steps www.zdjszx.com
具身智能之心
Key: A point in the environment will be seen from different viewpoints.
1. Update current grid feature using last step’s feature.
Ωo is the overlap area between conservative steps.
Note that this update is a one-way update, we do not update previous step’s feature after obtaind a new step.
2. Get node representation: average the BEV grid features from neighbor nodes

What is the scene representation for now www.zdjszx.com
具身智能之心
Scene Representation
1. Local Grid Level feature Bt ∈ RHW x D
2. Global Scene Graph Gt = Vt, Et , Vt ∈ RD
We need generate action based on these two representation.

Policy Forward www.zdjszx.com
具身智能之心
1. Global Policy
Input:
• Word Embedding X ∈ RL × D
• Node representation: Vg = {Vt}n=1 Nt+1 ∈ R Nt+1 ×D
Output: global action: sg, each nodes’s possibility
Network: same as DUET
2. Local Policy
Input:
• Word Embedding X ∈ RL × D
• Grid Feature at current step :Bt ∈ RHW x D, need to be flatten
Output: locl action: sl, each grid’s possibility
Network: same as DUET
Convert to neighbor node’s possiblity

Fused Action Prediction www.zdjszx.com
具身智能之心
Same as DUET

Training Algorithm www.zdjszx.com
具身智能之心
Same as DUET
Pretraining + Student Forcing training
• Loss During Pretraining
• Language loss:
• Masked language modeling (MLM)
• Task loss:
• Single-step action prediction (SAP)
• Objective in Student Forcing training
• Predict the shortest action towards the goal from current position

Experiments www.zdjszx.com
具身智能之心

Experiments www.zdjszx.com
具身智能之心
Neighborhood for Node Embeddings.
BEV Updating Strategy.

VER04

VER www.zdjszx.com
具身智能之心
CVPR 2024

Framework of Graph-based Methods www.zdjszx.com
具身智能之心
Multi-view
2D-feature map
Step
Representation
Visited Node
feature
Ghost Node
feature
Global Graph
Global Policy
Global action
Local Policy
Local actionFinal action
Step
Representation
DUET
BSG
VER
Multilayer-transformer
Voxel Sampling
Voxel Sampling
with auxilary
task and
coarse to fine
pipeline

Framework of VER www.zdjszx.com
具身智能之心
Step Representation
Local Policy
Global Policy
Outline:
1. Voxel Sampling
2. Coarse-to-Fine up sampling
3. Three auxillary tasks
4. Volume State Estimation
5. Action Prediction
Note
• The training alogrithm and pipeline is same as DUET, we leave it
here
• The fusion of global action and local action is miss in this chart.

Voxel Sampling www.zdjszx.com
具身智能之心
1. 2D feature Extraction
• e.g. we encode an image of 224 * 224 with ViT B/16, to get a feature map D*14*14
2. Voxel Sampling
• We first define a voxel space:                                      , 15 × 15 × 4
• Each voxel represents a 0.6m * 0.6m * 0.5m space
• For each voxel, its feature is determined by cross-view attention
• h′, w′ is the sampled 2D –feature –point
• Position-embedding is the key to match 2D features to 3D feature.
• For each query, we sample 6  2D –feature –points based one camera intrinsic and extrinsic
parameters
Cross-View
Attention

Coarse-to-Fine Up Sampling www.zdjszx.com
具身智能之心
M=3
In each up-sampling process, the number of voxels goes 23 times
Resource:
[1]. https://iq.opengenus.org/downsampling-and-upsampling-in-cnn/
[2]. https://kikaben.com/up-sampling-with-transposed-convolution/
Process:
1. Stage 1: use upsampling to get the feature map at higher resolution
2. Stage 2: use cross-view attention to refined the feature map

Stage 1: Up Sampling -- Transpose convolution ? www.zdjszx.com
具身智能之心
Resource:
[1]. https://iq.opengenus.org/downsampling-and-upsampling-in-cnn/
[2]. https://kikaben.com/up-sampling-with-transposed-convolution/
1. Convolution Process
2. Going backforward

Stage 1: Up Sampling -- Transpose convolution ? www.zdjszx.com
具身智能之心
Resource:
[1]. https://iq.opengenus.org/downsampling-and-upsampling-in-cnn/
[2]. https://kikaben.com/up-sampling-with-transposed-convolution/
2. Going backforward
2. Make the backforward a convolution process

Stage 2: Refinement and auxillary tasks www.zdjszx.com
具身智能之心
• Input:
F3d(i), 2D feature map
• Output:
Refined  F3d(i)
• Network:
cross-view attention
Three Tasks:
1. Room Layout Estimation: estimate the positions, orientations, and heights of the walls
2. Object Detection: detect 3D object bounding box
3. 3D Occupancy: predict each voxel is occupies or not

Supervised Signal www.zdjszx.com
具身智能之心
• The paper did not did not clearly state how the label is obtained
• The paper did not open-source the label generation code
• Contents in this page could be uncorrect!
• We need to get labels at each viewpoint and at different resolution level (0 to 3)
• MP3D dataset contains mesh and 3D annotated object bounding box
• For each viewpoint, we can get surrounding point cloud by
• Computing from mesh
• Convert depth into point cloud
Given these:
• Room-layout:
• use tranidtional cv detecors to detect the wall,
• parameter the walls with center coordinate, width, length, height, and rotation
• Object Detection:
• Filter nearby objects based on their distance from the agent
• Point Accumulation for Occupancy
• For each viewpoint, voxelize the 3D space at different resolution
• Label each voxel based on the majority vote of labelled points in that voxel

www.zdjszx.com
具身智能之心
Volume State Estimation
1. Cross-attention between instruction and scene representation:
2. Local policy

www.zdjszx.com
具身智能之心
Volume State Estimation
3. Global policy
• Use neighboring pillar representations to represent the ghost node and visited node
• Construct the graph memory and forward policy network just like DUET
• Fuse global action and local action, below formula is confusing if you do not know DUET

www.zdjszx.com
具身智能之心
Experiments
The DUET, BSG and VER falls on the same pipeline, their performance are close

www.zdjszx.com
具身智能之心
Experiments
The main performance gains comes from the 3D representation and multi-task learning

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-24054752 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · VLN中的数据策略

VLN Tutorial
Chapter5 Data  Augmentation
Conner QIU

Content
1 Introduction
2 Speaker-Follower
3 EnvEdit

Introduction01

How much data do I need? www.zdjszx.com
具身智能之心
We need more data as we want generalizability:
• When discussing generalizability, we focus on how well the model performs on unseen data.
• Low generalizability means the model is overfitting to the training data.
How does a model achieve generalization?
It learns the underlying patterns or distributions in the data.
Generalizability has varying levels. Keep this in mind:
• Example (Robot Manipulation):
1. Object positions vary in the test set.
2. Object categories differ (e.g., picking different fruits).
3. Task changes (e.g., picking an apple and throwing it into a basket).
When developing your model, consider which level of generalization is needed based on your use case.

How much data do I need? www.zdjszx.com
具身智能之心
Once you’ve determined the level of generalization, consider if the training data is sufficient.
1. What does “enough data” mean?
• Example: If you have 10^8 images of a robot picking an apple from the same position, will it work for training to pick different
fruits?
More data means:
• Diversity: Variety of data sources and situations.
• Density: Volume of data points.
2. Factors that determine how much data is needed:
• Diversity: Does the data include enough variation for real-world testing?
• Complexity of distribution: Is the data sufficient to capture the underlying patterns?
•Example: Image augmentation: resizing and adding noise to increase data variety.
• Model size: Larger models may overfit with limited data.

Think about data in VLN task www.zdjszx.com
具身智能之心
1. 3D scenes
• Envedit
2. Task: Path-instruction pair
• Speak-Follower
3. Images
4. Instructions

Speaker-Follower02

SF -- Speaker-Follower www.zdjszx.com
具身智能之心
NeurIPS 2018

SF -- Motivation www.zdjszx.com
具身智能之心
Limitations of Seq2Seq Method:
• The training data for the language encoder is too small, making learning difficult (only 20,000 instructions, with an
average of 29 words per instruction).
• The low-level action space increases learning difficulty.
SF views the VLN problem as a graph search problem.

Two models in SF www.zdjszx.com
具身智能之心
• Speaker Model:
• Input: Sequence of visual observations (e.g., robot’s path in the environment).
• Output: Generated natural language instructions describing the path.
• Role: Helps in data augmentation and generating instructions for unseen paths during training and test.
• Follower Model:
• Input: Natural language instruction (e.g., “go down the stairs and turn left”).
• Output: Predicted sequence of actions (e.g., turn left, move forward).
• Role: Follows instructions by mapping them to actions in the environment.
The follower can be viewed as a Seq2Seq model

How speaker model is used and trained www.zdjszx.com
具身智能之心
How speaker model is used:
1. Generate more path-instruction pair
• Randomly sample paths from the environment to get a sequence of RGB images.
• Input these to the speaker to generate a description of the path.
• The paper sampling 178, 000 routes, and generate instructions for these routes
2. Score the path during inference
• Follower generates possible routes based on the instruction.
• The speaker re-scores candidate routes to select the best match.
How speaker is trained:
• Data Used: Existing R2R dataset (which already has RGB-image-to-language instruction pairs).
• Objective: The speaker learns to generate natural language instructions for given paths.
• Loss Function:
Cross-entropy Loss: The model minimizes the negative log-likelihood of generating the correct instruction for a given
path.

Inference Pipeline www.zdjszx.com
具身智能之心
Inference Process:
• Graph Search
• The follower generates K candidate paths r1, r2, ⋯ , rk from the starting point.
• Pragmatic Inference
• After candidate paths are generated, the speaker model is used to score them.
• The score P(d|r) represents how well the speaker would generate the instruction d for the path r.
• Combined Scoring Function:
• The final score for each candidate path is a combination of the follower’s action likelihood and the speaker’s
instruction likelihood.
• This paper formulate VLN as a graph path search problem. The goal is to find the path to the
target location based on the given language instruction.
• From this paper, the action space becomes the neighbor navigable nodes rather than motor
controls

Search Procedure www.zdjszx.com
具身智能之心
• Search Procedure:
• Candidate paths are generated incrementally, with actions chosen sequentially based on the instruction.
• The follower uses beam search or state-factored search to explore possible paths.
• State-Factored Search:
• Paths are expanded from states, where each state includes the agent’s location and heading.
• At each state, only the highest-scoring path is expanded, avoiding unnecessary path exploration.

Experiments www.zdjszx.com
具身智能之心

EnvEdit03

EnvEdit www.zdjszx.com
具身智能之心
CVPR 2022

Motivation and pipeline www.zdjszx.com
具身智能之心
Motivation: Limited training data and environment diversity make
generalization to unseen environments difficult.
Solution: Augment environments by editing existing ones, making them
more diverse for better generalization.
• Three Key Stages:
1. Environment Editing: Modify existing environments by changing
style, object appearance, and object classes.
2. Navigation Training: Train agents using both original and edited
environments to improve generalization.
3. Back Translation: Use a style-aware speaker to generate synthetic
instructions for new paths to fine-tune the agent.

Pipeline www.zdjszx.com
具身智能之心
• The “environment editing” only edit the observation in each navigable point
• The scene graph and scene layout stays the same
Three type
1. Style Editing: Change the overall style of the environment while maintaining semantics (via style transfer techniques).
2. Appearance Editing: Modify the appearance of objects within the environment (via image synthesis methods).
3. Object Class Editing: Randomly change object classes (e.g., removing an object or replacing it).

Style Editing www.zdjszx.com
具身智能之心
Why choose style transfer?
1. The observation need to be consistant across different views
2. The created observation need to be realistic
3. The augmentation method need to be controlable
Style Transfer Model Architecture.
1. Sample a style embeddings from the Painter By Numbers (PBN) dataset
2. Compute the style transferred image based on:
Note:
1. The style embedding is the same for different views in one step
2. The style embedding might be different in different steps.
[1]. Style augmentation: data augmentation via style randomization.

SPADE www.zdjszx.com
具身智能之心
[1]. Semantic Image Synthesis With Spatially-Adaptive Normalization
It is a GAN based conditional image synthesis model
Conditioned on semantic segmentation mask information

Editing Appearance www.zdjszx.com
具身智能之心
[1]. Style augmentation: data augmentation via style randomization.
(S, A, O)
S:  style of the environment
A: the object appearance
O: the class of objects
Process:
1. Obtain semantic images from the simulator
2. Feed the semantic mask and style transfer image to SPADE
This step change the material of objects

Editing Objects www.zdjszx.com
具身智能之心
[1]. Style augmentation: data augmentation via style randomization.
Process:
1. Remove and change some of the objects in the original environment
2. Feed the semantic mask and style transfer image to SPADE

Navigation Training - Stage 2 www.zdjszx.com
具身智能之心
• Training on Mixed Environments:
• Train the agent on both original and newly edited environments.
• Data Augmentation: This mix prevents overfitting to the original environment.
• Learning Approach:
• Uses a combination of imitation learning and reinforcement learning.
• Enhances generalization by exposing the agent to diverse visual and semantic settings.

Back Translation - Stage 3 www.zdjszx.com
具身智能之心
• Speaker Model:
• Generates synthetic instructions for new paths.
• Style-Aware Speaker:
• Incorporates style information from the environment to generate contextually relevant instructions for each path.
• Process:
• Fine-tune the agent using synthetic instructions generated by the style-aware speaker, enhancing instruction-following
capabilities.

Ablation results www.zdjszx.com
具身智能之心

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-6fc9644d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · 目标导航

VLN Tutorial
Chapter6 Object Navigation
Conner QIU

Content
1 Introduction
2 ZSON
3 VLFM

Introduction01

Setting of Object Navigation www.zdjszx.com
具身智能之心
Note that there might be multiple instance of the target object category, find any of them is deemed successful

Object navigation www.zdjszx.com
具身智能之心
• Object Navigation is based on the Habitat Simulator
• It uses the different 3D scene datasets: MP3D, HM3D, HSSD
• The navigation space is continuous
• Its task dataset specific goals locations, start position, and goal category
A navigation benchmark = scene dataset + simulator + task dataset

History of Semantic Navigation in Habitat www.zdjszx.com
具身智能之心
Timeline:
• 2019: Introduction of PointNav
• Navigate to target coordinates specified relative to their start position without a map, using
only sensory input.
• 2020: Addition of ObjectNav and ImageNav
• Utilized the Matterport3D dataset.
• 2022: Transition to HM3D-Semantics,
• PointNav challenge was almost a solved problem
• Instantiated on the HM3D-Semantics v0.1 dataset
• 2023: Introduction of HomeRobot Challenge
• Aimed at developing mobile manipulation agents
• Instruction: “Pick {object} from {receptable1} to {receptable2}”

Introduction of Habitat www.zdjszx.com
具身智能之心
It supports different kinds of 3D datasets for embodied navigation
Refer to : https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md

Benchmarks of Semantic Navigation www.zdjszx.com
具身智能之心
Aspect VLN ImageNav ObjectNav
Goal Specification Path following from instruction (e.g., “Go to the kitchen and turn left”) Target image of destination (e.g., a photo of a room) Target object category name (e.g., “bed”)
Task Type Language-following navigation Visual goal matching Semantic object search
Input Modalities Panoramic RGB-D + language RGB-D + reference image RGB-D + object category
Success Criteria Reach final position implied in instruction Reach final position where image are taken Reach final position of instance from taget category
Popular
Benchmarks R2R, RxR, VLN-CE, REVERIE HM3D ImageNav, MP3D ImageNav HM3D ObjectNav, MP3D ObjectNav, HSSD, HM3D-OVON
Metrics SR, SPL SR, SPL SR, SPL

Example of  Object Navigation www.zdjszx.com
具身智能之心
[1]. https://aihabitat.org/challenge/2023/

Example of  Image Navigation www.zdjszx.com
具身智能之心
[1]. https://aihabitat.org/challenge/2023/

Challenges of Object Navigation www.zdjszx.com
具身智能之心
Key challenges:
1. Exploration
• Whe agent did not see the object, it need to explore potential area
• Strategy1 : Use Prior knowledge from training set or human
• Example: find a bed, we need to first find bed room
• Strategy2: fully explore the space, engage efficient exploration behavior
2. Detection
• When the agent sees the object, it can detect the object it is searching
• Think about: How can it know ”it is a bed”, when it really see it
• For end-to-end methods, such “detection” is performed implicitly
3. Spatial reasoning
• Aviod obstacle while in navigation

Two Main branch of Object Navigation Methods www.zdjszx.com
具身智能之心
• End-to-end Methods
• Use a single network to map observation to action
• Training is required, therefore generalization to novel scenes, novel object categories is a problem.
• Supervised signal: Use Reinforcement Learning, Imitation on human demonstrations, shortest path.
• Mudular-based Methods
• Explicitly build an occupancy map/semantic map
• Breakdown the navigation process into different modules with a predefined rule
• The modules can be pretrained or trained
• We can leverage models trained in large dataset in these methods: YOLO, DINO, GPT4....
Example of mudolar method

ZSON02

ZSON www.zdjszx.com
具身智能之心
NeurIPS 2022

Understand End-to-end methods www.zdjszx.com
具身智能之心
• Policy structure
• Training Algorithm
• Data used
Directions to improve end-to-end methods
• Policy structure
• Design new structure
• Introduce pretrained models
• Training Algorithm
• Reward engineering
• Auxiliary loss
• New training pipeline: RL+IL
• Data used
• How to find more high-quality data?

Training Algorithm www.zdjszx.com
具身智能之心
• Reinforcement Learning –used by ZSON:
• Reward:
• Success reward
• Distance to goal reward: ∆distance
• Angle to goal reward ∆angle
• Algorithm:
• PPO/DDPO – policy gradient methods
• Imitation Learning
• Data source:
• Human demonstration: only for MP3D object navigation dataset
• Shortest Path:
• Some work show that learning from shortest  path cannot learn a generalizable policy – “PIRLNAV”
• Other work show that learning from shortest  path  does work –- “SPOC”
• A recent work show student forcing with frontier exploration works better than pure shorest path --
“HM3D-OVON”

General Idea of ZSON www.zdjszx.com
具身智能之心
• CLIP can project a text of “Apple” and an image of apple into a nearby location in a feature space
• Object Navigation only has limited object diversity
• Image Navigation can sample any image from the scene as goal
• Use Image Navigation to train a object navigation agent increase the goal feature diversity signicantly

Approach www.zdjszx.com
具身智能之心
Process:
1. Create a large amount of image navigation dataset
2. Train an image navigation agent with the collect dataset with RL
3. Evaluate the agent in object navigation benchmark
Question:
Why an image navigation agent can be evaluated in object navigation???
Think about the different between object navigation and image navigation
-– The observation space is different: goal text vs image
• Use clip’s text encoder to encode object navigation’s goal
• Use clip’s image encoder to encode image navigation’s goal
The network strucutre is actually very simple

Experiments www.zdjszx.com
具身智能之心
Evaluated on four benchmarks
OVRL is a close-set training methods, while ZSON has zero-shot abilities

VLFM03

VLFM www.zdjszx.com
具身智能之心
ICRA 2024 best paper

General Idea www.zdjszx.com
具身智能之心
1. Split high-level planning and low level control
2. Use open-detector to address the detection problem
3. Use frontier-based map to encourage exploration
4. Use pretrained VLM for frontier selection
Key challenges:
1. Exploration
• Whe agent did not see the object, it need to explore potential area
• Strategy1 : Use Prior knowledge from training set or human
• Example: find a bed, we need to first find bed room
• Strategy2: fully explore the space, engage efficient exploration behavior
2. Detection
• When the agent sees the object, it can detect the object it is searching
• Think about: How can it know ”it is a bed”, when it really see it
• For end-to-end methods, such “detection” is performed implicitly
3. Spatial reasoning
• Aviod obstacle while in navigation

DEMO www.zdjszx.com
具身智能之心

Framework www.zdjszx.com
具身智能之心
Three Mode:
1. Initialization
• After finish, switch to Exploration Mode
2. Exploration
• If goal detected, switch to Goal Navigation Mode
3. Goal Navigation

Exploration www.zdjszx.com
具身智能之心
1. Construct an occpuancy map
2. Compute the frontier from the occpuancy map:
• Frontier: the middle of border between free area and unexplored area
3. Retrieve frontier value from the value map, choose the frontier with highest value
4. Use the point navigation policy to navigation to the goal (success rate: 99%
• Input: target position
• Ouput: action
Question: where does the value map comes from?

Value Map www.zdjszx.com
具身智能之心
Question: where does the value map comes from?
BLIP2 is a contrastive VLM, like CLIP
1. In each step, BLIP2 encode the RGB images and
the text “Seems like there is a {object} ahead” to
obtain a cosine similarity.
2. The assumption: points with higher similarity has
higher potential to find the target
3. The value are averaged across different steps.
Some details are left, please refer to the original
paper.

Experiment results www.zdjszx.com
具身智能之心

Implement VLFM in Go2 www.zdjszx.com
具身智能之心

Implement VLFM in Go2 www.zdjszx.com
具身智能之心
• Depth is noise and odometry is perfect
• Use SLAM to construct the occupancy map

Implement VLFM in Go2 www.zdjszx.com
具身智能之心
• Use A to compute the shortest path, with a preference for straight movement and a penalty for turning.

<!-- course-full-migration:phyai:视觉语言导航！VLN算法与实战课程-cf45ea2b -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） · VLN-CE

VLN Tutorial
Chapter7 VLN-CE Methods
Conner QIU

Content
1 Introduction
2 NAVILA
3 Navid

Introduction01

Recall of VLN-CE www.zdjszx.com
具身智能之心
• Autonomous agents navigate in real-world continuous environments
• Follow natural language instructions
• R2R:
• Discrete navigation via pre-defined waypoints/graphs
• Action Space: nearby navigable points
• R2R-CE:
• Continuous environments; live, detailed control needed
• Action Space: move forward/turn left/turn right/stop
The dataset of R2R and R2R-CE is the same
There are other “CE” tasks like “RxR-CE”

NAVILA02

NAVILA www.zdjszx.com
具身智能之心

Two-level Structure www.zdjszx.com
具身智能之心
• Split high-level navigation planning from low-level control
• High-level: Generates mid-level language commands
• Low-level: Translates commands into precise joint actuation
• Insight: Decoupling reasoning and execution boosts modularity and adaptability

Pipeline- Structure www.zdjszx.com
具身智能之心
• Uses a pre-trained vision–language model (VLM) as the backbone
• Processes a sequence of images (historical + current) with special tokens (, , )
• Outputs a mid-level action in natural language (e.g., “move forward 75 cm”)
• Structured tokenization guides attention to critical spatio-temporal details

Pipeline- Input www.zdjszx.com
具身智能之心

Pipeline- Command Generation with VLA www.zdjszx.com
具身智能之心
Constraining the VLM Output:
• Use structured prompt guides the VLM to generate
formatted command

Pipeline - Command Parsing and Conversion www.zdjszx.com
具身智能之心

Pipeline- Low-Level Locomotion Policy Execution www.zdjszx.com
具身智能之心

How High-Level Policy is trained? www.zdjszx.com
具身智能之心
Data:
• Human touring videos: Approximately 2K egocentric videos from YouTube are processed into around 20K
trajectories.
• These trajectories are used to extract step-by-step actions with techniques like metric-pose estimation.
• Simulated navigation data: Navigation trajectories from simulators using datasets such as R2R-CE and RxR-CE
are incorporated.
• A shortest path follower generates action sequences in continuous settings.
• Auxiliary datasets: Additional instructions (from sources like EnvDrop) and general Visual Question Answering
(VQA) datasets are also merged into the training data.
Training Procedure
Supervised Fine-Tuning for only one epoch
Supervised Signal:
How to generate the mid-level language command in the training data set?

Mid-level language command generation www.zdjszx.com
具身智能之心
•Command Generation via Captioning:
• use a VLM-based captioning approach,
• refined with an LLM rephrasing
• generate natural language instructions that effectively summarize
each step (i.e., “move forward 75 cm” or “turn right 30°”).
For human videos:
Trajectory Extraction is added at first:
• process the videos to extract step-by-step actions using
methods such as entropy-based trajectory sampling and pose
estimation (with tools like MASt3R).
• Yields a sequence of visual observations paired with inferred
low-level movements.

How Low Level Policy is trained www.zdjszx.com
具身智能之心
• Conditional Control:
– Low-level policy conditioned on parsed velocity commands
– Maps commands (e.g., “move forward 75 cm”, “turn right 30°”) to fixed velocities
• Forward → ~0.5 m/s
• Turning → ±π/6 rad/s
• Inputs & Outputs:
– Inputs: Parsed velocity command, plus sensor data (proprioception, joint
positions/velocities, LiDAR-derived height map)
– Outputs: Desired joint positions (R12 vector for quadrupeds) → converted into joint
torque commands
Use PPO to train it in simulator: Issac Sim
The reward is not explained in detail

How Low Level Policy is trained www.zdjszx.com
具身智能之心
• Conditional Control:
– Low-level policy conditioned on parsed velocity commands
– Maps commands (e.g., “move forward 75 cm”, “turn right 30°”) to fixed velocities
• Forward → ~0.5 m/s
• Turning → ±π/6 rad/s
• Inputs & Outputs:
• – Inputs:
Parsed velocity command,
joint positions/velocities,
LiDAR-derived height map
– Outputs: Desired joint positions (R12 vector for quadrupeds) → converted into joint
torque commands
Use PPO to train it in simulator: Issac Sim

Experiments www.zdjszx.com
具身智能之心

Experiments www.zdjszx.com
具身智能之心

Navid03

Navid www.zdjszx.com
具身智能之心
RSS 2024

General Idea www.zdjszx.com
具身智能之心
• Use VLM as a policy backbone, treat VLN tasks as token prediction task
• Video-based VLN: Treats video as a sequence of frames
• Integrates historical context with current view
• Produces mid-level, language-based actions (e.g., “FORWARD 75 cm”)
• End-to-end vision–language reasoning without maps/odometry

Model Structure www.zdjszx.com
具身智能之心

Input www.zdjszx.com
具身智能之心

Token Generation per Frame www.zdjszx.com
具身智能之心

Command Parsing www.zdjszx.com
具身智能之心

Training Data www.zdjszx.com
具身智能之心
• Hybrid dataset: ~510k navigation samples (oracle + non-oracle)
• An offline version of “teach-forcing+student forcing”
• Auxiliary instruction reasoning (~10k samples)
• Structured inputs: historical frames ( ... ), current frame ( ... ), instruction ()
• Data captures spatio-temporal context and precise action cues

Training Algorithm www.zdjszx.com
具身智能之心
• Supervised fine-tuning of a pre-trained video VLM
• Hybrid training: combine oracle trajectories with DAgger-like non-oracle data
• Loss: Cross-entropy over generated language actions
• Co-training with auxiliary tasks reinforces instruction following

What is LLaMA - VID www.zdjszx.com
具身智能之心
• A video-based VLM for spatio-temporal understanding
• Originally built for video captioning and QA
• Encodes dynamic visual features into token representations
• Serves as the backbone for adapting VLN in continuous settings

Why this method work? www.zdjszx.com
具身智能之心
• Rich video context yields fine-grained spatial and temporal clues
• Structured tokenization (with special markers) guides the LLM
• Leverages pre-trained models’ generalization across domains
• Hybrid training bridges the gap from simulation to real-world execution

Experiments1 – leaderboard of R2R-CE www.zdjszx.com
具身智能之心

Experiments2 – Comparison of LLMs www.zdjszx.com
具身智能之心
• LLaVA  is a single-conversation image model,  the observationto-history technique is used to encode history
• LLaMA-VID is able to answer questions based on the video inputs
• The LLaVA  and LLaMA-VID is co-tuned with the proposed navigation data

Experiments2 – modelling past trajectories. www.zdjszx.com
具身智能之心
• Text-based:
– Uses per-frame textual descriptions for history
– Compresses rich visual data; loses fine-grained spatial cues
• Map-text:
– Integrates a top-down 2D map with text summaries
– Adds spatial structure but may omit dynamic visual details
• Ego-view-text:
– Combines egocentric images with textual navigation history
– Retains viewpoint-specific info yet relies on language summarization
• Video-based (NaVid):
– Encodes continuous video into structured tokens
– Preserves full spatio-temporal context for superior spatial reasoning

## 推荐学习资源

- [Vision-and-Language Navigation: A Survey](https://arxiv.org/abs/2004.05124)
- [R2R: Learning to Navigate the Space Around You](https://arxiv.org/abs/1711.09657)
- [REVERIE: Remote Embodied Visual Referring Expression in Real Indoor Environments](https://arxiv.org/abs/1807.08129)
- [VLN-CE: Vision-and-Language Navigation in Continuous Environments](https://arxiv.org/abs/2008.02729)

## 关联技能点

→ `vlm`、`planning`、`path-planning`、`slam`、`spatial-reason`、`world-model`

