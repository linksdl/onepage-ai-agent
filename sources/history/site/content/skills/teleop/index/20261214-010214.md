+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "遥操作与数据采集"
skill_id = "teleop"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 8
description = "遥操作与真机数据产线：ALOHA/UMI 采集方案、质量与多样性控制。"
math = false
+++

# 遥操作与数据采集

> **等级**：进阶 ｜ **子领域**：数据与训练基建 ｜ **技能 ID**：`teleop`

## 技能概述

遥操作让人类的手眼协调直接驱动机器人，是获取高质量真机示范的核心手段。ALOHA 使用主从机械臂成对配置，UMI 用便携式夹爪采集人类自然操作轨迹。采集不是"录视频"这么简单：必须保证时间同步、动作可执行、状态完整、场景多样，并及时剔除失败和污染样本。

主线：**本体与接口 → 采集执行 → 多模态同步 → 质量筛选 → 多样性扩充 → 训练回流**。

```mermaid
flowchart TD
    A[操作员] --> B[主从遥操作 / UMI 手持夹爪]
    B --> C[机器人/夹爪执行]
    C --> D[相机/触觉/关节状态采集]
    D --> E[时间同步与坐标系对齐]
    E --> F[轨迹切片与质量评分]
    F --> G{通过?}
    G -->|是| H[加入示范数据集]
    G -->|否| I[重采或降权]
    H --> J[训练策略]
    J --> K[真机评测与失败回流]
```

## 采集方案

| 方案 | 特点 | 优势 | 局限 |
|---|---|---|---|
| ALOHA 主从 | 人操作主臂，从臂跟随 | 动作自然、精度高 | 设备成本高 |
| UMI 手持夹爪 | 人手持夹爪完成任务 | 便携、多样场景 | 本体差异需对齐 |
| VR 遥操作 | 手柄/头显映射 | 适合人形/全身 | 映射误差明显 |
| 键盘/界面 | 离散命令 | 简单 | 难采精细操作 |

## 核心机制

### 1. 同步与状态

每个 episode 应记录：
- 多相机 RGB/RGBD 帧及采集时间戳。
- 关节角、末端位姿、夹爪状态。
- 触觉/力信号（若有）。
- 操作员事件、失败标记和任务阶段。
- 控制频率与丢帧情况。

时间不同步会导致"看到的画面"和"执行的动作"错位，是最隐蔽的数据污染来源。

### 2. 质量控制

筛选维度：
- 任务是否成功完成。
- 动作是否平滑、无异常跳变。
- 传感器是否丢帧/过曝/遮挡。
- 初始状态和目标是否在任务分布内。
- 是否存在人类纠正过多或策略不可复现的动作。

### 3. 多样性

避免"同一操作员、同一光线、同一物体摆位"重复上千次。应系统变化：
- 物体位置、姿态、数量和材质。
- 光照、背景、遮挡。
- 初始抓手位姿。
- 操作员风格与速度。
- 失败与恢复片段。

### 4. 数据回流

真机评测失败要回到数据层：
- 保留失败轨迹与上下文。
- 判断是数据覆盖不足、策略问题还是硬件问题。
- 对失败场景补采示范或增加安全约束。

## 代码骨架：Episode 校验

```python
def validate_episode(ep):
    checks = {
        "success": ep.success,
        "no_time_gap": max(ep.dt) < DT_LIMIT,
        "smooth_action": max_action_jump(ep.actions) < JUMP_LIMIT,
        "camera_ok": not ep.camera_drop and not ep.overexposed,
        "within_workspace": all(in_limits(a) for a in ep.actions),
    }
    return all(checks.values()), checks
```

工程要点：
- 原始数据不可覆盖，筛选结果用 manifest 管理。
- 每帧要带 episode id、时间戳和 sensor id。
- 敏感场景需脱敏，公开数据需权限审查。
- 采集过程要设置安全限速与急停。

## 对比表

| 环节 | 常见问题 | 对策 |
|---|---|---|
| 采集 | 时间漂移 | 硬件触发/统一时钟 |
| 动作 | 抖动/跳变 | 滤波、限速、重采 |
| 视觉 | 过曝/模糊 | 光照控制与质检 |
| 标注 | 成功判定模糊 | 明确状态机 verifier |
| 多样性 | 分布过窄 | 场景与操作员随机化 |

## 面试追问链

- **Q：为什么遥操作数据比仿真数据更宝贵？** → 它包含真实接触、延迟和物理细节，但规模 smaller，需要严格质检。
- **Q：ALOHA 和 UMI 的区别？** → ALOHA 是主从机器人配置，UMI 是便携夹爪采集人类自然动作。
- **Q：为什么时间同步这么关键？** → 状态-动作错配会让模型学到错误因果。
- **Q：失败轨迹有用吗？** → 有，但应作为恢复/负例数据，不能直接当成功示范。
- **Q：如何提高数据多样性？** → 系统变化物体、光照、初始状态、操作员和任务阶段。
- **Q：采集数据如何进入训练闭环？** → 通过 manifest、验证、切片和版本化数据集进入训练，再由评测失败驱动补采。

<!-- course-full-migration:phyai:具身数采与遥操算法全栈课程-课程+答疑-be73229f -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260130-具身数采与遥操算法全栈课程（课程+答疑） · 机器人遥操作技术与实践_第一章

COURSE: ROBOTICS_TELEOP_2025
机器人遥操作技术与实践
第一章:概述与基础

1.1 遥操作技术基础
定义、架构与核心挑战
1.2 数据采集主流方法
同构映射、TCP映射与手持夹爪采集
1.3 遥操作数据介绍
数据集构成、开源数据集与格式定义
1.4 具身智能前沿模型
VLA模型
1.5 课程概览
从仿真到真机的学习路线
>
>
>
>
>
第一章:教学大纲

COURSE: ROBOTICS_TELEOP_2025
第二章:仿真环境与遥操算法调试
机器人仿真环境与数据采集实战

2.1 具身智能仿真环境介绍
仿真的意义、主流平台对比与选择
2.2 基于 MuJoCo 的机器人仿真
物理引擎基础、仿真要素、环境搭建
2.3 RoboManipBaselines 遥操作应用
数据采集、格式详解、策略训练流程
2.4 Isaac Sim 介绍
GPU加速仿真、Sim-to-Real迁移
>
>
>
>
第二章:教学大纲

COURSE: ROBOTICS_TELEOP_2025
第三章:关节同构遥操作
硬件实战与 LeRobot 框架深度解析

3.1 关节同构遥操作原理
SO-100 硬件系统与主从映射机制
3.2 LeRobot 框架介绍
架构设计、数据集标准与安装
3.3 驱动层代码详解
Feetech 电机总线、寄存器与校准
3.4 遥操作数采实战
数据流、控制脚本与质量控制
>
>
>
>
第三章:教学大纲

COURSE: ROBOTICS_TELEOP_2025
第四章:TCP映射遥操作
从手持夹爪到机器人末端的精准映射

4.1 TCP映射遥操作原理
绝对位姿 vs 增量(差分)位姿控制
4.2 自研手持夹爪 "Ringo"
复合视角硬件设计、传感器选型与组装
4.3 基于 "Ringo" 的遥操作实现
LeRobot框架改造、坐标系对齐与运动学平滑
>
>
>
第四章:教学大纲

COURSE: ROBOTICS_TELEOP_2025
第五章:更复杂的遥操作数据采集
双臂协调 · 力觉反馈 · 复杂场景

5.1 双臂遥操作数据采集
难点与主流方案 (VR, Aloha, UMI)
5.2 力反馈遥操作数据采集
意义、难点与实现架构
核心实战
双臂协调控制与六维力传感器应用
>
>
>
第五章:教学大纲

COURSE: ROBOTICS_TELEOP_2025
第六章:全身动捕方案
从人体动作到机器人全身控制

1. 光学动捕 (Optical) 2. 惯性动捕 (Inertial)
原理: 高速相机捕捉反光标记点 (Markers)。
优点: 毫米级精度,绝对定位准。
缺点: 易遮挡 (Occlusion),场地受限,昂贵。
原理: IMU 传感器测量加速度/角速度。
优点: 无视遮挡,场地无限,便携。
缺点: 存在累积漂移 (Drift),无绝对定位。
>
>
>
>
>
>
6.1 动捕系统原理:光学 vs 惯性

Teleoperation Fundamentals
1.1 遥操作技术基础

什么是遥操作 (Teleoperation)?
遥操作是指通过主端设备 (Master) 在一定距离外控制从端机
器人 (Slave) 完成任务的技术。它是人类智慧与机器能力的
延伸。
核心要素:
1. 距离 (Distance)
2. 交互 (Interaction)
3. 感知反馈 (Feedback)
1940s: Goertz 开发首个机械主从手(核工业)。
1950s: 引入电气伺服,实现力反馈。
1990s: 达芬奇手术机器人商业化。
2020s: 结合AI的具身智能数据采集(Aloha, UMI)。
>
>
>
>
1.1.1 遥操作的定义与发展

: 操作员接口,采集人类意图(位姿、力)。
: 执行机构,与环境交互。
: 数据传输链路,包含延迟与丢包。
: 保证系统稳定性与透明度。
>
>
>
>
1.1.2 经典系统架构

3D鼠标
3Dconnexion SpaceMouse。
成本低,缺乏力反馈。不灵活,
收集数据慢
触觉设备
Geomagic Touch。
高精度,有主动力反馈。
VR/外骨骼
Oculus Quest 3。
沉浸感强,适合全身映射。
主端设备 (Master Devices)

工业机械臂
协作机械臂 (Cobots)
KUKA, ABB, Fanuc
刚度高,负载大,但安全性需考量。
Franka Emika, Universal Robots, Realman
具备力矩传感器,柔顺控制,适合人机协作与数据采集。
>
>
>
>
从端设备 (Slave Robots)

通信延迟 (Time Delay) 是遥操作稳定性的最大敌人。
解决方案:
操作员感受到明显的滞后,容易诱发振荡 (Instability)。
波变量 (Wave Variables) 控制
基于模型的预测 (Smith Predictor)
无源性控制 (Passivity Control)
>
>
>
1.1.3 核心挑战:通信延迟

1.1.3 核心挑战:通信延迟
1. 波变量控制 (Wave Variables Control)
核心思想:将通信信道视为无损传输线。
文字说明:
波变量方法最初由 Niemeyer 和 Slotine 提出。传统的遥操作直接传
输速度和力信号。在有延迟的情况下,这种直接传输会破坏系统的“无
源性”(Passivity,即系统不会凭空产生能量),从而导致不稳定。
波变量控制借鉴了电力传输线的原理。它不再直接传输速度和力,而是
通过一个变换矩阵,将这些信号编码成“波变量”。
入射波携带能量从主端传向从端。
反射波携带能量从从端传回主端。
这种变换保证了无论通信延迟有多大(甚至是时变的),通信信道本身
是“无源”的,即信道不会产生额外的能量。在接收端,波变量再被解
码回速度和力信号。这种方法能极大地提高系统在延迟下的稳定性,但
代价是通常会引入一定的阻尼感,使操作手感变得有些粘稠。

1.1.3 核心挑战:通信延迟
2. 基于模型的预测:史密斯预估器 (Smith Predictor)
核心思想:利用模型预测当下,将延迟移出反馈回路。
史密斯预估器是一种经典的预测控制方法,主要用于处理具有已知固定
大延迟的过程控制。在遥操作中,它的思路是:既然我们知道存在延迟
T,那么操作员当前的指令发出后,我们不必干等T秒后的真实反馈。
我们可以建立一个本地的、没有延迟的远程机器人模型。
操作员的指令同时发给真实的远程机器人和本地模型。
快速反馈回路: 本地模型立即计算出预计的响应(如位置或力),并
立刻反馈给操作员。这样操作员感觉不到延迟。
慢速校正回路: 系统将T秒前的模型预测结果与当前时刻实际收到的真
实机器人反馈进行对比,计算出误差。
这个误差被用来校正反馈给操作员的信号,以消除模型不准确带来的偏
差。
史密斯预估器的优点是如果模型精准且延迟固定,它可以实现近乎完美
的透明度。缺点是它对模型误差和延迟时间的变化非常敏感(鲁棒性较
差)。如果实际延迟与预估延迟不符,系统性能会急剧下降甚至不稳定。

1.1.3 核心挑战:通信延迟
3. 无源性控制 (Passivity Control) - 重点指时域无源性方法
(TDPA)
核心思想:实时能量监控与耗散。
虽然波变量也是基于无源性原理,但现代文献中提到的“无源性控制”
通常指更灵活的时域无源性方法(Time Domain Passivity Approach,
TDPA)。
一个物理系统如果是稳定的,它通常是“无源”的,意味着它向外界输
出的能量不会超过其初始储存能量与外界输入能量之和。通信延迟就像
一个“虚拟能量生成器”,它会在错误的时间注入能量,导致系统变为
“有源”而不稳定。
TDPA 的工作机制如下:
无源性观测器 (Passivity Observer, PO): 在主端和从端的端口实时
计算输入和输出的能量流(通常是力和速度的乘积积分)。
如果 PO 检测到某个端口输出了过多的能量(违反了无源性条件,即系
统变得“有源”),它会发出警报。
无源性控制器 (Passivity Controller, PC): 收到警报后,PC 会激
活一个可变阻尼器(类似于一个智能刹车)。这个阻尼器会根据需要耗
散掉多余的能量,强行将系统拉回到无源状态。
TDPA 的最大优点是非常鲁棒,它不需要精确的模型,也能适应时变延
迟和丢包。缺点是当阻尼器介入时,操作员会突然感到一股阻力或顿挫
感,影响操作的流畅性。

透明度 (Transparency)
理想的遥操作如同操作员直接接触
环境。
力反馈 (Haptic)
从端接触力需准确传递回主端。
难点:传感器噪声、系统稳定性。
视觉反馈
在缺乏力反馈时,视觉是主要的感
知途径。
问题:深度感知缺失、遮挡。
1.1.3 核心挑战:力反馈与透明度

Data Collection Methodologies
1.2 遥操作数据采集主流方法

遥操作数据采集方法汇总分类,接下来我们重点介绍目前
常用的几种主流采集方法

原理: 主端与从端机械臂具有相同的运动学构型
(Kinematics)。直接将主端的关节角度映射给从端 。
优点: 无需逆运动学 (IK),无奇异点问题,动作自然流畅。 缺点: 硬件成本比较高。> >
1.2.1 关节同构映射 (Joint Mapping)
斯坦福ALOHA
(最典型同构遥操作,
除了末端其余完全相同的两对机械臂)
GELLO
(广义上的同构遥操作并不是要一模一样,而是指主臂控制具有相似尺寸和运动学
的机械手,GELLO相对于两个完全相同的昂贵机械臂来说,降低了成本)

原理: 主从构型不同。通过计算主端末端的位姿变化 (Delta
Pose),利用逆运动学 (IK) 求解从端的关节角。
特点: 硬件灵活,但易遇奇异点。
读取主端 TCP 位姿 。
坐标系转换 。
IK 求解,增量控制 。
>
>
>
1.2.2 末端TCP映射 (Heterogeneous)
VR遥操作和手持夹爪遥操作

UMI (Universal Manipulation Interface)
一种便携式、低成本的数据采集方案。不使用机械臂作为主端,
而是直接手持带有传感器的夹爪进行操作。
核心组件: 鱼眼相机 + 镜子 (实现双目视觉) + 3D打印
夹爪。
算法: SLAM 追踪手部轨迹 -> 映射到机器人动作。
优势: 极其灵活,可在户外采集,成本低 (<$500)。
>
>
>
1.2.3 手持设备采集 (UMI)

DexCap ( Scalable and Portable Mocap Data Collection System for Dexterous
Manipulation)
1.便携采集(DexCap): 开发了一套低成本便携式动捕系统,
利用“电磁手套+SLAM相机”在真实野外场景高效采集高精度
人手数据,解决了视觉遮挡和传统遥操作昂贵的问题。
2.算法迁移(DexIL): 提出了从人到机器人的迁移算法,通
过指尖对齐映射动作,并采用点云输入的 Diffusion Policy,
使机器人能忽略环境背景差异,直接复用野外采集的数据。
3.高效修正(Human-in-the-loop): 引入人在环路修正机制,
允许人类实时纠正机器人动作。实验表明,仅需约 30分钟 的
演示数据,即可让双臂灵巧手学会复杂的接触操作任务。
1.2.3 手持设备采集 (DexCap)

特性 关节同构映射 (Joint) 末端TCP映射 (Cartesian)
硬件要求 主从一致 (Strict) 灵活多样 (Flexible)
计算成本 低 (直接透传) 高 (需实时IK解算)
操作直观性 极高 (本体感强) 中等 (需手眼协调)
典型案例 ALOHA VR Controller / UMI
方法对比:同构 vs 异构

The Fuel of Embodied AI
1.3 遥操作数据介绍

一个标准的具身智能数据集通常包含以下三部分:
1. 观测 (Observation):
2. 动作 (Action):
3. 任务描述 (Language):
>
>
>
RGB图像 (多视角)
深度图 (Depth)
本体状态 (关节角等,类似动作,区别在于当前和目标 )
目标关节角/速度
末端位姿 (EE Pose)
夹爪开闭 (Gripper)
"Pick up the red apple"
>
>
>
>
>
>
>
1.3.1 数据集的构成

Open X-Embodiment (RT-X)
由 Google DeepMind 联合全球 34 个实验室发布。
意义:证明了跨机器人形态的策略泛化是可行的。
22+
机器人类型
1M+
轨迹片段
527
技能任务
1.3.2 主流开源数据集:RT-X

• 迄今为止最大的开源真实机器人数据集Open X-Embodiment
Dataset。包含22个机器人的1M+真实轨迹,从单机械臂到双手机器
人、四足机器人。
1.3.2 主流开源数据集:RT-X

RoboSet
Google 发布。包含大量生活场景
物体操作数据。
AGIWorld
侧重于长程任务和复杂逻辑。包含
大量仿真与真机数据。
RH20T
包含20种不同材质和刚度的物体操
作。侧重于接触富集的任务。
其他主流数据集

为了训练 VLA 模型,必须统一数据格式。目前主流趋势是向
Hugging Face 的 LeRobot 格式靠拢。
: 存储大规模数组数据的标准容器。
: 强制统一键名 (observation.state, action)。
: 按时间块存储,利于 Diffusion Policy 训练。
Standardization
Raw Data → ReplayBuffer → Model
>
>
>
1.3.3 如何确定数据集格式

VLA
1.4 具身智能前沿模型

Vision-Language-Action
将机器人控制建模为动作生成问题。
代表模型: RT-2, RT-1, Octo,π0,RDT等
图像 + 文本指令 ("Put the apple in the bowl")
Transformer 处理多模态 Token。
动作 (例如x, y, z, r, p, y, gripper)。
>
>
>
1.4.1 VLA 模型解析
常见的VLA模型范式

Vision-Language-Action
Vision-Language-Action (VLA) 模型是一个统一的范式,用
于将多模态感知(视觉、语言)映射到可执行的机器人行为
图像 + 文本指令 ("Put the apple in the bowl")
Transformer 处理多模态 Token。
动作 (例如x, y, z, r, p, y, gripper)。
>
>
>
1.4.2 常见VLA 模型及分类
�VLA 模型结构化分类

1.4.2 常见VLA 模型及分类
1. 2D 视觉作为输入 (2D Vision as Input)
大多数 VLA 模型依赖来自 RGB 摄像头的 2D 图像作为主要感知流。
A. 模型导向方法 (Model-oriented Approaches)
侧重于架构创新,重新设计 VLA 模型的内部结构以增强推理能力和任务适应
性。
类别 描述 代表工作 (e.g.)
Non-LLM-based VLA
早期方法,直接将视觉和语言映射到低级动作,
通常通过序列建模或语言条件策略。受限于缺
乏大规模语义先验。
RT-1 [143], VIMA
[101], HULC [731],
Octo [768]
LLM/VLM-based VLA
将大型语言模型/视觉语言模型嵌入到控制流程
中,利用其 Web 规模的广阔先验知识。挑战
在于弥合语义到运动 (semantic-to-motor) 的差
距。
R T - 2  [ 1 2 ] ,
OpenVLA [13],
RoboFlamingo
[784], π0/π0.5
[782, 783]
Latent Learning for
VLA
将轨迹压缩成潜在变量或离散令牌,以降低动
作空间复杂性并稳定训练,实现符号意图与运
动细节的解耦。
MemoryVLA [797],
VQ-VLA [799],
DeeR-VLA [801]
Hierarchical VLA
将控制明确地结构化为原语、路径点或高级技
能,适用于长周期和组合任务。增加了可解释
性,但引入了子目标规范和仲裁的难度。
HiRobot [802],
PIVOT-R [804],
RT-H [805]
Dual-/Multi-system
VLA
借鉴认知科学中的快慢系统,将响应式控制分
配给快速流(System 1),将深思熟虑的规划
保留给慢速流( S y s t e m   2,通常是大型
VLM)。
DP-VLA [806],
RationalVLA [808],
TriVLA [809], LCB
[814]

1.4.2 常见VLA 模型及分类
B. 模型无关策略 (Model-agnostic Strategies)
不修改模型底层架构,而是通过改进推理、训练或辅助监督来增强性能、可
靠性和效率。
类别 描述 代表工作 (e.g.)
I n f e r e n c e - t i m e
Optimization
在推理时通过投票、采样或校准等策略优化动作选择,
无需重新训练即可增强鲁棒性。
VOTE [815], RoboMonkey
[816], CronusVLA [817]
Reinforcement Learning
and Post-training
通过交互式微调,利用模拟或真实世界的反馈来适应
预训练的 VLA,增强其在分布偏移下的鲁棒性。
VLA-RL [446], RIPT-VLA
[445], ConRFT [447],
VLA-RFT [830]
Learning with Auxiliary
Tasks
提供额外监督,如思维链模块或从演示中提取目标,
以丰富推理能力、延长推理视野并增强决策步骤的透
明度。
ECoT [831], CoT-VLA
[792], TraceVLA [832],
DreamVLA [833]
Efficiency
通过轻量级架构、自适应计算(如 Token 重用、动态
跳层)和动作压缩等方式,降低推理成本和内存占用,
实现实时部署。
SmolVLA [853], TinyVLA
[857], VLA-Cache [861],
FlashVLA [854]
Robustness 增强 VLA 的安全性和可靠性,包括安全对齐目标、故 障检测和对环境杂乱的抵抗力。 SAFE [865], SwitchVLA [866], FAIL-Detect [537], BYOVLA [868]
Long-horizon and Complex
Tasks
专注于增强稳定性和记忆力,以支持在扩展序列上的
推理,解决在长时间执行中维持可靠性的挑战。
LongVLA [869], LoHoVLA
[870], AgenticRobot [871]

1.4.2 常见VLA 模型及分类
2. 3D 视觉作为输入 (3D Vision as Input)
3D 表征为接触式操作和长周期规划提供了更丰富的空间基础,旨在弥合 2D
VLM 缺乏内在 3D 理解的不足。
A. 模型导向方法 (Model-oriented Approaches)
通过整合明确的 3D 感知、空间推理和预测模型来扩展 VLA 架构。
类别 描述 代表工作 (e.g.)
3D Embedding and Fusion 将 3D 感知数据(如点云、深度、体素)与 2D 视 觉-语言特征融合,捕获操作所需的精细空间结构。
SpatialVLA
[872], 3D-
CAVLA [873],
V o x A c t - B
[876], FP3
[875]
Spatial Alignment and Multi-
view Guidance
通过显式的空间对齐来解决遮挡和视点模糊问题,
通常通过预测不同视角的特征热图或优化任务感知
视点规划来实现。
B r i d g e V L A
[ 8 8 0 ] ,
Learning to
See and Act
[881]
3 D  W o r l d  M o d e l s  a n d
Prediction
将预测建模集成到 3D VLA 中,以支持长周期推理,
例如使用语言指导下的点云扩散来预测未来状态。
Evo-0 [882],
G r a p h C o T -
V L A   [ 8 8 3 ] ,
ChainedDiffus
er [884]

1.4.2 常见VLA 模型及分类
B. 模型无关策略 (Model-agnostic Strategies)
针对 3D VLA 的模型无关增强目前较少,主要集中在推理时的任务感知视点
规划或候选动作可行性检查。
Task-aware view planning (任务感知视点规划): e.g., TAVP [881]
总结:VLA 研究趋势正在从直接的端到端策略发展到利用 LLM/VLM 先验、
潜在结构和分层/多系统设计的架构。同时,模型无关技术在优化、鲁棒性
和效率方面进行补充,共同推动 VLA 迈向可扩展、鲁棒且通用的机器人智能。

商业VLA模型方案
技术现状
智元GO1:引入潜在动作模块,有效利用人类视频训练模型,降低数据成本,缺点提高模型复杂度,实时性低下
PhysicalAI pi0:典型快慢大小脑模型,统一动作空间实现一定范围内跨本体,缺乏底层控制规划,作业抖动停顿
pi0
智元
潜在动作规划模型LP:可以直
接被人类技能视频数据集端到
端的训练
三阶段训练法:
1、人类视频技能预训练
2、机器人操作数据集预训练
3、对LP有监督微调
4、Action Expert监督微调
通过多层感知机映射,
统一跨本体动作空间
流匹配动作专家:实现50Hz
高频模型控制

意义 局限
泛化能力强:能处理未见过的指令和物体。
语义理解:通过 LLM 继承了常识推理能力。
统一架构:One Model for All Robots。
推理速度慢:大模型难以达到 50Hz 控制频率。
数据饥渴:需要海量的高质量机器人数据。
精度问题:Token化可能导致动作精度损失。
1.4.3 VLA 模型的意义与局限
任何强大的VLA模型都需要足够的数据去做预训练和微
调,而真实数据又格外重要,遥操作的意义就在于解决
真实数据采集的问题

互联网视觉语言预训练 专家视觉语言知识微调 人类操作数据集微调
互联网视频语义预训练
说明书专家文
档知识输入
从人类视频构
建技能库
动作后处理规
划控制
人类原始视频操作数据采集
主从力反馈遥操作数据采集
人类手持夹爪数据采集
045
具身模型-多样化数据集来源,满足VLA模型大体量数据训练需求

仿真环境
MuJoCo环境
仿真数据采集
实机采集
SO-100 & Ringo
数据采集
数据工程
LeRobot 框架
数据采集与清洗
1.5 本课程概览与收获

Q & A
First Chapter Completed.
Review
Materials
Prepare for
Lab

<!-- course-full-migration:phyai:具身数采与遥操算法全栈课程-课程+答疑-1f476ff9 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260130-具身数采与遥操算法全栈课程（课程+答疑） · 机器人遥操作技术与实践_第三章

COURSE: ROBOTICS_TELEOP_2025
第三章:关节同构遥操作
硬件实战与 LeRobot 框架深度解析

3.1 关节同构遥操作原理
SO-100 硬件系统与主从映射机制
3.2 LeRobot 框架介绍
架构设计、数据集标准与安装
3.3 驱动层代码详解
Feetech 电机总线、寄存器与校准
3.4 遥操作数采实战
数据流、控制脚本与质量控制
>
>
>
>
第三章:教学大纲

Joint-Space Homogeneous Teleoperation
3.1 关节同构遥操作原理

核心思想:主端 (Leader) 和从端 (Follower) 机械臂具有相同
的运动学结构。
通过直接映射各关节角度,实现实时的运动复制,无需复杂的
逆运动学 (IK) 求解。
Leader Angles (θ_L)
↓ Direct Mapping
Follower Angles (θ_F)
3.1.1 什么是关节同构遥操作?

设主端机械臂有 个关节,其关节角度向量为:
从端机械臂的目标关节角度:
理想映射关系:
数学表达

SO-ARM100 是专为机器人学习设计的低成本开源机械臂。
参数 规格
自由度 6 DOF + 1 夹爪
核心电机 Feetech STS3215
通信协议 TTL 串口总线
分辨率 4096 步/圈 (0.088°)
3.1.2 SO-100 硬件系统

主端 (Leader)
从端 (Follower)
移除内部齿轮: 极大降低操作阻力,实现丝滑手感
仅作传感器: 利用磁编码器读取人手操作的角度。
被动运动: 由人手直接驱动。
保留齿轮箱: 提供完整的减速比和力矩。
作为执行器: 通过 PID 控制追踪目标角度。
主动运动: 由电机驱动执行任务。
>
>
>
>
>
>
3.1.3 主从臂的关键区别

优势 局限
实现简单: 0算力消耗,无 IK 解算。
低延迟: 动作响应极快 (< 20ms)。
直观: "所动即所得",无需大脑坐标转换。
数据质量: 采集的数据天然平滑且对齐。
硬件刚需: 必须两台结构完全一致的机械臂。
成本翻倍: 需要购买双倍硬件。
空间限制: 主从工作空间必须 1:1 映射。
>
>
>
>
>
>
>
3.1.4 优势与局限

Hugging Face Robotics Framework
3.2 基于 LeRobot 框架的关节同构遥操
作

Hugging Face 推出的开源机器人学习框架,旨在打通从数据到模型的全流程。
数据采集
策略训练
(ACT/Diffusion)
真机部署
3.2.1 LeRobot 框架定位

核心模块架构
lerobot/ 项目的核心代码库。
lerobot/common/datasets/ 负责处理和组织数据集的模块,支持 Parquet 和 Video 格式。
lerobot/robot_devices/ 硬件设备的抽象层。
lerobot/robot_devices/motors/ 具体的电机驱动实现(如 feetech, dynamixel)。
lerobot/robots/ 定义不同机器人配置的模块(如 so100, aloha)。
lerobot/policies/ 实现了主要的控制策略和算法(如 ACT, Diffusion)。
lerobot/cameras/ 相机设备的驱动和接口(如 opencv, realsense)。
scripts/ 包含常用的工具和执行脚本。
scripts/control_robot.py 核心操作脚本,用于数据采集和机器人 遥操作。
scripts/train.py 用于模型训练的脚本。
版本更新很快,框架会有变化,大概了解基本逻辑即可

模块化
硬件驱动解耦,通过 Config 文件
灵活组合不同品牌电机与相机。
标准化
统一的数据集格式,支持
Hugging Face Hub 云端存储与版
本管理。
端到端
从数据采集到模型训练和评估的完
整闭环,无需切换工具链。
设计理念

分块存储 (Chunking): 优化大规模数据读写。
Parquet: 列式存储,高效查询与压缩。
视频分离: 图像以 MP4 格式存储,显著减小体积。
>
>
>
3.2.2 LeRobot 数据集结构
目录/文件 描述 位置
dataset_repo/ 数据集仓库的根目录。 根目录
info.json 包含数据集的定义和元信息。 根目录
tasks.jsonl 包含用于描述每个 episode 的语 言任务描述。 根目录
data/ 存储所有实际数据的目录。 根目录
data/stats.json 记录用于数据归一化的统计量。 data/ 下
data/chunk-000/ 一个数据分块目录。 data/ 下
data/chunk-
000/episode_000000.parquet
包含一个 episode 的轨迹数据
(通常是传感器读数、动作等)。 chunk-000/ 下
data/meta/ 存储额外的元数据文件。 data/ 下
data/videos/chunk-000/ 存储与 chunk-000 对应的视频 数据分块。 data/videos/ 下
data/videos/chunk-
000/observation.images.laptop/
存储特定观察源(例如笔记本相
机的图像)的视频。 视频分块下
data/videos/chunk-
000/.../episode_000000.mp4
对应 episode_000000.parquet
的视频文件。 相机目录

数据集元数据 (info.json)
字段 值/类型 描述
robot_type robot_type robot_type
fps 30 帧率,表示数据(尤其是视频或状态)是以每秒 30 帧的速度记录的。
features Object 定义了数据集中的所有核心特征(Observations 和 Actions)。
features.observa
tion.state Object 机器人状态的特征定义。
dtype "float32" 状态数据的数据类型。
shape [6] 状态向量的维度,表示机器人状态由 6 个浮点数组成。
names
["shoulder_pan",
"shoulder_lift", ...] 状态向量中每个元素的语义名称(如关节角度或位置)。
features.action Object 机器人动作的特征定义。
dtype "float32" 动作数据的数据类型。
shape [6] 动作向量的维度,表示机器人动作由 6 个浮点数组成。
names
["shoulder_pan",
"shoulder_lift", ...] 动作向量中每个元素的语义名称,通常对应于状态中的关节。
features.observa
tion.images.lapto
p Object
图像观察(来自笔记本相机)的特征定义。
dtype "video" 表明该观察类型是视频格式。
shape [488, 640, 3]
视频帧的维度,表示分辨率为 488 x 640 像素,具有 3 个颜色通道
(RGB)。

字段名 (Key) 类型 说明
float32 全局时间戳 (秒)
float32[6] 从端 实际关节角度 (Current)
float32[6] 主端 指令角度 (Target)
int64 当前集数 ID
state字段代表机器人当前在哪里,action 字段代表期望机器人去哪里
从臂跟随主臂运动,因此主臂采集的关节角度就是期望的位置,而从臂的关节角度就是当前的位置,模型训练的效果是从臂根据当前的关节角度和
环境(RGB等)能够输出序列的关节角度来完成任务(主臂通过人操作完成任务)
核心数据字段

↓
↓
Application Layer
ManipulatorRobot (统一控制接口)
Driver Layer
FeetechMotorsBus (总线管理、读写队列)
Physical Layer
USB-TTL Serial (scservo_sdk)
3.2.3 SO-100 驱动架构
硬件接口:电机总线通信( FeetechMotorsBus )
封装了与 Feetech 伺服电机的底层通信协议,通过读写寄存器表实现
对电机状态的查询与控制。

3.2.4 主要控制代码架构总览
本系统通过一个统一的主控脚本,协调硬件接口、校准、遥操作和数据录制等多个核心模块,
构成一个完整的机器人控制与数据采集闭环。

工作模式 1:校准系统(Calibration)
将电机的原始脉冲值(0-4096)经过偏移、反向和归一化处理,精确映射为标准角度单位(度)。

工作模式 2:遥操作控制循环(Teleoperation)
实时执行遥操作指令,通过时间戳匹配数据,并在满足条件时保存或重置环境

遥操作循环内核:主从臂数据同步

工作模式 3:离线数据录制(Recording)
负责批量数据采集,循环录制指定数量的 Episodes 并保存。

1. Connect
连接主从臂,检查校准。
2. Warmup
遥操作预热,操作员寻找手感。
3. Record
循环采集:Reset -> Task ->
Save。
4. Export
保存为 Parquet,上传 HF Hub。
遥操作数采简化全流程

启动采集命令
键盘控制录制逻辑
按键 功能
(右箭头) 提前结束当前 Episode (成功)
(左箭头) 放弃当前 Episode 并重录 (失败)
完全退出采集
实战命令与快捷键

SO100 遥操作数据采集
代码解析
从命令行入口到电机/相机底层驱动
逐层剖析 LeRobot 框架下的完整工作流

目录概览
1. 入口与配置
2. 机器人初始化
3. 电机驱动 (Feetech)
4. 相机驱动 (OpenCV)
5. 遥操作主循环
6. 数据集构建
7. 视频编码进程
8. 总结与架构

1. 命令入口与参数解析 control_robot.py
参数详解
参数 含义
robot.type 指定硬件为 SO100
control.type record 进入录制模式
fps 控制频率 30Hz
single_task 任务的自然语言描述
num_episodes 录制总条数 (10条)
warmup_time_s 倒计时预热 (2秒)
episode_time_s 单次采集时长 (10秒)

1.2 脚本入口函数逻辑
核心逻辑解析
参数解析: @parser.wrap() 使用 Draccus 库将
命令行参数自动映射为 Config 对象。
工厂模式: make_robot_from_config 解耦了具
体的机器人实现,支持 Koch, Aloha, SO100 等
多种构型。
任务分发: 根据 control.type 决定运行模式(校
准、遥操作、录制或回放)。
上下文管理: 确保无论程序如何退出,最后都
执行 disconnect() 释放串口和摄像头。
•
•
•
•

2. 机器人配置定义 configs.py
硬件拓扑结构
SO100 采用典型的 Leader-Follower 遥操作架构:
Leader (主臂): 操作员手持端,只读模式。
Follower (从臂): 执行端,接收 Leader 的位置指令。
Feetech Bus: 所有的关节使用 STS3215 总线舵机,通过 USB 串口 (/dev/tty...) 通
信。每个电机有唯一的 ID。
Vision: 配置了双目相机,分别命名为 laptop 和 phone,分辨率 640x480 @
30fps。
•
•
•
•

2.1 机器人实例化与初始化 manipulator.py
初始化阶段
在 __init__ 阶段,代码主要完成对象图的构建,
此时不会尝试打开串口或摄像头,避免在配置检
查阶段报错。
make_motors_buses_from_configs 会根据配置
生成 FeetechMotorsBus 实例,为后续的硬件交
互做准备。

3. 硬件连接全流程 connect()
连接步骤详解
1. 建立通信: 打开 USB 串口,握手确认舵机在
线。
2. 安全保护: 先禁用力矩,防止电机在上电瞬间
因参数未就绪而乱动。
3. 校准映射: 加载 JSON 校准文件,将电机原始
值 (0-4096) 映射为物理角度。
4. 硬件预设: 写入 PID 和加速度限制。
5. 使能动力: 只有从臂需要输出力矩,主臂由人
手拖动。

3.1 SO100 硬件预设 set_so100_robot_preset
参数调优逻辑
参数 设定 值 目的
Mode 0 设置为位置闭环控制模式。
P_Coefficient 16
比例增益。默认32,降低至
16使手臂变"软",减少机械
抖动。
I_Coefficient 0 积分增益。设为0消除静态误 差累积。
Acceleration 254 最大值。让从臂能以最快速 度跟随主臂的突变动作。

4. 录制功能入口 record()
流程概览
record 函数是数据采集的指挥中心:
Dataset: 初始化文件系统结构,准备 HDF5 和
视频写入进程。
Warmup: 给操作员 2 秒时间调整姿势,并让机
器人移动到初始位置。
Safe Disconnect: 装饰器保证异常发生时安全
停机。
•
•
•

4.1 Episode 录制循环
状态管理
循环处理每个 Episode 的生命周期:
record_episode: 阻塞执行 10 秒的采集。
reset_environment: 录制间隙,让机械臂复位,
操作员休息。
Rerecord: 检测键盘事件,如果操作失误,清
除缓存重来。
Save: 成功录制后,将内存中的 Buffer 写入磁
盘。
•
•
•
•

5. 控制循环核心 control_loop()
核心逻辑
这是整个系统的“心脏”,必须严格保证 30Hz
(33.33ms) 的周期。
teleop_step: 完成硬件交互。
add_frame: 将数据字典存入 RAM 列表,尚未
写盘。
busy_wait: 使用空转等待而非 sleep,以获得
微秒级的时间精度,防止时间漂移。
•
•
•

5.1 遥操作单步逻辑 teleop_step()
数据流向
每个周期内,数据在硬件间流动:
注意:Observation 使用的是 Follower 的实际位置,而
非 Leader 的指令位置,这反映了真实的物理状态。
1. Human Input: 操作员移动主臂。
2. Leader Read: 获取主臂 6 个关节角度。
3. Control: 将角度直接作为目标值发给从臂。
4. Feedback: 读取从臂实际执行的角度 (State)。
5. Vision: 获取当前帧 (Image)。

6. 电机驱动:内存表 feetech.py
底层原理
Feetech 串行总线舵机通过读写内存寄存器进行控制。
Goal_Position (42): 2字节。写入此地址控制舵机转动。
Present_Position (56): 2字节。读取此地址获取当前角度。
Torque_Enable (40): 1字节。写入 0 释放电机,写入 1 锁定电机。
•
•
•

6.1 电机连接实现
SDK 集成
代码封装了 scservo_sdk:
PortHandler: 管理物理层串口通信 (TTY/COM)。
PacketHandler: 处理协议层,负责数据包的组
装与校验 (Checksum)。
Baudrate: 默认使用 1Mbps 高速波特率以满足
30Hz 6自由度的高频控制。
•
•
•

6.2 批量读取优化 GroupSyncRead
性能关键点
为了在 33ms 内完成所有操作,必须使用同步读
写指令:
GroupSyncRead 发送一个数据包,所有 ID 匹配
的舵机依次返回状态。如果使用循环单独读取 6
个舵机,USB 通信延迟将导致总耗时超过 30ms,
无法维持控制频率。

6.3 批量写入实现 GroupSyncWrite
同步控制
Sync Write: 这是一个广播指令。所有舵机收到
指令后,会等待指令包结束,然后同时开始动
作。
优势: 保证了机械臂 6 个关节动作的协调性,
避免了逐个控制导致的“毛毛虫”式动作延迟。
Bytes转换: 必须将 Python 的 int/float 转换为
低字节序 (Little-Endian) 的字节流。
•
•
•

7. 相机驱动:连接 opencv.py
OpenCV 配置细节
VideoCapture: 标准的 OpenCV 接口。
Linux Path: 在 Linux 下明确指定 /dev/videoX
路径。
Prop Set: 必须显式设置分辨率和 FPS,否则相
机可能回退到默认低质模式。
Verification: 设置后立即回读参数,确保硬件
支持该配置,这是工业级代码的健壮性体现。
•
•
•
•

7.1 异步图像读取 (Async Read)
为什么需要异步?
cv2.read() 是一个阻塞操作,耗时取决于 USB 带
宽和曝光时间,可能波动很大 (10ms - 50ms)。
如果在主控制循环中直接调用,会导致控制频率
抖动。解决方案是开启守护线程持续抓取最新帧,
主循环只负责从内存取最后一帧,实现零等待。

8. 数据集构建 lerobot_dataset.py
HuggingFace 数据集格式
LeRobot 使用标准化的目录结构,便于分享到 HF
Hub:
meta.json: 描述数据结构、传感器类型和编码
方式。
videos/: 存储 mp4 文件。
data.hdf5: 存储低维状态向量 (State/Action)。
•
•
•

8.1 添加数据帧
Buffer 机制
为了不影响采集时的实时性 (30Hz),add_frame
不进行任何磁盘 IO 操作。
所有数据仅仅是追加到内存列表
self.episode_buffer 中。只有当一个 Episode (10
秒) 结束后,才会触发批量保存。

8.2 保存 Episode (IO 落盘)
多模态存储策略
HDF5: 适合存储稠密的数值矩阵,读取速度快,
支持压缩。
MP4 (H.264): 图像数据量巨大,如果存为 PNG
图片序列会占用大量空间且 IO 缓慢。使用视
频编码可以将体积压缩 90% 以上。
Queue: 视频编码计算量大,必须移出主线程。
•
•
•

8.3 视频编码进程 video_utils.py
多进程优化
Python 的 GIL (全局解释器锁) 限制了多线程的
CPU 密集型任务性能。视频编码是典型的 CPU 密
集型任务。
LeRobot 使用 multiprocessing.Queue 将图像数
据发送到完全独立的 Python 进程中进行编码,
确保主控进程的 30Hz 定时器不受任何干扰。

总结:全链路数据流

Q & A
Chapter 3 Completed.
关节同构:最高效率的遥操作方案,适合 SO-100 这类低
成本机械臂。
LeRobot: 强大的基础设施,解决了数据格式混乱和驱动
碎片化的问题。
核心技能: 电机校准、数据录制脚本的使用以及数据质量
的把控。
>
>
>
本章小结 & Q&A

<!-- course-full-migration:phyai:具身数采与遥操算法全栈课程-课程+答疑-47a873dc -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260130-具身数采与遥操算法全栈课程（课程+答疑） · 机器人遥操作技术与实践_第二章

COURSE: ROBOTICS_TELEOP_2025
第二章:仿真环境与遥操算法调试
机器人仿真环境与数据采集实战

2.1 具身智能仿真环境介绍
仿真的意义、主流平台对比与选择
2.2 基于 MuJoCo 的机器人仿真
物理引擎基础、仿真要素、环境搭建
2.3 RoboManipBaselines 遥操作应用
数据采集、格式详解、策略训练流程
2.4 Isaac Sim 介绍
GPU加速仿真、Sim-to-Real迁移
>
>
>
>
第二章:教学大纲

Simulation Environments for Embodied AI
2.1 具身智能仿真环境介绍

安全性与成本控制
真实机器人实验存在碰撞风险,硬件昂贵且维护成本高。
仿真提供了零风险的试错空间。
数据采集效率
模仿学习需要海量数据。仿真环境支持多进程并行运行,
可将采集速度提升数倍至数百倍。
2.1.1 仿真的核心价值 (1/2)

算法快速迭代
支持一键重置环境,精确控制光照、物体位置等变量,便
于进行消融实验和Debug。
Sim-to-Real 迁移
通过域随机化 (Domain Randomization) 技术,在仿真中训
练鲁棒策略,最终部署到真机。
2.1.1 仿真的核心价值 (2/2)

2.1.2 仿真平台概览
年份 仿真环境 建模 物理系统 对象属性 控制器 动作能力
2016 DeepMind Lab 虚拟 - - Python、虚拟机器人控制器 导航
2017 AI2-THOR 虚拟 基础 多状态交互 Python、虚拟机器人控制器 导航,元动作
2018 CHALET 虚拟 基础 多状态交互 Python 导航,元动作
2018 VirtualHome 虚拟 - 多状态交互 虚拟机器人控制器 导航,元动作
2019 VRKitchen 虚拟 基础 多状态交互 Python、虚拟现实控制器 导航,元动作,人机交互
2019 Habitat-Sim 真实 - - - 导航
2019 iGibson 真实 基础 单状态交互 Python、虚拟机器人控制器 导航,元动作
2020 SAPIEN 虚拟 基础 多状态交互 Python、虚拟机器人控制器 导航,元动作
2020 Mujoco 虚拟 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器 导航,元动作,人机交互
2021 Robohive 虚拟 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器、空间鼠标 元动作,人机交互
2021 Robomimic 虚拟 高级 多状态交互 Python、虚拟机器人控制器 元动作,人机交互
2021 Nvidia Issac 真实 高级 多状态交互 Python、虚拟机器人控制器、虚拟现实控制器、空间鼠标 导航,元动作,人机交互

MuJoCo (DeepMind) Isaac Sim (NVIDIA)
特点: 高精度接触动力学,CPU计算效率极高。
优势: 学术界首选标准,支持柔性物体,完全开源免费。
适用: 模仿学习,强化学习算法研究,学术论文。
特点: 基于PhysX引擎,GPU加速,光线追踪逼真渲染。
优势: 支持数千个环境并行,Sim2Real视觉表现极佳。
适用: 工业应用,大规模强化学习,视觉感知训练。
>
>
>
>
>
>
2.1.2 主流仿真环境:MuJoCo vs Isaac Sim

平台 特点 适用场景
开源免费,轻量级,Python接口友好,易安装 教学入门,快速原型验证
与 ROS/ROS2 深度集成,传感器插件丰富 ROS 系统开发,移动机器人
图形界面友好,支持多语言脚本 (Lua, Python) 教育,复杂机构验证
本次课程选择: MuJoCo (学术标准) + Isaac Sim (工业趋势)
2.1.2 其他推荐的仿真平台

Multi-Joint dynamics with Contact
2.2 基于 MuJoCo 的机器人仿真

2.2.1 MuJoCo 物理引擎基础
接触动力学: 基于凸优
化的软/硬接触求解器,
稳定且快速。
>
广义坐标: 使用最小坐
标系表示关节系统,避
免数值漂移。
>
传感器: 内置力/力矩、
触觉、IMU、RGB-D相
机等。
>
柔性仿真: 原生支持绳
索、布料、软体变形仿
真。
>

2.2.1 MuJoCo 物理引擎基础
接触动力学: 基于凸优化的软/硬接触求解器,稳定且快速。
实现 MuJoCo 的这些功能通常通过编写 MJCF (XML) 模型文件来定义物理属性,
并使用 Python (mujoco-py 或官方 mujoco 库) 进行仿真控制。
在 MJCF 中,你可以通过 option 标签调整全局求解器,
或者在 geom 中定义摩擦力和接触属性。
<mujoco>
<option integrator="RK4" gravity="0 0 -9.81"/>
<worldbody>
<geom name="floor" type="plane" size="0 0 .05" rgba=".8 .8 .8 1"
friction="1 0.005 0.0001"/>
<body name="box" pos="0 0 1">
<joint type="free"/> <geom type="box" size=".1 .1 .1" rgba="0 1 0
1" mass="1"/>
bodies>
</worldbody>
</mujoco>

2.2.1 MuJoCo 物理引擎基础
广义坐标: 使用最小坐标系表示关节系统,避免数值漂移。
MuJoCo 使用最小坐标表示法,这意味着你定义的每一个 joint 直接对应状态向量
中的一个维度,避免了冗余。
import mujoco
model = mujoco.MjModel.from_xml_path('model.xml')
data = mujoco.MjData(model)
# 广义坐标位置 qpos 和速度 qvel
# 如果是一个 6 自由度的机械臂,data.qpos 的长度就是 6
print(f"当前广义坐标状态: {data.qpos}")
# 通过施加广义力(力矩)来驱动关节
data.ctrl[0] = 0.5  # 向第一个关节施加 0.5 N.m 的力矩

2.2.1 MuJoCo 物理引擎基础
柔性仿真: 原生支持绳索、布料、软体变形仿真。
MuJoCo 支持 composite 标签来创建绳索、布料等软体结构。
<mujoco>
<extension>
<plugin plugin="mujoco.elasticity.solid"/>
</extension>
<worldbody>
<light pos="0 0 2"/>
<geom type="plane" size="1 1 .01" rgba=".8 .8 .8 1"/>
<composite type="cloth" count="10 10 1"
spacing="0.05" pos="0 0 0.5">
<pin coord="0 0"/>
<pin coord="9 0"/>
<geom type="sphere" size="0.01" rgba="0 0.7 0.7
1" mass="0.01"/>
</composite>
</worldbody>
</mujoco>
XML 定义:
下面的 XML 代码展示了如何在仿真中创建一个 10x10 颗粒的布料。
类型 说明 常见用途
Rope (绳索) 一维排列的粒子,具有拉伸和弯曲约束。 电缆、手术线、吊绳。
Cloth (布料) 二维网格排列的粒子。 窗帘、桌布、衣物。
Box/Sphere (软体) 三维填充的粒子结构。 海绵、人体组织、解剖模型。

真实环境配置 仿真环境配置
2.2.1 MuJoCo 物理引擎基础
传感器: 内置力/力矩、触觉、IMU、RGB-D相机等。
传感器定义在 sensor 标签内,可以在仿真循环中实时提取数据。<worldbody>
<camera name="eye_in_hand" pos="0.05 0 0.1" euler="0 0.78 0"
fovy="45" />
</worldbody>
XML 定义:
下面的 XML 代码展示了如何在仿真中创建一个RGB相机。
import mujoco
import numpy as np
# 初始化模型和渲染器
model = mujoco.MjModel.from_xml_path('robot.xml')
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)
# 在仿真循环中获取图像
mujoco.mj_step(model, data)
renderer.update_scene(data, camera="eye_in_hand")
rgb_array = renderer.render()  # 返回一个 (480, 640, 3) 的 numpy 数组
# 此时 rgb_array 就可以输入到你的深度学习模型(如 YOLO 或 VLM)中
了
Python 提取数据
提取 RGB 数据需要调用渲染器(Renderer)。

环境 (Environment)
定义物理世界的属性。
2.2.2 仿真要素:环境与任务
MuJoCo 实现要点:
•物理参数:在 <option> 标签中设置 gravity(重力)、
timestep(仿真步长)。
•场景元素:通过 <worldbody> 定义地面、光照(<light>)
以及机器人本体(如你图片中的机械臂模型)。
•相机配置:在 XML 中定义 <camera>,包含位置(pos)、
朝向(quat)和视角(fovy)。
import mujoco
import mujoco.viewer
# 加载环境模型 (对应图片左侧的物理参数、场景元素)
model = mujoco.MjModel.from_xml_path('robot_scene.xml')
data = mujoco.MjData(model)
# 物理参数示例:获取重力
print(f"当前重力设定: {model.opt.gravity}")
# 相机内参/配置 (对应图片中的相机配置)
# 可以通过渲染器获取当前视角的像素数据
renderer = mujoco.Renderer(model)

任务 (Task)
定义智能体需要完成的目标。
2.2.2 仿真要素:环境与任务
• 目标状态:在代码中实时计算物体的 xpos(位置)或
xquat(姿态),并与目标值对比。
• 奖励函数:这是强化学习的核心。你需要根据机械臂
末端与目标的距离、消耗的能量等编写数学公式。
• 典型任务:图片中提到的 Pick-Place(抓取放置)在
MuJoCo 中表现为对物体施加接触力并移动到特定坐
标。
如果说环境是静态的,任务就是动态的逻辑和评估标准。
它通常在 Python 的 step 循环中实现。
def compute_reward(data, target_pos):
# 1. 获取物体当前位置 (目标状态)
object_pos = data.geom('cube').xpos
# 2. 计算奖励函数 (Reward Function)
# 距离目标越近,奖励越高
distance = np.linalg.norm(object_pos - target_pos)
reward = -distance
# 3. 判断任务是否结束 (Typical Tasks: Insertion/Assembly)
done = True if distance < 0.01 else False
return reward, done
# 仿真循环
while data.time < 10.0:
# 执行控制指令
data.ctrl[:] = my_controller_output
# 物理步进 (仿真步进)
mujoco.mj_step(model, data)
# 计算任务进度
current_reward, is_finished = compute_reward(data, [0.5, 0.5, 0])

观测空间 (Observation)
本体感知 (Proprioception):
外部感知 (Exteroception):
动作空间 (Action)
关节空间控制:
笛卡尔空间控制:
2.2.2 观测空间与动作空间
要素 在 MuJoCo 中的位置 操作
环境 (Env) .xml 模型文件 搭建场景、配置传感器
状态 (State) data.qpos, data.qvel 从 data 中读取机器人位置、速度
动作 (Action) data.ctrl 向执行器输入扭矩或位置指令
任务 (Task) Python 奖励逻辑 编写 reward = f(state) 函数

The All-in-One Robot Learning Framework
2.3 基于 RoboManipBaselines 的遥操作

由 AIST 开发的开源机器人操作学习框架,集成了主流算法与
环境。
多策略支持: ACT, Diffusion Policy, 3D Diffusion, Flow Policy。
多机器人: UR5e, xArm7, ALOHA, Unitree G1。
全流程: 采集 -> 格式转换 -> 训练 -> 评估。
>
>
>
2.3.1 RoboManipBaselines (RMB) 介绍
机器人本体
模仿学习策略

2.3.2 开源数据集与格式
UR5e (# Demo 30)
Dataset Environment Operation method # Demo
MujocoUR5eCable_Dataset30 MujocoUR5eCable SpaceMouse 30
MujocoUR5eRing_Dataset30 MujocoUR5eRing SpaceMouse 30
MujocoUR5eParticle_Dataset30 MujocoUR5eParticle SpaceMouse 30
MujocoUR5eCloth_Dataset30 MujocoUR5eCloth SpaceMouse 30
MujocoUR5eDoor_Dataset30 MujocoUR5eDoor SpaceMouse 30
MujocoUR5eToolbox_Dataset30 MujocoUR5eToolbox SpaceMouse 30
MujocoUR5eCabinetSlide_Dataset30 MujocoUR5eCabinet SpaceMouse 30
MujocoUR5eCabinetHinge_Dataset30 MujocoUR5eCabinet SpaceMouse 30
MujocoUR5eInsert_Dataset30 MujocoUR5eInsert SpaceMouse 30
UR5e (# Demo 100)
Dataset Environment Operation method # Demo
MujocoUR5eCable_Dataset100 MujocoUR5eCable SpaceMouse 100
MujocoUR5eRing_Dataset100 MujocoUR5eRing SpaceMouse 100
MujocoUR5eParticle_Dataset100 MujocoUR5eParticle SpaceMouse 100
MujocoUR5eCloth_Dataset100 MujocoUR5eCloth SpaceMouse 100
MujocoUR5eDoor_Dataset100 MujocoUR5eDoor SpaceMouse 100
MujocoUR5eToolbox_Dataset100 MujocoUR5eToolbox SpaceMouse 100
MujocoUR5eCabinetSlide_Dataset100 MujocoUR5eCabinet SpaceMouse 100
MujocoUR5eCabinetHinge_Dataset100 MujocoUR5eCabinet SpaceMouse 100
MujocoUR5eInsert_Dataset100 MujocoUR5eInsert SpaceMouse 100
UR5e (Multi-object task)
Dataset Environment Operation method # Demo
MujocoUR5ePick_Dataset540 MujocoUR5ePick SpaceMouse 540
xArm7 (# Demo 100)
Dataset Environment Operation method # Demo
MujocoXarm7Pusht_Dataset100 MujocoXarm7Pusht SpaceMouse 100
ALOHA
Dataset Environment Operation method # Demo
MujocoAlohaHandover_Dataset50 MujocoAlohaHandover Dual SpaceMouse 50
HSR
Dataset Environment Operation method # Demo
MujocoHsrTidyup_Dataset50 MujocoHsrTidyup Dual SpaceMouse 50
开源数据集

2.3.2 开源数据集与格式
RoboManipBaselines 库使用一种名为 RMB 格式 的原生文件格式来存
储 演 示 数 据 。 一 个  R M B  文 件 或 目 录 存 储 一 个 完 整 的 演 示 片 段
(episode)。
RMB 格式有两种变体:
1. RmbData-Compact (默认)
特点: 文件结构由一个 HDF5 文件和多个 MP4 文件组成。
HDF5 文件 (.hdf5): 存储非图像数据。
MP4 文件 (.mp4): 存储彩色图像 (RGB) 和深度图像 (Depth)。
优点: 文件体积小。
缺点: 读取/写入图像时有时间开销。
文件示例 (以 sample.rmb 目录为例):
sample.rmb/
├── main.rmb.hdf5          (非图像数据)
├── hand_depth_image.rmb.mp4
├── front_depth_image.rmb.mp4
├── hand_rgb_image.rmb.mp4
├── front_rgb_image.rmb.mp4
├── side_rgb_image.rmb.mp4
└── side_depth_image.rmb.mp4
2. RmbData-SingleHDF5
特点: 所有数据(包括图像和非图像数据)都存储在单个 HDF5 文件
(.hdf5) 中。
优点: 读取/写入速度快。
缺点: 文件体积大。
� 图像存储细节
彩色图像 (RGB): 存储在 <camera_name>_rgb_image.rmb.mp4 或 HDF5
文件中。
深度图像 (Depth): 存储在 <camera_name>_depth_image.rmb.mp4 或
HDF5 文件中。
在转换为 MP4 时,深度信息以 1 mm 为单位进行量化。
� 数据加载
您可以使用 RmbData 类来加载这两种格式的文件。
Python
from robo_manip_baselines.common import RmbData, DataKey
with RmbData(rmb_file_path) as rmb_data:
# 访问非图像数据,如关节位置
joint_pos = rmb_data[DataKey.MEASURED_JOINT_POS][:]
# 访问图像数据 (使用 DataKey.get_..._key 方法)
camera_name = "front"
rgb_image = rmb_data[DataKey.get_rgb_image_key(camera_name)][1]
depth_image = rmb_data[DataKey.get_depth_image_key(camera_name)][::10]
您可以通过查看 DataKey.py 来了解 RMB 格式中包含的所有数据键。

专业的 6DoF 输入设备,实现直观的笛卡尔空间控制。
操作 机器人动作
推 / 拉 X / Z 轴平移
左 / 右 Y 轴平移
旋转旋钮 末端姿态 (RPY)
左 / 右键 夹爪 关闭 / 打开
2.3.4 实时遥操作:SpaceMouse
python ./bin/Teleop.py MujocoUR5eCable

2.3.4 实时遥操作:SpaceMouse
python ./bin/Teleop.py MujocoUR5eCable
核心逻辑是:将 SpaceMouse 的 6 自由度输入映射为机械臂
末端执行器(EEF)的目标位姿(Pose)增量,并通过逆运
动学(IK)或操作空间控制(OSC)来驱动机器人。
�푡푎푟  푡 = �푐푢푟푟  푡 + Δ�푠푝푎푐   푢푠 
A. 操作空间映射 (Operational Space Mapping)
SpaceMouse 返回的是线速度(x, y, z)和角速度(roll, pitch, yaw)。在 RoboHive
等项目中,通常会将这些增量叠加到当前末端执行器的状态上:
代码中我们直接计算了Δq,这在实时控制中更直接,避免了绝对坐标系下的漂移。
B. 阻尼最小二乘法 (Damped Least Squares)
当机械臂接近奇异点(如完全伸直)时,雅可比矩阵的逆会趋近无穷大。
•通过引入 damping(阻尼因子),我们可以牺牲一点跟踪精度来换取控制的稳定
性,防止机器人发生剧烈抖动。
•这在 RoboManip 的精细操作中至关重要。
C. 坐标系对齐
SpaceMouse 的轴定义往往与 MuJoCo 世界坐标系不一致。
•注意代码中的 state.x, -state.y, -state.z。
•在实际调试时,建议先逐个测试轴的方向,确保鼠标向前推时,机械臂在仿真中
也是向前移动。

2.3.4 实时遥操作:SpaceMouse
python ./bin/Teleop.py MujocoUR5eCable
· 输入映射 (Input Mapping):实时捕获 SpaceMouse 的 6 轴模拟信号,将其转化为笛
卡尔空间的位姿增量 :
· 雅可比计算 (Kinematics):计算机器人当前姿态下的雅可比矩阵 J,它代表了关节
空间到笛卡尔空间的映射导数。
· 逆解计算 (IK Solver):利用阻尼最小二乘法 (DLS)求解差分逆运动学方程 :
这一步将“手部想移动的位移”转化为“每个关节需要转动的角度”。
· 物理仿真 (Step & Sync):将计算出的关节增量应用到控制器中,驱动物理引擎演
进并同步渲染画面。
dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), delta_x)

2.3.4 实时遥操作:Gello
python ./bin/Teleop.py MujocoUR5eCable --input_device gello
低成本、直观的机器人操作远程操作系统 (GELLO),降低
收集大量高质量人类演示数据的障碍。给定一个目标机械
臂,利用 3D 打印部件和经济实惠的现成电机构建一个具有
与目标臂相同运动结构的 GELLO 控制器设备。GELLO 易
于构建且使用直观。与模仿学习文献中常用的其他经济高
效的远程操作设备(如虚拟现实控制器和 3D 空间鼠标)相
比,GELLO 能够实现更可靠、更高效的演示收集。

无专业设备时的备选方案,适合简单调试。
平移控制
旋转控制
夹爪控制
2.3.4 实时遥操作:键盘控制

使用                    脚本高效采集数据。
2.3.5 编写脚本进行批量采集

标准数据采集流程 (SOP)
建议:每个任务采集 30-100 条高质量演示数据。
进入 Standby
1. Start
2. Begin
开始记录
操作执行任务
3. Task
4. End
停止记录
保存成功数据
5. Save
数据采集
模型训练
推理验证
预处理
驱动部署

Step 1: 采集 (Collection)
Step 2: 训练 (Training)
Step 3: 部署 (Rollout)
Step 4: 评估 (Eval)
成功率 (Success Rate)
累积奖励 (Reward)
完成时间 (Duration)
>
>
>
2.3.6 完整流程:采集到训练

2.4 Isaac Sim 介绍
Next-Gen GPU-Accelerated Simulation

GPU 加速物理
基于 PhysX 5,支持 GPU 并行计算。可同时运行数千个仿
真环境。
RTX 高保真渲染
支持光线追踪,物理准确的材质与光照。适合视觉
Sim2Real。
USD 生态
使用 USD (Universal Scene Description) 格式,支持层级组
合与非破坏性编辑。
2.4.1 Isaac Sim 核心优势

2.4.1 Isaac Sim 核心优势
Isaac Sim 促进了三个关键工作流程:为感知、移动和操作训练或训练后
使用的机器人模型生成合成数据。它还通过软件和硬件在环测试验证
机器人堆栈,并通过 NVIDIA Isaac Lab 支持机器人学习。

版本 状态 特点
Isaac Gym 轻量级,启动快,专为 RL 设计。
Isaac Sim 完整的仿真器,高保真渲染,支持 ROS。
Isaac Lab 基于 Isaac Sim 构建,统一的 RL/IL 接口,模块化设计。
2.4.2 版本对比:Isaac Sim vs Gym vs Lab

Q & A
Chapter 2 Completed.
仿真价值: 安全、高效、低成本的数据获取途径。
MuJoCo: 学术界标准,接触动力学精确,适合操作任务。
RMB 框架: 提供了从采集到训练的完整基线,支持多种策
略。
Isaac Sim: 工业级光追渲染与大规模并行训练的未来趋势。
>
>
>
>
本章总结 & Q&A

<!-- course-full-migration:phyai:具身数采与遥操算法全栈课程-课程+答疑-df315a1b -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260130-具身数采与遥操算法全栈课程（课程+答疑） · 机器人遥操作技术与实践_第五章

COURSE: ROBOTICS_TELEOP_2025
第五章:更复杂的遥操作数据采集
双臂协调 · 力觉反馈 · 复杂场景

5.1 双臂遥操作数据采集
难点与主流方案 (VR, Aloha, UMI)
5.2 力反馈遥操作数据采集
意义、难点与实现架构
核心实战
双臂协调控制与六维力传感器应用
>
>
>
第五章:教学大纲

Bimanual Teleoperation
5.1 双臂的遥操作数据采集

任务复杂性升级
单臂无法完成的任务,需要双臂协调配合 (Coordination)。
协同搬运: 大尺寸物体 (箱子、托盘)。
动态操作: 一只手固定,另一只手操作 (拧瓶盖、切菜)。
接触丰富: 复杂的装配任务,需要双手同时施力。
>
>
>
5.1 为什么需要双臂遥操作?

操作员需要同时监控两个机械臂的状态,深度感知 (Depth
Perception) 和 遮挡 (Occlusion) 是最大挑战。
ERROR: VISUAL_OCCLUSION
当左臂挡住右臂的操作区域时,操作员极易发生误操作或碰撞。
单一固定视角
难以判断物体的前后距离,无法胜任精细装配。
5.1.1 难点一:视角问题 (Perspective)

同步性 (Synchronization)
双臂操作要求极高的时间同步性。如果左右臂通讯延迟不一致
,会导致动作去同步 (De-synchronization)。
感知延迟: 图像传输慢,手眼不协调。
控制延迟: 指令下发慢,机器人反应迟钝。
后果: 物体滑落、挤压损坏、任务失败。
>
>
>
5.1.1 难点二:延迟问题 (Latency)
延迟问题依赖于软件、硬件、通信链路的协同优化,往往是各个遥操作数据采集的共性问题

延迟分类 核心成因 核心解决方案 技术路径
1. 感知延迟 (Perception) 相机曝光、ISP处理、H.264/265 编解码、图像 分块(Tiling)。 硬件直通与轻量编码 采用具有硬件编解码加速的相机(如 RealSense 内置处理);在 采集使用低分 辨率预览流,仅在关键帧传输高清图像。
2. 通信延迟 (Network) 网络物理距离(RTT)、路由跳数、抖动 (Jitter)、丢包重传。 WebRTC 与 UDP 协议优化 弃用 TCP,改用 WebRTC 或自定义 UDP 协议;引入前向纠错 (FEC) 技术,在不等 待重传的情况下恢复丢失的数据包。
3. 计算延迟 (Computation) IK 逆运动学解算。 升级采集设备性能 /
4. 执行延迟 (Actuation) 电机驱动器响应、通信总线(EtherCAT/CAN) 周期、机械惯性。 模型预测控制 (MPC) 利用系统的动力学模型预测未来 N 个步长 的状态,提前计算并下达电流环指令,抵消 物理机构的响应滞后。
5. 交互延迟 (Cognitive) 人类操作者观察视频到做出动作反应的时间(约 150-200ms)。 视觉预测增强 (Ghosting) 在操作端 UI 上叠加一个透明的虚拟“预测 模影”。该模影代表指令下达后的瞬时状态, 消除人类因视觉反馈滞后产生的不适感。

人类大脑虽然擅长双手协作,但在非直观映射的遥操作下,控
制双臂极度消耗精力。
映射方式 认知负荷
同构映射 (Aloha) 低 (直觉式)
手柄按键 (Gamepad) 高 (需记忆键位)
3D鼠标 (SpaceMouse) 极高 (难以同时控制6DoF)
CPU_OVERLOAD
5.1.1 难点三:认知负荷 (Cognitive Load)

沉浸式双臂控制
利用 VR 头显 (HMD) 提供立体视觉,手柄追踪手部 6DoF 位
姿。
优点: 解决深度感知问题,操作直观。
缺点: 缺乏力反馈,长时间佩戴有晕动症。
硬件: Oculus Quest, HTC Vive, Apple Vision Pro。
>
>
>
5.1.2 方法一:VR 遥操作

灵活性
可以通过 Retargeting 算法控制不
同构型的机器人。
交互性
支持手势识别,可映射灵巧手
(Dexterous Hand) 动作。
局限性
无物理接触感,难以进行精密装配
或大力矩操作。
VR 遥操作方案评估

Leader-Follower 架构
斯坦福 ALOHA 方案的核心:同构映射 (Isomorphic
Mapping)。
操作员手持的小型机械臂 (WidowX)。
执行任务的机械臂 (ViperX)。
原理: 直接读取 Leader 关节角,发送给 Follower,无需
IK 解算。
>
>
>
5.1.2 方法二:四臂同构遥操作 (Aloha)

物理反馈
由于是机械连接,Leader 臂能提
供一定的被动力反馈。
高频控制
由于无需复杂计算,控制频率可达
50Hz - 100Hz,动作极其流畅。
低成本
相比于专业力反馈设备 (Force
Dimension),Aloha 硬件成本大
幅降低。
Aloha 方案技术细节

将 Aloha 系统安装在移动底盘 (AGV) 上,增加腰部自由度。
Whole-Body Control (WBC)
操作员不仅控制双臂,还通过身体移动控制底盘,实现长
距离移动操作(如烹饪、开门、按电梯)。
进阶:Mobile Aloha 全身遥操作

斯坦福 Mobile ALOHA低成本双臂家务机器人
• 2024.01发布的斯坦福ALOHA低成本双臂家务机器人。核心工作在
于开发移动ALOHA软硬件,一种低成本的全身远程操作系统,用于
数据收集。 其在学习方面采用了现有技能学习框架( ACT ,
Diffusion,VINN),未作任何改变
• 该项目集成了数据采集硬件、硬件通讯算法、技能学习算法、仿
真平台,适合学习和参考
GitHub - MarkFzp/mobile-aloha: Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost
Whole-Body Teleoperation

自主作业Autonomous 遥控作业Teleopretion

UMI
不使用 Leader 机械臂,而是直接手持夹爪 (Gripper) 进行操
作。
原理: 利用视觉 SLAM 和 IMU 追踪手持设备的位姿。
优势: 成本极低,场地无限,动作最自然。
挑战: 需要通过算法将手持轨迹重定向到机器人空间。
>
>
>
5.1.2 方法三:无机械臂直接数采

第一人称视角
佩戴 GoPro 或 RealSense,采集
与机器人视角一致的观测数据。
灵巧操作
结合数据手套,可采集精细的手指
动作,不仅限于夹爪开闭。
数据后处理
使用算法在仿真或真机上验证采集
的数据质量。
DexCap: 便携式动作捕捉手套

特性 VR 遥操作 Aloha 同构映射 无机械臂 (UMI)
硬件成本 中 (VR设备) 高 (四台机械臂) 低 (相机+夹爪)
力反馈 无 弱 (被动) 无 (仅本体感)
操作直观性 高 极高 高
便携性 高 低 (固定台架) 极高
双臂数据采集方法对比

键鼠遥操作 本体遥操作 VR遥操作 外骨骼遥操作
1、自动规划路径点击
式移动,无操作门槛
2、到达作业点选择原
子技能自动执行,稳定
可靠高效
3、复杂操作由力控遥
操作接入,适应复杂场
景
总结
一个典型的双机械臂遥操作平台的示意图如下图所示,主臂可以采用机械臂或者外骨骼对从臂进行
遥操作,从臂搭载多种传感器进行数据采集。遥操作的映射支持多种遥操作构型

遥操作延迟补偿:从端预测与插值技术方案
在没有大模型介入的纯遥操作场景中,延迟补偿的核心逻辑是“时空对齐”。我们要让从端机器人不只是被动地执行收
到的旧指令,而是根据历史运动趋势,预测出操作者在“当前瞬间”期望达到的位姿,并以高频伺服频率平滑地执行。

遥操作延迟补偿:从端预测与插值技术方案

遥操作延迟补偿:从端预测与插值技术方案

遥操作延迟补偿:从端预测与插值技术方案

Haptic Feedback Teleoperation
5.2 力反馈的遥操作数据采集

在接触富集型 (Contact-Rich) 任务中,视觉往往不足以判断
状态。
防损: 抓取易碎品(鸡蛋、试管)时控制力度。
验证: 确认插头是否插到底 (Peg-in-hole)。
感知: 感受物体材质、重量和表面摩擦力。
Tactile
Intelligence
>
>
>
5.2.1 力反馈的意义

高频闭环
人对触觉极其敏感。力反馈控制回
路频率需达到 1kHz (1000Hz) 以
上,否则会有颗粒感。
系统稳定性
力反馈极易引起系统震荡
(Instability)。需保证系统的无源
性 (Passivity)。
硬件成本
六维力传感器和专业力反馈主手
(Haptic Device) 价格昂贵。
5.2.1 力反馈的难点

原理
将从端夹爪的握力映射回主端手柄的扳机阻力。
数据来源
电流反馈: 通过电机电流估算力矩 (精度低)。
触觉传感器: 在指尖安装阵列式压力传感器 (精度高)。
>
>
5.2.2 夹持力反馈 (Gripper Force)

硬件选型: 使用带力控功能的夹爪 (如 Robotiq 2F-85) 或自研带有压力传感器的手指。
主端映射: 使用具备力反馈扳机的 VR 手柄,或定制的力反馈手套。
振动反馈: 除了阻力,还可利用线性马达 (LRA) 模拟纹理和碰撞。
Tip: 简单的振动反馈 (Vibration) 往往比复杂的力阻尼更具性价比。
>
>
>
夹持力反馈实现细节

在机械臂腕部安装六维力/力矩传感器 (F/T Sensor)。
测量 。
感知接触环境的反作用力(如擦桌子时的压力、插孔时的
阻力)。
>
>
5.2.3 末端六维力反馈

为了实现柔顺拖动和安全的力反馈,通常采用导纳控制策略。
M·ddx + D·dx + K·x = F_ext
通过调整 M (质量), D (阻尼), K (刚度) 参数,让机械臂表现出类似弹簧阻尼系统的物理特性。
精确定位,刚性接触。
柔顺交互,适应环境误差。
>
>
控制核心:导纳控制 (Admittance Control)

闭环回路
目标: 位置跟踪 (Tracking) + 力觉透明度 (Transparency)。
1 主端发送位置指令 到从端。
2 从端执行并测量环境力 。
3 经过比例缩放,反馈给主端电机。
4 操作员感受到力,调整手部动作。
双边控制架构 (Bilateral Control)

无力反馈
完全依赖视觉,容易因微小误差导致卡死或零件损坏。操作效
率低,需反复尝试。
有力反馈
操作员能感受到孔壁的碰撞,通过“盲插”策略快速定位。
成功率大幅提升。
案例:精密装配 (Peg-in-Hole)

基于自适应导纳控制的主从机械臂力反馈遥操作
主臂平台
从臂平台
在现代工业与特种作业领域,机器人技术正逐渐取代人工进入高危、精密及极端环境。然而,传统的视像导向遥操作模式存在不足,如下所示:
•感知缺失: 操作员仅依赖 2D/3D 画面,难以准确感知远程物理接触力,常导致操作失败甚至发生碰撞。
•环境复杂: 在电力巡检、带压堵漏、医疗手术等场景下,亟需力触觉反馈实现真正意义上的精细化作业。
•柔顺性需求: 传统工业机器人控制刚性过强,难以模拟人类手臂的自适应避障与缓冲能力。
因此本项目研究一种基于自适应导纳控制的主从机械臂力反馈遥操作系统:主从臂采用6DoF导
纳速度控制,实现主臂柔顺拖动和末端力跟踪反馈。

基于自适应导纳控制的主从机械臂力反馈遥操作
主臂平台
六维力 传感器
视触觉 传感器
机械臂数据
采集平台
从臂平台
触觉力反馈夹爪设计
六维力 传感器
Mm ሷXd + Dm ሶXd = Fh − S ⋅ Fe Ms ሷXc + Ds ሶXc + KsXc = Fe − Ftarget
Fh: 操作员作用在手控器上的力。
S ⋅ Fe:
从端传感器采集的环境力Fe
经过缩放因子 S 反馈给主端。
Mm, Dm: 主端模拟的虚拟惯量和阻尼。
求解主臂期望运动轨迹 Xd
Xc: 位置修正量,即实际轨迹相对于主端期望轨迹的偏差。
Ftarget: 期望接触力。
最终控制量: Xreal = Xd − Xc
Ms, Ds, Ks: 从端虚拟出的质量、阻尼和刚度系数。
求解从臂期望运动轨迹 Xfinal = Xd − Xc
Fh
Fe
由于环境(工件)的刚度Ke是未知的,固定的从臂阻尼 Ds 会导致超调
或振荡。自适应导纳的调节律:
Ds t = f Fe, ሶXreal
Ds t = Dbase + α ⋅ sgn ሶFe ⋅ ሶFe n

硬件平台搭建

参数设置-附录
参数 推荐赋值 作用与实验关联
Ms 2 \sim 5 kg 虚拟质量。在曲面工件上,适当增大 M_s 可以过滤曲率突变带来的力噪声。
Ds 100 \sim 200
· s/m
虚拟阻尼。最重要参数。阻尼越大,接触越平稳。在斜面/曲面实验中,为了抑
制误差波动至 0.5N,通常需要调高此值。
Ks 0 虚拟刚度。在纯力跟踪任务中通常设为 0,让机械臂表现得像没有弹簧回弹力
的柔顺体。
参数符号 赋值 (SI单位) 实验中的作用
Mm 0. 5 ∼ 2. 0 kg 赋值较小时操作灵敏,较大时可过滤手部抖动,增强平稳性。
Dm 20
∼ 40 N · s/m
关键参数。防止接触高刚度工件时产生震荡,吸收系统能量。
S 0. 2 ∼ 0. 8 将从端力缩小后传回。S=0.5 表示从端受力 10N,人手感受到 5N。
Δt 0. 001 s 必须维持在 1ms (1000Hz),否则导纳计算会因步长过大导致系统发散。

Q & A
欢迎提问与交流
双臂遥操作
核心在于解决视角遮挡和动作同步。Aloha 方案是目前性
价比最高的同构采集方案。
力反馈遥操作
赋予机器人“触觉”。导纳控制和六维力传感器是实现柔顺
交互的关键技术。
本章总结 & Q&A

<!-- course-full-migration:phyai:具身数采与遥操算法全栈课程-课程+答疑-de616c90 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260130-具身数采与遥操算法全栈课程（课程+答疑） · 机器人遥操作技术与实践_第六章

COURSE: ROBOTICS_TELEOP_2025
第六章:全身动捕方案
从人体动作到机器人全身控制

1. 光学动捕 (Optical) 2. 惯性动捕 (Inertial)
原理: 高速相机捕捉反光标记点 (Markers)。
优点: 毫米级精度,绝对定位准。
缺点: 易遮挡 (Occlusion),场地受限,昂贵。
原理: IMU 传感器测量加速度/角速度。
优点: 无视遮挡,场地无限,便携。
缺点: 存在累积漂移 (Drift),无绝对定位。
>
>
>
>
>
>
6.1 动捕系统原理:光学 vs 惯性

1. 校准 (Calibration)
光学: 挥动校准棒,确定相机外
参和地面平面。
惯性: N-Pose 或 T-Pose 站立,
对齐传感器坐标系。
2. 骨骼绑定 (Rigging)
建立 Subject 模版。将捕捉到的标
记点或传感器数据映射到标准人体
骨骼模型 (Skeleton)。
3. 数据推流 (Streaming)
通过 VRPN 或 UDP 协议将骨骼数
据实时发送给控制端 (ROS/Unity)。
6.1 动捕系统的标准使用流程

为了驱动全身人形机器人,标准的动捕方案通常包含 17-23 个
关节点。
关键传感器节点 (IMU Nodes):
[HEAD] 头部
[CHEST] 胸部 (Root)
[L/R_SHOULDER] 肩部
[L/R_UPPER_ARM] 上臂
[L/R_FOREARM] 前臂
[L/R_THIGH] 大腿
[L/R_SHANK] 小腿
[L/R_FOOT] 足部
6.2 动捕结构设计:传感器布局

全身动捕通常只提供手腕 (Wrist) 的位置。对于灵巧操作,必
须引入数据手套 (Data Gloves)。
技术方案对比:
类型 原理 特点
弯曲传感器 电阻变化 成本低,精度一般,无手指开 合
IMU手套 微型IMU阵列 不受遮挡,有漂移
光学追踪 Leap Motion 非穿戴,但手持物体时易遮挡
6.2 动捕结构设计:手部精细捕捉

6.3  VR 手柄控制宇树人形机器人
核心流程与代码实现剖析

核心控制流程概览
1. VR 输入采集
捕获操作者手柄输入与PICO头
显的人体姿态追踪数据,形成初
始控制信号。
2. 动作重定向
核心步骤:将 SMPLX 人体骨骼
数据映射到机器人关节上,处理
形体差异与物理约束。
3. Redis 通信
通过内存数据库建立高低层解耦
的数据通道,实现100Hz高频实
时指令下发。
4. 机器人执行
底层控制器读取51维控制命令,
执行平滑的全身、手部及颈部关
节运动。

第一步:VR 手柄输入采集 (1/2)
手柄是整个遥操系统的“方向盘”,操作者通过它控制机器
人的底层意图。
独立控制结构: 左右手柄各有独立的按键和摇杆属性,结
构完全对称。
连续数值输入: axis 代表摇杆偏移量,范围在 [-1.0, 1.0]
之间,中心点为 [0.0, 0.0]。
离散触发输入: 所有的实体按键(主按钮、扳机、握把)
均为布尔值,用于逻辑状态切换。

第一步:手柄控制映射表 (2/2)
状态机驱动: 右手柄按钮负责系统核心状态流转,左手柄
负责安全与退出操作。
底盘控制逻辑: 借鉴传统游戏手柄逻辑,左摇杆主管平移
(前进/侧移),右摇杆主管旋转(偏航角)。
末端执行器: 扳机与握把直观对应人手的“抓握”与“松
开”动作,符合人体工学直觉。

第二步:人体动作捕捉 (SMPLX)
SMPLX 提供了人体的“数字骨架”,这是实时映射的基础。
综合数据流: 获取帧数据时不仅包含 SMPLX 姿态,还同
步头显位置、手柄状态及统一时间戳。
空间表征: 每个节点严格使用笛卡尔坐标(位置)与四元数
(旋转)表征,避免欧拉角的万向节死锁。
极低延迟: VR 头显通过内部 IMU 与视觉传感器,以极高
频率更新这些骨骼点。

第三步:为何需要 Motion Retargeting?
直接复制人体关节角度给机器人,会导致灾难性后果(如摔倒、
动作畸形),因为双方物理结构存在巨大差异:
解决方案: 将动作“翻译”为意图,而非生硬的1:1角度复制。
尺度差异: 人体平均身高 1.7m (臂长0.7m),而目标机器人如
G1 仅 1.3m (臂长0.5m)。
结构差异: 人体拥有极其复杂的肌肉和多自由度关节,而机
器人关节自由度严格受限。
物理约束: 机器人必须时刻维持动力学平衡,人类可以轻易
做出的前倾动作,可能导致机器人直接倒地。

第三步:Retargeting 核心处理 (1/3)
输入输出转换: 接收人类SMPLX数据,输出机器人能够理
解的连续状态序列。
36维 qpos 构成: 包含了机器人在世界坐标系下的绝对位
置(x, y, z)、绝对姿态(四元数)以及 29 个电机/关节的
目标角度。
时间差分: 引入 dt 是为了在下一步中将绝对的位移转化
为机器人底盘的速度指令,增强控制平滑度。

第三步:GMR 内部工作原理 (2/3)
GMR (General Motion Retargeting) 解决了两者的硬体隔阂。
尺度重构: 人抓取1米外的物品,按比例缩放后,机器人
只需伸向0.7米处,保持空间意图一致。
逆运动学 (IK): 正向计算手位置容易,但IK是从空间点反
推关节角,是实现精确末端轨迹的核心算力消耗点。
安全边界: 人类肘部能弯150度,机器人可能仅支持120
度,np.clip 是防止硬件干涉损坏的最后防线。

第三步:提取 35维目标姿态 (3/3)
降维的意义: 36维是绝对姿态,但底层控制器更需要相
对指令(例如速度),将 Yaw 绝对角替换为 Yaw 速度能
避免累积误差。
局部坐标系: 速度指令必须转换到机器人的局部坐标系
(车体中心),否则机器人无法正确响应“向前走”的指
令。
指令明确: 1-6维负责维持机器人底盘的动态平衡与移动,
7-35维负责上肢及腿部具体的精细动作。

第四步:手柄状态机控制 (1/2)
状态机是保障系统安全的护城河,避免误触导致机器人暴走。
Idle (待机): 机器人站立不动,维持默认平衡姿态。
Teleop (遥操): 激活实时跟踪,接收骨骼与手柄命令。
Pause (暂停): 冻结当前姿态,常用于操作者调整自身站
位或休息。
边缘触发: 严格使用上升沿检测 not was_pressed,防止
长按导致状态疯狂切换。

第四步:手部连续开合控制 (2/2)
积分渐变控制: 摒弃了非开即关的生硬控制,每帧改变
0.05,在 100Hz 刷新率下,0.2秒即可完成平滑的抓握动作。
线性插值: 机器人的灵巧手通常有多个关节(如7自由
度),通过在极值边界间插值,实现一键联动多关节。
半开半闭可能: 操作者可以在松开按键时将手停留在中间
状态(如 0.5),实现抓取脆弱物体的柔性操作。

第五步:基于 Redis 的高频解耦通信
Redis 充当了软件(Python 高层视觉)与硬件(C++ 底层控
制)之间的桥梁。
为什么选 Redis? 它是纯内存数据库,读写操作达到微秒
级,完美支撑 100Hz 以上的高频控制需求。
架构解耦: 算法端即使崩溃,底层控制器也能利用最后收
到的缓存数据安全停机,系统容错率极高。
Pipeline 批处理: 将多个 SET 命令打包发送,极大减少了
跨进程通信的 RTT (往返延迟)。

第六步:机器人执行控制全循环
15毫秒的艺术: 从VR采集 (t=0ms),经过 IK 解算,直到数
据打入 Redis 并由底层执行 (t=15ms),总延迟保持在视觉
暂留极限以内,实现“人机合一”体验。
稳定帧率: sleep_to_maintain_fps 确保算法不吃满 CPU,
保证系统节奏均匀,减轻底层 PID 控制器的抖动压力。

实际操作示例与指令映射
示例 1:挥手示意
操作: 按右手柄进入 teleop,抬起右臂挥动。
数据流: PICO捕获骨骼位移 → IK解算右肩增
加30°,右肘减少15° → 更新 target_obs 右臂
段数据 → 机器人平滑跟随。
示例 2:前进并转向
操作: 左摇杆推向Y正轴(0.8),右摇杆推向X负
轴(-0.5)。
数据流: vx = 1.6 m/s, vyaw = 1.5 rad/s → 更新
target_obs[0] 与 [5] → 底层步态算法生成转向
行走轨迹。
示例 3:精细抓取
操作: 人体前伸贴近目标,按下食指扳机。
数据流: 手臂随动到达目标上方 → hand_pos
由0至1累加 → 触发 7自由度灵巧手线性收缩至
闭合 → 完成抓取。

全链路维度变化总结
输入端 (Sensor)
核心引擎 (Core)
输出端 (Actuator)
手柄:2组摇杆(浮
点) + 多个按键(布尔)
人体:全身数个关
节坐标及旋转量
状态机过滤与干预
Motion Retargeting
形体适配映射
身体姿态:35 维
灵巧手:14 维 (双
侧) + 颈部:2维
总计:51 维目标流
送达底层

动捕遥操是连接人类直觉动作与机器人躯体的“神经桥梁”,更是当前具身智能获取高质量模仿学习数据的核心基石。
动捕硬件(光学与惯性)各有致命软肋(遮挡 vs 漂移),真实工程中没有完美方案,必须在精度、环境适应
性与手部捕捉成本之间做出最优的妥协选型。
算法与系统工程从原始数据到机器人的平滑运动,核心技术壁垒在于消除人机物理差异的“动作重定向
(Retargeting)”算法,以及依赖状态机、柔性插值和 Redis 高频解耦构建的极低延迟安全通信闭环。
>
>
>
本章总结 & 思考

<!-- course-full-migration:phyai:具身数采与遥操算法全栈课程-课程+答疑-8a4593bb -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260130-具身数采与遥操算法全栈课程（课程+答疑） · 机器人遥操作技术与实践_第四章_new

COURSE: ROBOTICS_TELEOP_2025
第四章:TCP映射遥操作
从手持夹爪到机器人末端的精准映射

4.1 TCP映射遥操作原理
绝对位姿 vs 增量(差分)位姿控制
4.2 自研手持夹爪 "Ringo"
复合视角硬件设计、传感器选型与组装
4.3 基于 "Ringo" 的遥操作实现
LeRobot框架改造、坐标系对齐与运动学平滑
>
>
>
第四章:教学大纲

The Mathematics of Motion Mapping
4.1 TCP映射遥操作原理

与关节同构遥操作(如Aloha)不同,TCP映射不关心关节角
度,而是关注工具中心点 (Tool Center Point) 在笛卡尔空间
中的位姿。
核心思想: 将操作员手部(手持设备)的位姿              映
射为机器人末端的位姿 。
关键技术: 逆运动学 (Inverse Kinematics, IK)。
优势: 硬件解耦,可用低成本设备控制不同构型的机械臂
(xArm, Franka, UR)。
>
>
>
4.1.1 什么是TCP映射?

原理
直接将手持设备在空间中的绝对坐标                                 映射
到机器人的工作空间。
P_robot = T_calibration * P_hand
优点: 直观,一一对应。
缺点:
>
>
极其依赖精确的空间标定。
工作空间受限(人手移动范围 != 机械臂范围)。
容易触发奇异点或关节限位。
>
>
>
4.1.2 基于绝对位姿的TCP映射

原理 (推荐方案)
控制机器人执行与上一时刻的相对位姿变化 (Delta Pose)。
基座解耦: 策略不依赖全局坐标系,便于迁移到移动底盘。
鲁棒性: 隐式抵消累积误差,通过视觉闭环修正。
重定向: 方便处理人手与机械臂的比例差异 (Scale)。
>
>
>
4.1.3 基于增量(差分)的TCP映射

实时遥操作:SpaceMouse
python ./bin/Teleop.py MujocoUR5eCable
· 输入映射 (Input Mapping):实时捕获 SpaceMouse 的 6 轴模拟信号,将其转
化为笛卡尔空间的位姿增量 :
· 雅可比计算 (Kinematics):计算机器人当前姿态下的雅可比矩阵 J,它代表了
关节空间到笛卡尔空间的映射导数。
· 逆解计算 (IK Solver):利用阻尼最小二乘法 (DLS)求解差分逆运动学方程 :
这一步将“手部想移动的位移”转化为“每个关节需要转动的角度”。
· 物理仿真 (Step & Sync):将计算出的关节增量应用到控制器中,驱动物理引
擎演进并同步渲染画面。
dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), delta_x)

VR遥操作
经典的基于VR头显的遥操作
VIO遥操作
基于手持夹爪的遥操作/或者直接数采
主流的TCP遥操作方法

4.2 VR遥操作项目代码详解

4.2.1 VR遥操原理与开源项目
Quest 定位手柄靠的是视觉辅助+惯性导航的协同:手柄通过肉眼看不见的
红外 LED 灯向头显暴露空间位置,头显摄像头实时捕捉这些光点通过三角
化测量并计算 3D 坐标,而手柄内部的惯性传感器(IMU)则负责在高速运
动或视觉遮挡时,以极高频率补全微小的位移信息,最后通过端侧AI算法合
成出丝滑且精准的手部动作。
https://github.com/agilexrobotics/questVR_ws
<- 遥操->
Meta quest Piper 6轴机
械臂

4.2.2 核心算法详解

4.2.2 核心算法详解

4.2.2 核心算法详解

4.2.2 核心算法详解

4.2.2 核心算法详解

4.2.2 核心算法详解

4.2.3 项目复现流程
1.VR 端 (APK 项目):
•作用:这是一个数据“发射源”。在眼镜里运行的 APK 并不是用来显示画面的,而是利用 Meta
SDK 获取手柄在 3D 空间中的 4x4 变换矩阵,并利用 Android 的 Log.d 功能,以极高的频率(
约 100Hz)将位姿字符串打印到系统日志里。
2.通讯链路 (ADB):
•作用:建立管道。oculus_reader.py 通过 ADB 工具连接到眼镜,实际上是执行了类似 adb
logcat 的指令,实时抓取那些打上了特定标签(如 wE9ryARX)的日志行。
3.PC 端 (解算中枢):
•oculus_reader:负责将捕获到的长字符串“翻译”回数学上的 4x4 矩阵。
•pub_pose:处理空间对齐。Quest 的向上是 Y 轴,ROS 的向上是 Z 轴,这里利用 adj_mat 投
影矩阵完成空间的“转义”。
•teleop_single_piper:这是大脑。它计算您手柄动了多少,然后问 Pinocchio 库:“如果我要机
械臂末端也跟着动这么远,那它 6 个关节分别要转多少度?”通过 IPOPT 优化求解器,它能在毫
秒级给出答案。
4.机器人端 (执行器):
•作用:通过 CAN 卡将计算好的关节角度发给电机的驱动器,机械臂便实现了“手随心动”。

4.2.3 项目复现流程

4.2.3 项目复现流程

4.2.3 项目复现流程

4.2.3 项目复现流程

4.2.3 项目复现流程

4.3 VIO遥操作项目代码详解

Ringo 是一套基于复合视角视觉/力觉隐式融合的手持数据采集
终端。
设计理念: 物理镜像设计,最小化人机本体差异。
核心功能:
成本: 约 3000-5000 RMB (远低于专业主手)。
>
>
>
采集末端动作轨迹 (6DoF Pose)。
采集多视角视觉数据 (RGB + Depth)。
模拟真实夹持力 (Compliant Fingers)。
>
>
>
4.3.1 Ringo 手持夹爪硬件方案概述

4.3.1 Ringo 手持夹爪硬件方案概述
遥操作方式
手持直接采
集

平行夹持器架构
本体材料: PLA (聚乳酸) 3D打印,保证结构刚性。
柔性手指: TPU 95A 材料打印,带有肋状结构。
隐式力控: 利用TPU的物理形变实现机械顺应性
(Compliance),无需昂贵的力传感器即可处理富接触任务
(如抓生鸡蛋)。
宽度检测: 集成10bit绝对值编码器,记录夹爪开合宽度。
>
>
>
>
4.3.1 硬件结构设计

为了保证“所见即所得”,真实机器人必须使用与 Ringo 物理特
性完全一致的末端。
外形一致: 机器人夹爪安装 3D 打印的 TPU 指尖,尺寸、
纹理与 Ringo 完全相同。
视角一致: 使用积木式可调节支架,将机载相机固定在与
Ringo 相同的相对位置。
结果: 实现了硬件无关性 (Hardware Agnostic),数据可
跨本体迁移。
>
>
>
机载端:标准化插入式指尖

腕部鱼眼相机
型号: 高清鱼眼模组
FOV: 155° (超广角)
作用: 提供极大的视觉覆盖范围,
减少操作过程中的盲区和遮挡。
全局点云雷达
型号: Intel RealSense L515
技术: 固态激光雷达 (LiDAR)
作用: 提供高精度彩色点云,解
决弱纹理物体(如白墙)的深度感
知问题。
深度相机 (可选)
型号: RealSense D405
特点: 近距离高精度
作用: 捕捉微小物体(如螺丝)
的精细几何特征。
4.3.2 传感器选型:复合视觉感知

4.3.2 传感器选型:姿态追踪模块
为了实现不依赖外部基站的 SLAM 定位,Ringo 集成了高性能VIO 模
块。
视觉传感器: 双目黑白相机(Global Shutter,640x480 @ 40fps)。
惯性传感器:6轴 IMU(200Hz,3轴加速度+3轴陀螺仪)。
算力: 嵌入式 VPU(2.0 TOPS),支持端侧预处理。优势:相比单目(如
GoPro),双目+IMU方案在快速移动和光照变化下更鲁棒。
(VIO模块)

设备要求:拓竹 X1 Carbon 或同级 FDM 打印机。
组件 材料 关键打印参数 目的
夹爪主体 PLA+ Infill: 40% (Gyroid), Wall: 3层 保证结构强度,防止形变。
柔性手指 TPU 95A Infill: 15%, No Supports 提供被动顺应性,增加摩擦力。
相机支架 PETG Layer: 0.16mm 耐热,保证光轴固定不偏移。
4.3.3 组装与调试:3D打印参数

4.3.4  基于 Ringo 的TCP映射遥操作算法

LeRobot (Hugging Face) 是一套开源的机器人学习框架,我
们需要对其进行适配以兼容 Ringo 硬件。
硬件抽象: 继承             和              基类,编写 Ringo 驱
动。
异步读取: 创建后台线程持续读取 IMU 和 图像数据,存
入 Ring Buffer,避免阻塞控制主循环。
配置文件: 修改                       ,定义 Ringo 的相机内参、
FPS 和分辨率。
>
>
>
4.3.4  LeRobot 开源框架兼容

不同传感器频率不同,必须统一到同一时间轴 (20Hz)。
数据源 原始频率 对齐策略
鱼眼相机 60Hz 主时钟源,下采样至 20Hz。
IMU/SLAM 200Hz Slerp插值 (球面线性插值处理旋转)。
点云雷达 30Hz 最近邻匹配 (点云离散,不可插值)。
跨模态时空对齐

将 SLAM 输出的相对位姿转换为机器人基座坐标系下的 TCP 轨迹。
: OR-VINS 实时输出的 SLAM 位姿。
: 传感器中心到指尖 TCP 的固定变换 (通过 CAD 标定)。
: 机器人初始 TCP 位姿。
>
>
>
4.3.2 坐标系变换与对齐

在深度学习策略中,如何表示旋转至关重要。
欧拉角
存在万向节死锁 (Gimbal Lock),
导致控制奇异点。
四元数
双倍覆盖特性 (q 与 -q 表示相同旋
转),导致网络回归不连续。
6D 旋转向量
使用旋转矩阵的前两列 (6个数值)。连
续且唯一,适合神经网络学习。
核心细节:6D旋转表示

4.3.4  VIO遥操作和数据管线的代码实现

4.3.4  VIO遥操作和数据管线的代码实现
映射⬇️

4.3.4  VIO遥操作和数据管线的代码实现

4.3.4  VIO遥操作和数据管线的代码实现
(VIO模块)
绝对TCP坐标映射

4.3.4  VIO遥操作和数据管线的代码实现
# 6. 机械臂TCP驱动指令下发...

4.3.4  VIO遥操作和数据管线的代码实现

4.3.4  如何在lerobot项目中进行集成?

## 推荐学习资源

- [LeRobot 项目](https://github.com/huggingface/lerobot)
- [ALOHA / ACT 论文 (arXiv:2304.13705)](https://arxiv.org/abs/2304.13705)
- [RT-2 论文 (arXiv:2307.15818)](https://arxiv.org/abs/2307.15818)

## 关联技能点

→ `lerobot`、`embodied-data`、`data-pipeline`、`embodied-data`、`retarget`、`tactile`

