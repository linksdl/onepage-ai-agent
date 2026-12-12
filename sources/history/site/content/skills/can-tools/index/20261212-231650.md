+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CAN"
skill_id = "can-tools"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "CANoe/CANalyzer、车载总线与通信调试"
math = false
source = "sources/content/skills/can-tools.md"
+++

# CAN

> **等级**：进阶 ｜ **子领域**：系统与工程 ｜ **技能 ID**：`can-tools`

## 技能概述

CANoe/CANalyzer、车载总线与通信调试

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | What can Blendle do 618ab89df4a647bf96e7b432af82779f.md | MD |
| LLMs/llm-cookbook | What can I do 09c1b13703ef42d4a889e2059c5b25fe.md | MD |
| LLMs/LLMs | GPT4 Toolformer- Language Models Can Teach Themselves to Use Tools.pdf | PDF |
| Learning/LLMs | What can Blendle do 618ab89df4a647bf96e7b432af82779f.md | MD |
| Learning/LLMs | What can I do 09c1b13703ef42d4a889e2059c5b25fe.md | MD |
| Learning/LLMs-Interview | What can Blendle do 618ab89df4a647bf96e7b432af82779f.md | MD |
| Learning/LLMs-Interview | What can I do 09c1b13703ef42d4a889e2059c5b25fe.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_robotics/drl_grasp/2004.00784.pdf`（sha `165eacc21433`）· 第14页

Skill No Rand Robust Adaptive (Ours)
Dog Pace 0.839 ± 0.002 0.820 ± 0.001 0.812 ± 0.004
Dog Trot 0.752 ± 0.002 0.727 ± 0.002 0.718 ± 0.001
Dog Backwards Pace 0.843 ± 0.001 0.828 ± 0.001 0.816 ± 0.002
Dog Backwards Trot 0.768 ± 0.002 0.734 ± 0.001 0.715 ± 0.001
Dog Spin 0.859 ± 0.001 0.839 ± 0.001 0.839 ± 0.001
In-Place Steps 0.945 ± 0.002 0.938 ± 0.001 0.935 ± 0.001
Side-Steps 0.846 ± 0.001 0.808 ± 0.006 0.820 ± 0.002
Turn 0.715 ± 0.001 0.666 ± 0.009 0.675 ± 0.004
Hop-Turn 0.628 ± 0.001 0.606 ± 0.005 0.597 ± 0.001
Running Man 0.585 ± 0.003 0.557 ± 0.004 0.544 ± 0.002
TABLE V
PERFORMANCE STATISTICS OF IMITATING VARIOUS SKILLS IN SIMULATION USING THE CANONICAL DYNAMICS PARAMETERS. PERFORMANCE IN
SIMULATION IS SIMILAR ACROSS THE DIFFERENT METHODS.
Fig. 11. Comparison of the time elapsed before the robot falls when deploying various policies in the real world. The adaptive policies are generally able
to maintain balance longer than the other baselines policies.

### 来源：`AutoDrive/02-传感器标定与融合/20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式）/多传感器融合：毫米波雷达和视觉融合感知全栈教程（深度学习 传统方式）/1 毫米波雷达介绍/009.毫米波雷达基础算法详解ppt.pdf`（sha `4a53254dcdf6`）· 第20页

聚类算法：DBSCAN
Density-Based Spatial Clustering Algorithm with Noise，一种基于密度，对噪声鲁棒的空间聚类算法
 核心思想：可以找出形状不规则的cluster，聚类时不需要事先知道cluster的个数
 特点：
• 基于密度，对远离密度核心的噪声点鲁棒
• 无需知道聚类簇的数量
• 可以发现任意形状的聚类簇
 自动驾驶之心

### 来源：`AutoDrive/02-传感器标定与融合/20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式）/多传感器融合：毫米波雷达和视觉融合感知全栈教程（深度学习 传统方式）/1 毫米波雷达介绍/009.毫米波雷达基础算法详解ppt.pdf`（sha `4a53254dcdf6`）· 第21页

聚类算法：DBSCAN
 基本参数：
• ϵ：描述了某一样本的邻域距离阈值；
• MinPts：描述了ϵ-邻域中的最小样本数。
• 核心点(Core point)：点云ϵ邻域内至少包含了MinPts个点云
• 边界点( Border point)：样本x的ϵ邻域内包含的样本数目小于
MinPts，在其他核心点的邻域内
• 噪音点(Noise)：既不是核心点也不是边界点的点
 步骤：
1. 找到所有核心点，纳入核心点列表
2. 遍历每一个未处理的核心对象
3. 搜索ϵ半径内密度直达点，加入该核心点聚类簇
4. 如果ϵ内有核心点，则继续第三步，直到找不到新的
核心样本
 自动驾驶之心

### 来源：`PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑）/机器人遥操作技术与实践_第五章.pdf`（sha `d5f7efbb8276`）· 第7页

延迟分类 核心成因 核心解决方案 技术路径
1. 感知延迟 (Perception) 相机曝光、ISP处理、H.264/265 编解码、图像 分块（Tiling）。 硬件直通与轻量编码 采用具有硬件编解码加速的相机（如 RealSense 内置处理）；在 采集使用低分 辨率预览流，仅在关键帧传输高清图像。
2. 通信延迟 (Network) 网络物理距离（RTT）、路由跳数、抖动 （Jitter）、丢包重传。 WebRTC 与 UDP 协议优化 弃用 TCP，改用 WebRTC 或自定义 UDP 协议；引入前向纠错 (FEC) 技术，在不等 待重传的情况下恢复丢失的数据包。
3. 计算延迟 (Computation) IK 逆运动学解算。 升级采集设备性能 /
4. 执行延迟 (Actuation) 电机驱动器响应、通信总线（EtherCAT/CAN） 周期、机械惯性。 模型预测控制 (MPC) 利用系统的动力学模型预测未来 N 个步长 的状态，提前计算并下达电流环指令，抵消 物理机构的响应滞后。
5. 交互延迟 (Cognitive) 人类操作者观察视频到做出动作反应的时间（约 150-200ms）。 视觉预测增强 (Ghosting) 在操作端 UI 上叠加一个透明的虚拟“预测 模影”。该模影代表指令下达后的瞬时状态， 消除人类因视觉反馈滞后产生的不适感。

### 来源：`PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑）/机器人遥操作技术与实践_第四章_new.pdf`（sha `bc64cf6b7841`）· 第17页

4.2.3 项目复现流程
1.VR 端 (APK 项目)：
•作用：这是一个数据“发射源”。在眼镜里运行的 APK 并不是用来显示画面的，而是利用 Meta
SDK 获取手柄在 3D 空间中的 4x4 变换矩阵，并利用 Android 的 Log.d 功能，以极高的频率（
约 100Hz）将位姿字符串打印到系统日志里。
2.通讯链路 (ADB)：
•作用：建立管道。oculus_reader.py 通过 ADB 工具连接到眼镜，实际上是执行了类似 adb
logcat 的指令，实时抓取那些打上了特定标签（如 wE9ryARX）的日志行。
3.PC 端 (解算中枢)：
•oculus_reader：负责将捕获到的长字符串“翻译”回数学上的 4x4 矩阵。
•pub_pose：处理空间对齐。Quest 的向上是 Y 轴，ROS 的向上是 Z 轴，这里利用 adj_mat 投
影矩阵完成空间的“转义”。
•teleop_single_piper：这是大脑。它计算您手柄动了多少，然后问 Pinocchio 库：“如果我要机
械臂末端也跟着动这么远，那它 6 个关节分别要转多少度？”通过 IPOPT 优化求解器，它能在毫
秒级给出答案。
4.机器人端 (执行器)：
•作用：通过 CAN 卡将计算好的关节角度发给电机的驱动器，机械臂便实现了“手随心动”。

