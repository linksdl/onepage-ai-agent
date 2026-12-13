+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "自动驾驶概述"
skill_id = "ad-overview"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 3
description = "自动驾驶入门知识框架：SAE 分级、传感器硬件、感知/定位/预测/规划/控制全栈、仿真数据集、端到端、V2X 与功能安全"
math = false
+++

# 自动驾驶入门核心知识

**本文定位**：自动驾驶技术的入门级知识框架，覆盖从传感器硬件到端到端架构的完整知识链。适合希望系统性了解自动驾驶技术栈的学习者，每章提供核心概念、关键技术与推荐学习资源。本文也是站内「L1-自动驾驶入门核心」学习序列的骨架总览——各章深入内容对应序列中的专项技能点（文中以站内引用标注）。

## 1. 自动驾驶概述

### 1.1 什么是自动驾驶

自动驾驶（Autonomous Driving）是指车辆在无需人类驾驶员持续操控的情况下，通过车载传感器、计算平台和执行机构自主完成环境感知、路径规划与车辆控制的技术体系。其核心目标是提升道路安全、缓解交通拥堵、降低出行成本，并为无法驾驶的人群提供出行自由。

自动驾驶并非单一技术，而是感知、定位、预测、规划、控制等多个子系统的深度协同。一个完整的自动驾驶系统需要在毫秒级时间内完成"感知环境 → 理解场景 → 预测未来 → 做出决策 → 执行动作"的完整闭环。

### 1.2 SAE 自动驾驶分级

国际汽车工程师学会（SAE International）发布的 J3016 标准将自动驾驶分为 L0 至 L5 六个等级，这是行业最广泛接受的分级框架：

| 等级 | 名称 | 核心特征 |
|------|------|----------|
| L0 | 无自动化 | 完全由人类驾驶，系统仅提供预警（如碰撞预警、车道偏离预警） |
| L1 | 驾驶辅助 | 系统可辅助纵向或横向控制（如 ACC 或 LKA），驾驶员需全程监控 |
| L2 | 部分自动化 | 系统同时控制纵向和横向（如 ACC + LKA 组合），驾驶员仍需全程监控。目前市售"智能驾驶"多属此级 |
| L3 | 有条件自动化 | 特定条件下（如高速公路）系统全权驾驶，驾驶员可在系统请求时接管。法律责任开始转移 |
| L4 | 高度自动化 | 限定运营域（ODD）内完全自主，无需人类接管。典型场景：Robotaxi、港口/矿区无人车 |
| L5 | 完全自动化 | 所有道路、所有条件下完全自主，无需方向盘和踏板。目前尚未实现 |

L2 到 L3 的跨越是行业公认的"鸿沟"——从"人负责"到"系统负责"的责任转移涉及技术、法律、保险等多维挑战。

### 1.3 自动驾驶系统核心模块

经典的模块化自动驾驶架构包含五个核心子系统，形成从感知到执行的完整链路：

1. **感知（Perception）**：利用摄像头、LiDAR、雷达等传感器检测周围目标（车辆、行人、车道线、交通标志），输出目标的位置、速度、类别等信息（站内 `cv-det` / `bev` / `det-3d` / `mot` / `occupancy`）
2. **定位（Localization）**：确定车辆在高精度地图中的精确位置，精度要求通常在厘米级（10~20cm）（站内 `ad-localization` / `hd-map`）
3. **预测（Prediction）**：基于感知结果预测周围目标未来的运动轨迹和行为意图（站内 `traj-pred`）
4. **规划（Planning）**：根据定位、感知和预测结果，生成安全、舒适、高效的行驶轨迹（站内 `decision` / `path-planning` / `ad-trajopt`）
5. **控制（Control）**：将规划好的轨迹转化为方向盘转角、油门/刹车力度等具体执行指令（站内 `ro-control`）

### 1.4 行业格局与代表案例

当前自动驾驶行业呈现多元技术路线并存的格局：

- **Waymo**（Alphabet 旗下）：以 LiDAR 为核心的 L4 Robotaxi 路线，已在凤凰城、旧金山等地运营商业化无人驾驶出租车
- **Tesla FSD**：纯视觉（Vision-Only）路线，通过大规模量产车队的数据闭环迭代端到端神经网络（站内 `data-loop` / `data-loop`）
- **Apollo**（百度）：开源自动驾驶平台，覆盖从 L2+ 到 L4 的多级方案，国内多城市运营萝卜快跑
- **Autoware**：由 Tier IV 主导的开源自动驾驶框架，侧重学术研究和中小团队快速搭建原型
- **Comma.ai / openpilot**：开源 L2 驾驶辅助系统，强调低成本硬件+高效算法的平民化路线

**验收自测**：能否说出 SAE L2 与 L3 的核心区别？列举自动驾驶五大核心模块及各自输入输出。解释"纯视觉路线"与"多传感器融合路线"的核心分歧。

## 2. 传感器与硬件

### 2.1 视觉传感器

摄像头是自动驾驶中信息最丰富的传感器，能获取颜色、纹理、文字等语义信息。

- **单目摄像头**：成本低、分辨率高，但深度估计依赖算法（如 MonoDepth），远距离精度有限
- **双目/立体摄像头**：通过视差计算深度图，精度优于单目，但计算量大、基线限制远距离性能
- **环视摄像头**：通常 4~8 个摄像头覆盖 360° 视野，是 BEV 感知的主要输入源
- **事件相机（Event Camera）**：异步记录亮度变化，微秒级时间分辨率、高动态范围，适合高速运动场景，但数据稀疏、生态不成熟

### 2.2 距离传感器

- **LiDAR（激光雷达）**：发射激光脉冲测量飞行时间，生成高精度 3D 点云。测距精度厘米级，不受光照影响，是 L4 方案的核心传感器。主要厂商：Velodyne、禾赛、速腾聚创、Seyond。技术趋势：从机械旋转式向固态/半固态（MEMS、Flash）演进，成本从数万美元降至数百美元
- **毫米波雷达**：利用电磁波反射测距测速，穿透雨雾能力强，可直接测量径向速度（多普勒效应）。角分辨率较低，对行人等小目标检测能力弱。4D 成像雷达是升级方向，增加了俯仰角分辨能力
- **超声波雷达**：短距离（<5m）测距，主要用于泊车辅助和近距离障碍物检测，成本极低

### 2.3 惯性与定位传感器

- **IMU（惯性测量单元）**：包含加速度计和陀螺仪，提供高频（100~1000Hz）的车辆加速度和角速度信息。短期精度高但存在累积漂移，需与其他传感器融合
- **GNSS（全球导航卫星系统）**：GPS/BDS/Galileo 等提供绝对位置，民用精度约 2~5m
- **RTK（实时动态差分）**：基于基站差分校正，可将 GNSS 精度提升至厘米级（2~5cm），是 L3+ 自动驾驶的标配定位方案

（传感器体系详见站内 `sensors`；线控与计算平台详见 `ad-hw`）

### 2.4 线控系统与计算平台

线控系统（Drive-by-Wire）是自动驾驶的执行基础，将电信号转化为机械动作：

- **线控油门/刹车**：通过电子信号控制加减速，替代传统机械拉线
- **线控转向**：电动助力转向（EPS）或纯线控转向（Steer-by-Wire），实现精确的转向角度控制
- **线控驱动**：电动汽车的电机控制响应更快（毫秒级），天然适合自动驾驶

主流计算平台：

| 平台 | 算力（TOPS） | 典型应用 |
|------|--------------|----------|
| NVIDIA Orin | 254 | L2+ 到 L4 的通用平台，蔚来、小鹏、理想等新势力广泛采用 |
| NVIDIA Thor | 2000 | 下一代旗舰，支持整车集中式架构 |
| Qualcomm Snapdragon Ride | 70~640 | 模块化 SoC + AI 加速器方案 |
| 华为 MDC | 200~400+ | 国内 L2+ 到 L4 方案，与华为全栈智驾绑定 |
| 地平线 J5/J6 | 128~560 | 国产车规级芯片，性价比突出，比亚迪、理想等采用 |
| Mobileye EyeQ | 12~176 | 早期 ADAS 市场主导者，与多家传统 OEM 合作 |

**验收自测**：LiDAR 和毫米波雷达各自的优势和局限是什么？为什么 L3+ 方案通常需要 RTK？线控系统的响应延迟对控制算法有什么影响？

## 3. 感知

### 3.1 目标检测

目标检测是感知模块的基础任务，目标是在图像或点云中定位并分类所有感兴趣目标（车辆、行人、骑行者、交通标志等）。

- **经典方法**：YOLO 系列（v1~v11，实时性强）、Faster R-CNN（精度高但速度慢）、DETR（基于 Transformer 的端到端检测，无需 NMS 后处理）
- **3D 目标检测**：从 2D 图像扩展到 3D 空间中的边界框预测。LiDAR 方案（PointPillars、CenterPoint、VoxelNet）精度稳定；纯视觉方案（FCOS3D、PGD、SMOKE）依赖深度估计，精度仍在追赶（站内 `det-3d` / `pointcloud`）
- **BEV 检测**：将多相机图像统一投影到鸟瞰视角（Bird's Eye View），在统一的 BEV 空间中进行检测，是当前主流范式（站内 `bev`）

### 3.2 语义分割

语义分割为图像中每个像素分配类别标签（道路、车辆、行人、天空等），提供像素级的场景理解。

- **经典模型**：FCN → DeepLab 系列（空洞卷积扩大感受野）→ SegFormer（Transformer 编码器+轻量解码器）
- **BEV 分割**：在鸟瞰视角下做语义分割，更适合自动驾驶的下游规划任务，代表工作包括 BEVFormer、MapTR
- **全景分割（Panoptic Segmentation）**：统一"stuff"（路面、天空等不可数类别）和"thing"（车辆、行人等可数实例）的分割

（站内 `cv-seg`）

### 3.3 目标跟踪

目标跟踪（Multi-Object Tracking, MOT）在连续帧间维护目标的身份一致性，输出每个目标的轨迹。

- **Tracking-by-Detection**：先检测后关联。SORT 使用卡尔曼滤波+匈牙利匹配；DeepSORT 加入 Re-ID 特征提升关联鲁棒性；ByteTrack 利用低置信度检测框减少漏检
- **3D 多目标跟踪**：在 3D 空间中跟踪目标，结合 LiDAR 点云和 BEV 特征，代表工作有 AB3DMOT、SimpleTrack
- **端到端跟踪**：MOTR、TrackFormer 等将跟踪建模为序列预测问题，用 Transformer 直接输出轨迹

（站内 `mot` / `cv-track`）

### 3.4 BEV 感知

BEV（Bird's Eye View）感知是当前自动驾驶感知的主流范式，核心思想是将多个摄像头的 2D 图像统一转换到俯视 3D 空间进行特征提取和任务预测。

- **LSS（Lift-Splat-Shoot）**：开创性工作，通过显式深度估计将图像特征"抬升"到 3D 体素空间，再"压扁"到 BEV 平面
- **BEVDet / BEVDepth**：在 LSS 基础上引入深度监督，显著提升 BEV 特征质量
- **BEVFormer**：使用 Transformer 的 Spatial Cross-Attention 和 Temporal Self-Attention 在 BEV 查询向量上聚合多视角、多时刻特征，无需显式深度估计
- **BEVFusion**：在 BEV 空间统一融合 LiDAR 点云特征和图像特征，兼顾两类传感器的优势

（站内 `bev`）

### 3.5 Occupancy 网络

Occupancy Network（占用网络）是 BEV 感知向 3D 体素空间的自然延伸，将场景划分为细粒度的 3D 体素并预测每个体素的占用状态和语义类别。

- **核心优势**：能表达任意形状的障碍物（不规则物体、施工锥桶等），弥补 3D 边界框只能表达标准形状的不足
- **代表工作**：TPVFormer（三透视视图）、OccNet（Tesla 占用网络的学术界对标）、OpenOcc、SelfOcc
- **挑战**：3D 体素标注成本极高，自监督和弱监督方法是重要研究方向

（站内 `occupancy`）

### 3.6 多传感器融合

单一传感器存在固有盲区，多传感器融合是提升感知鲁棒性的关键：

- **前融合（Early Fusion）**：在原始数据层融合（如点云与图像像素对齐），信息保留最完整但对标定精度要求极高
- **特征融合（Deep Fusion）**：在神经网络中间层融合不同传感器的特征表示（如 BEVFusion 在 BEV 空间融合），是当前主流方案
- **后融合（Late Fusion）**：各传感器独立检测后再融合结果（如 NMS 或投票），实现简单但信息损失大

（站内 `mm-fusion`）

**验收自测**：解释 BEV 感知为什么比传统的 2D 图像感知更适合自动驾驶。LSS 和 BEVFormer 在实现 2D→3D 转换时采用了什么不同策略？Occupancy 网络相比 3D 目标检测解决了什么问题？

## 4. 定位与地图

### 4.1 高精度定位

自动驾驶要求车辆在地图中的定位精度达到厘米级（10~20cm），远超手机导航的米级精度。

- **GNSS/RTK**：全球卫星导航系统 + 实时动态差分，在开阔场景下可达 2~5cm 精度。局限：城市峡谷、隧道、地下停车场完全失效
- **PPP-RTK**：精密单点定位与 RTK 的结合，无需密集基站网络，覆盖范围更广，是未来的重要方向
- **组合导航**：GNSS + IMU 紧耦合，利用 IMU 的高频特性弥补 GNSS 信号丢失时的定位空白

### 4.2 视觉与激光定位

- **VIO（视觉惯性里程计）**：融合摄像头和 IMU 估计车辆运动轨迹。ORB-SLAM3 是视觉 SLAM 的集大成者，支持单目/双目/RGB-D 和 IMU 融合；VINS-Mono/Fusion 是 VIO 的经典实现
- **LiDAR 定位**：将当前帧点云与高精地图点云配准。ICP（迭代最近点）和 NDT（正态分布变换）是经典配准算法；Scan Context 提供全局描述子用于场景识别和重定位
- **视觉定位**：将当前图像与地图中的参考图像匹配来确定位置。MapLite 将定位与在线建图结合，减少对预先采集高精地图的依赖

（站内 `ad-localization` / `slam`）

### 4.3 高精地图（HD Map）

高精地图是自动驾驶的"先验知识"，包含车道线精确位置、道路拓扑、交通标志、信号灯位置等远超导航地图的丰富信息。

| 格式标准 | 特点 |
|----------|------|
| OpenDRIVE | 欧洲标准，XML 格式，描述道路几何、车道、交叉口，广泛用于仿真 |
| Lanelet2 | 德国 KIT 开发，面向自动驾驶的矢量地图格式，强调道路拓扑和通行规则 |
| Apollo Map | 百度 Apollo 的地图格式，覆盖中国道路场景 |

**"重地图" vs "轻地图"之争**：传统方案依赖预先采集的高精地图（"重地图"），但地图新鲜度（道路施工、临时变更）和覆盖成本是核心痛点。近年"轻地图/无地图"（Mapless）方案兴起，通过在线建图或端到端学习减少对先验地图的依赖，代表工作有 MapTR、HDMapNet、VectorMapNet。

（站内 `hd-map`）

**验收自测**：RTK 定位在城市峡谷中为什么不可靠？高精地图的"新鲜度"问题指什么？在线建图方案如何缓解这个问题？

## 5. 预测

### 5.1 轨迹预测基础

轨迹预测（Trajectory Prediction）是自动驾驶中承上启下的关键环节——它接收感知模块输出的目标状态（位置、速度、航向），输出目标未来若干秒（通常 3~6s）的运动轨迹，为规划模块提供决策依据。

- **物理模型**：恒速（CV）、恒定加速度（CA）、恒定转弯率（CTR）等运动学模型，简单可靠但无法建模复杂交互行为
- **卡尔曼滤波**：经典的状态估计方法，适用于线性高斯运动模型，在简单场景下表现稳定
- **意图驱动的轨迹模型**：先估计目标的高层意图（变道、直行、转弯），再根据意图生成具体轨迹

### 5.2 深度学习轨迹预测

深度学习方法在轨迹预测领域已成为主流，能够学习复杂交通场景中的运动模式：

- **RNN/LSTM 系列**：Social-LSTM、Social-GAN 等早期工作，将轨迹建模为序列预测问题，通过循环网络编码历史轨迹
- **CNN 系列**：MultiPath、DenseTNT 等将场景信息编码为栅格图或向量图，用 CNN 提取空间特征
- **Transformer 系列**：当前最强范式。HiVT（层次化向量 Transformer）编码历史和地图特征；MTR（Motion Transformer）引入意图锚点建模多模态输出；QCNet 使用查询中心表示提升效率
- **图神经网络（GNN）**：LaneGCN、VectorNet 等将道路拓扑和目标间交互建模为图结构

### 5.3 交互预测与多模态输出

- **交互预测（Joint Prediction）**：真实交通中，车辆/行人之间相互影响。交互预测同时建模多个目标的联合行为，而非独立预测每个目标。代表工作包括 M2I、DenseTNT、Wayformer
- **多模态预测**：同一场景下目标可能有多种合理行为（直行或变道），多模态预测输出多条候选轨迹及其概率，而非单一确定性轨迹。典型方法包括锚点采样、条件变分自编码器（CVAE）、扩散模型
- **不确定性建模**：不仅预测轨迹本身，还需量化预测的不确定性（认知不确定性 + 偶然不确定性），对下游规划的安全决策至关重要

（站内 `traj-pred`）

**验收自测**：为什么轨迹预测需要多模态输出而非单一确定性轨迹？交互预测与独立预测的本质区别是什么？

## 6. 规划与决策

### 6.1 行为决策

行为决策层（Behavioral Decision）在战术层面决定车辆的宏观行为：跟车、变道、超车、让行、进站等。

- **有限状态机（FSM）**：最经典的决策框架，将驾驶行为建模为有限状态集合和转移规则。实现简单、可解释性强，Apollo 早期方案采用。缺点是状态爆炸和规则维护困难
- **决策树/规则系统**：基于 if-else 逻辑的显式决策，可解释但难以覆盖复杂场景
- **POMDP（部分可观测马尔可夫决策过程）**：在不确定性下进行序贯决策，理论优雅但计算复杂度高
- **强化学习（RL）**：通过与环境交互学习决策策略，可处理复杂交互场景。挑战在于奖励函数设计和安全保障，Sim-to-Real 迁移是难点

（站内 `decision`）

### 6.2 路径规划

路径规划在给定行为决策的基础上，生成从当前位置到目标的几何路径。

- **搜索算法**：Dijkstra（全局最优但无启发）、A\*（启发式加速）——用于离散化的栅格地图或拓扑路网
- **采样算法**：RRT（随机快速扩展树）、RRT\*（渐进最优）——在高维连续空间中高效探索，适合避障路径搜索
- **Lattice Planner**：在 Frenet 坐标系（沿道路中心线的 s-l 坐标）中采样候选路径，通过代价函数选择最优路径。Apollo、Autoware 广泛使用
- **EM Planner**：百度的迭代优化规划器，交替优化路径（E 步）和速度（M 步），在复杂场景下表现优秀

（站内 `path-planning` / `ad-trajopt`）

### 6.3 速度规划与轨迹优化

- **ST 图（时空图）**：将障碍物在时空平面上投影为占据区域，在 s-t 空间中搜索不与障碍物碰撞的速度曲线
- **速度曲线优化**：在满足速度限制、加速度限制、平顺性约束的条件下，通过二次规划（QP）或凸优化求解最优速度分配
- **轨迹优化**：将路径和速度合并为时空轨迹，施加曲率约束、加速度约束、平顺性约束进行联合优化。常用方法包括 QP、非线性规划（NLP）、二次约束二次规划（QCQP）

### 6.4 端到端规划

端到端规划试图跳过中间模块，直接从传感器输入映射到控制指令或轨迹：

- **UniAD**：统一感知-预测-规划的端到端框架，通过任务特定的查询（query）串联各阶段
- **VAD**：将规划建模为向量化轨迹回归，通过隐式查询生成未来轨迹点
- **GenAD / DriveDreamer**：利用扩散模型生成驾驶场景的未来帧和规划轨迹
- **SparseDrive**：基于稀疏查询的端到端规划，直接在 BEV 空间输出控制点

（站内 `e2e-ad` / `wfm`）

**验收自测**：Frenet 坐标系相比笛卡尔坐标系在路径规划中的优势是什么？EM Planner 的"EM 交替"具体指什么？端到端规划与传统模块化规划各有什么优势和风险？

## 7. 控制

### 7.1 纵向控制

纵向控制负责车辆加减速，跟踪目标速度或跟车距离。

- **PID 控制**：最经典的速度控制器，通过比例-积分-微分三项修正速度误差。实现简单，在大多数场景下够用
- **自适应巡航（ACC）**：基于前车距离和相对速度自动调节本车速度，是 L1/L2 纵向控制的核心功能
- **协同自适应巡航（CACC）**：通过 V2V 通信获取前车加速度信息，缩小跟车间距、提升道路通行能力

### 7.2 横向控制

横向控制负责车辆的转向，使车辆跟踪规划路径。

- **Pure Pursuit**：纯追踪算法，在前视距离处选取跟踪点，根据几何关系计算前轮转角。简单高效，低速场景表现好
- **Stanley**：Stanford 在 DARPA Challenge 中使用的控制器，综合考虑横向误差和航向误差，高速场景更稳定
- **LQR（线性二次调节器）**：基于车辆动力学线性模型的最优控制方法，综合考虑多种误差和约束
- **MPC（模型预测控制）**：在当前时刻对未来若干步进行滚动优化，处理各类约束（转向角限幅、加速度限幅）能力最强，是当前 L3+ 方案的主流控制方法

### 7.3 集成控制与鲁棒性

- **纵横向耦合**：高速弯道中纵向速度和横向转向相互影响，需要联合控制而非独立设计
- **线控标定**：控制指令到实际执行之间存在延迟（通常 50~200ms），需在控制器中显式补偿
- **鲁棒控制**：应对模型不确定性（轮胎摩擦力变化、载重变化、路面坡度）和传感器噪声，H∞ 控制和滑模控制是常用方法
- **故障处理**：传感器故障、执行器故障时的降级策略，如冗余传感器切换、安全停车策略

（站内 `ro-control` / `mpc`）

**验收自测**：MPC 相比 PID 的核心优势是什么？为什么高速弯道需要纵横向耦合控制？线控延迟如何影响控制性能？

## 8. 仿真与数据集

### 8.1 核心数据集

自动驾驶数据集是算法研发的基础，提供传感器数据、标注信息和评估基准：

| 数据集 | 规模 | 特点 |
|--------|------|------|
| KITTI | ~15K 帧 | 经典入门数据集，德国卡尔斯鲁厄采集，含 2D/3D 检测、深度估计、光流、跟踪、语义分割多任务标注 |
| nuScenes | 1000 场景 | Motional（前 nuTonomy）发布，6 相机 + 32 线 LiDAR + 5 雷达，覆盖波士顿和新加坡，标注丰富，已成为 BEV 感知主流 benchmark |
| Waymo Open Dataset | 1150 场景 | Google Waymo 发布，5 个 LiDAR + 5 个相机，数据量最大、场景最丰富，标注精度极高 |
| Argoverse 2 | 1000 场景 | Argo AI 发布，32 线 LiDAR + 7 环视相机 + 2 立体相机，包含高精地图和轨迹预测标注 |
| nuPlan | 1500h 驾驶 | 规划专用数据集，支持闭环评估，是当前端到端规划研究的主要 benchmark |
| ONCE | 100 万帧 | 华为发布，大规模未标注数据 + 少量标注，推动半监督/自监督 3D 检测研究 |

（站内 `ad-datasets`）

### 8.2 仿真平台

仿真平台在虚拟环境中模拟真实交通场景，是自动驾驶开发、测试和验证的核心工具：

- **CARLA**：最广泛使用的开源仿真平台，基于 Unreal Engine，支持传感器模拟、交通流模拟、天气变化。CARLA Leaderboard 提供标准化评估（站内 `carla`）
- **LGSVL**：LG 电子开发的开源仿真器，与 Apollo/Autoware 集成良好，已停止维护但仍被使用
- **SUMO**：微观交通流仿真工具，适合大规模交通场景仿真，不涉及车辆动力学
- **51Sim-One / SimOne**：国产商业仿真平台，支持中国道路场景和传感器模拟

### 8.3 开源框架

- **Apollo**：百度开源的全栈自动驾驶平台，覆盖感知、定位、预测、规划、控制全模块，配套完整的工具链和仿真环境
- **Autoware**：由 Tier IV 主导的开源框架，ROS/ROS2 生态，学术界广泛使用
- **openpilot**：Comma.ai 开源的 L2 驾驶辅助系统，代码精简，适合学习端到端驾驶的工程实现

### 8.4 仿真评估

- **开环评估（Open-loop）**：在固定数据集上评估算法输出，不涉及与环境的交互。常用指标：检测的 mAP、跟踪的 MOTA/IDF1、预测的 minADE/minFDE
- **闭环评估（Closed-loop）**：算法的输出会影响后续帧的环境状态，更接近真实驾驶。nuPlan、CARLA Leaderboard 提供闭环评估（站内 `closed-loop-eval`）
- **关键指标**：碰撞率、路线完成率、舒适度（加速度/加加速度）、交通法规遵守率

**验收自测**：nuScenes 和 Waymo Open Dataset 各自有什么优势？开环评估和闭环评估的核心区别是什么？为什么闭环评估更可靠？

## 9. 端到端自动驾驶

### 9.1 从模块化到端到端

传统自动驾驶将系统拆分为感知→预测→规划→控制的串行流水线。每个模块独立优化各自的目标函数，但模块间的信息传递不可避免地带来误差累积和信息损失。端到端自动驾驶的核心思想是：用一个统一的神经网络，直接从原始传感器输入映射到最终的驾驶决策（轨迹或控制指令），实现全局优化。

端到端并非意味着"一个黑箱解决一切"——现代端到端方案大多采用隐式模块化设计，内部仍包含特征提取、场景理解、决策生成等阶段，但这些阶段通过可微分的方式联合训练，共享中间表示。

### 9.2 关键架构演进

| 架构 | 时间 | 核心贡献 |
|------|------|----------|
| PilotNet | 2016 | NVIDIA 的开创性工作，一个 CNN 直接从图像预测转向角，验证了端到端可行性 |
| TransFuser | 2021 | 在图像和 LiDAR 特征间使用 Transformer 交叉注意力进行多模态融合 |
| UniAD | 2023 | 首个统一感知-预测-规划的端到端框架，通过任务查询（task query）串联各阶段 |
| VAD | 2023 | 将规划建模为向量化轨迹回归，输出 6-DoF 轨迹点 |
| SparseDrive | 2024 | 基于稀疏查询的 BEV 端到端规划，高效且可解释 |
| GenAD | 2024 | 引入扩散模型，在生成驾驶场景的同时完成规划 |
| FSD v12/v13 | 2024-2026 | Tesla 量产端到端系统，大规模数据闭环训练，展示了工程化落地可能性 |

（站内 `e2e-ad`）

### 9.3 数据闭环与影子模式

**数据闭环**是端到端自动驾驶持续迭代的核心引擎：量产车在真实道路上行驶 → 触发器（Trigger）采集有价值场景数据（如接管事件、困难场景）→ 数据回传至云端 → 自动标注或人工标注 → 加入训练集 → 模型更新 → OTA 推送到车端。这个循环越高效，系统迭代越快（站内 `data-loop` / `data-loop` / `auto-labeling`）。

**影子模式（Shadow Mode）**：端到端模型在后台以"影子"身份运行——接收传感器输入、产生预测输出，但不实际控制车辆。将影子输出与人类驾驶员实际操作对比，量化模型性能，在达到安全阈值后才部署为实际控制。

### 9.4 VLM / VLA 在自动驾驶中的应用

视觉-语言模型（VLM）和视觉-语言-动作模型（VLA）正被引入自动驾驶领域：

- **DriveLM**：将驾驶场景理解与语言推理结合，模型需要回答关于驾驶场景的自然语言问题
- **DriveGPT4**：利用多模态大模型理解驾驶场景并生成自然语言解释和决策
- **VLA 驾驶模型**：将语言理解、视觉感知和动作生成统一到同一模型中，有望实现更自然的驾驶决策和更好的人机交互

（站内 `vlm` / `vla`）

**验收自测**：端到端方案相比模块化方案的理论优势是什么？为什么 UniAD 被称为"首个统一框架"？数据闭环中触发器的作用是什么？

## 10. V2X 与车路云一体化

### 10.1 V2X 概述

V2X（Vehicle-to-Everything）是指车辆与一切事物的通信，包括：

- **V2V（Vehicle-to-Vehicle）**：车与车之间的通信，共享位置、速度、加速度等信息，实现协同驾驶和碰撞预警
- **V2I（Vehicle-to-Infrastructure）**：车与路侧设施（信号灯、路侧单元 RSU）的通信，获取信号灯相位、路况信息
- **V2P（Vehicle-to-Pedestrian）**：车与行人/骑行者的通信，通过手机或可穿戴设备实现，弥补视觉盲区
- **V2N（Vehicle-to-Network）**：车与云端/网络的通信，获取实时交通信息、高精地图更新、远程调度指令

### 10.2 通信技术路线

目前 V2X 有两条主要通信技术路线：

- **C-V2X（蜂窝 V2X）**：基于 3GPP 标准，使用 PC5 直连通信（Sidelink），无需基站即可实现近距离车车通信。中国主推路线，已进入 Rel-16/17 标准
- **DSRC / 802.11p**：基于 WiFi 的短距通信标准，欧洲早期主推，但因生态发展和标准化进度落后，目前 C-V2X 已成为全球主流

5G-V2X 结合 5G 的超低时延（<10ms）和大带宽特性，为远程遥控驾驶、协同感知等高要求场景提供了技术基础。

### 10.3 车路云一体化

车路云一体化是中国主推的自动驾驶发展路线，强调"聪明的车 + 智慧的路 + 强大的云"协同：

- **路侧感知**：路侧安装摄像头、LiDAR 等传感器，将感知结果通过 V2X 下发给车辆，扩大感知范围、消除盲区
- **云端协同**：云端提供全局交通态势、高精地图更新、远程监控和调度
- **典型应用**：信号灯优化（绿波通行）、盲区预警、紧急车辆优先通行、远程遥控泊车

（站内 `v2x`）

**验收自测**：V2V 和 V2I 分别能解决哪些单车智能无法解决的问题？C-V2X 相比 DSRC 的主要优势是什么？

## 11. 功能安全与法规

### 11.1 功能安全标准

- **ISO 26262**：汽车功能安全国际标准，定义了从概念到退役的全生命周期安全管理流程。核心是 ASIL（汽车安全完整性等级）分级——从 ASIL A（最低）到 ASIL D（最高），不同等级对应不同的安全要求和分析方法
- **SOTIF（ISO 21448）**：预期功能安全，关注系统在"无故障"情况下的性能局限——如传感器在恶劣天气下性能退化、算法的边界情况（Corner Case）。与 ISO 26262 互补
- **冗余设计**：自动驾驶系统通常要求计算平台、传感器、电源、通信链路都有冗余备份。例如双计算平台热备、双电源供电、多路传感器交叉验证

### 11.2 法规与责任

自动驾驶法规正在全球范围内快速演进，核心问题包括：L3+ 条件下事故责任如何划分、自动驾驶系统的准入标准、数据安全与隐私保护。

- **德国**：2021 年率先通过 L4 自动驾驶法，允许特定条件下 L4 车辆上路
- **美国**：各州自行立法，加州 DMV 要求自动驾驶公司定期提交脱离报告（Disengagement Report）
- **中国**：北京、深圳、武汉等城市率先开展 L3/L4 道路测试和商业化试点。深圳 2022 年率先出台《深圳经济特区智能网联汽车管理条例》，明确了 L3+ 事故责任划分框架——L3 以下由驾驶员负责，L3+ 在系统控制期间由系统/车企负责

（站内 `ad-safety`）

**验收自测**：ISO 26262 和 SOTIF 分别解决什么类型的安全问题？ASIL D 级别要求意味着什么？L3 事故责任如何划分？

## 12. 学习资源与推荐路径

### 12.1 经典书籍

| 书名 | 作者 | 适合阶段与说明 |
|------|------|----------------|
| 《Probabilistic Robotics》 | Thrun 等 | 入门必读，概率机器人经典教材，覆盖定位、建图、路径规划的概率方法 |
| 《Autonomous Driving》 | Buehler 等 | DARPA Urban Challenge 参赛团队编写，工程实践导向 |
| 《State Estimation for Robotics》 | Barfoot | 深入讲解状态估计理论，适合想深入 SLAM/VIO 的学习者 |
| 《3D Computer Vision》 | Yang, Tai 等 | 3D 视觉基础，覆盖点云处理、3D 重建、多视图几何 |

### 12.2 公开课

- **MIT 6.S094: Deep Learning for Self-Driving Cars**：Lex Fridman 主讲，涵盖深度学习在自动驾驶中的应用，适合有一定 DL 基础的学习者
- **CMU 16-384: Robot Autonomy**：卡内基梅隆大学机器人学课程，覆盖自主系统的感知、规划、控制全栈
- **Coursera: Self-Driving Cars Specialization**：多伦多大学提供，4 门课程覆盖感知、定位、运动规划、车辆动力学
- **Udacity Self-Driving Car Nanodegree**：工业界导向的实战课程，项目驱动，适合快速上手
- **深蓝学院**：国内平台，提供"自动驾驶中的深度学习""多传感器融合""SLAM"等中文系统课程（已在站内资源导航登记）
- **Tübingen 大学 Self-Driving Cars**：Andreas Geiger 教授主讲，学术深度突出

### 12.3 开源项目与实操平台

- Apollo 官方教程：从安装到模块开发有完整文档（已在站内资源导航登记）
- Autoware 官方文档：ROS2 生态，学术友好（已在站内资源导航登记）
- openpilot：代码精简，适合学习端到端驾驶的工程实现（已在站内资源导航登记）
- CARLA：开源仿真平台，搭配 CARLA Leaderboard 做评估（已在站内资源导航登记）
- End-to-end Autonomous Driving 论文合集：GitHub 仓库，收录 270+ 篇论文、数据集和 benchmark，端到端方向的一站式资源

### 12.4 学术社区与信息源

- **自动驾驶之心**：中文自动驾驶技术社区，论文解读、行业资讯更新频繁（已在站内资源导航登记）
- **智猩猩**：自动驾驶课程和技术社区
- **arXiv cs.RO / cs.CV**：自动驾驶相关论文的主要发布渠道（已在站内资源导航登记）
- **顶会关注**：CVPR、ICCV、ECCV（感知方向）；CoRL、ICRA、IROS（机器人/规划方向）；NeurIPS、ICLR（端到端/学习方法）

## 学习路径建议

以下是一个面向零基础学习者的 8 周系统学习路线建议，可根据个人背景灵活调整：

| 周次 | 主题 | 重点内容与推荐资源 |
|------|------|---------------------|
| 1-2 | 基础认知 | 通读 SAE 分级、系统架构概述；观看 MIT 6.S094 前 4 讲；了解行业格局（Waymo/Tesla/Apollo） |
| 3 | 传感器与硬件 | 学习各类传感器原理；在 CARLA 中添加/配置传感器；了解 NVIDIA Orin 等计算平台 |
| 4 | 感知基础 | 学习 2D/3D 目标检测（YOLO/PointPillars）；了解 BEV 感知核心思想；在 nuScenes mini 上跑通一个检测 baseline |
| 5 | 定位与地图 | 学习 GNSS/RTK/IMU 原理；跑通 ORB-SLAM3 demo；了解高精地图格式（OpenDRIVE） |
| 6 | 预测与规划 | 学习轨迹预测方法（LSTM→Transformer）；在 Frenet 坐标系下实现 Lattice Planner；了解 EM Planner |
| 7 | 控制与系统集成 | 实现 PID 和 Pure Pursuit 控制器；了解 MPC 原理；在 CARLA 中搭建一个完整的感知→规划→控制 pipeline |
| 8 | 进阶方向 | 端到端自动驾驶论文精读（UniAD/VAD）；仿真评估实操（CARLA Leaderboard）；功能安全基础（ISO 26262 概览） |

（该路径即站内学习序列「L1-自动驾驶入门核心」的展开，序列逐点对应本文各章。）

## 跨主题关联

自动驾驶是一个高度交叉的技术领域，与知识体系中其他基础主题有着紧密的衔接关系：

- **与数学基础的衔接**：线性代数（矩阵运算、特征分解）是深度学习模型和 3D 几何变换的数学基础；概率论与贝叶斯推断支撑着状态估计（卡尔曼滤波）、定位算法和不确定性建模；最优化理论（凸优化、二次规划）是轨迹规划和控制的核心工具；微积分和微分方程是车辆动力学建模和 MPC 控制器的理论基础。
- **与编程基础的衔接**：Python 是自动驾驶算法开发的主力语言（PyTorch 框架）；C++ 是车端部署和高性能模块的标准语言（ROS2 中间件、CUDA 加速）；Linux 操作系统和 Git 版本控制是团队协作的基本环境。
- **与算法基础的衔接**：搜索算法（A\*、Dijkstra）直接用于路径规划；图算法（最短路径、最小生成树）用于地图拓扑和 V2X 网络；动态规划用于最优控制；机器学习算法（分类、回归、聚类）贯穿感知和预测模块。
- **与机器人学的衔接**：机器人学中的状态估计（SLAM）、运动规划、控制理论、坐标变换（刚体运动、四元数）与自动驾驶的定位、规划和控制模块高度重合。自动驾驶可以看作机器人学在道路车辆这一特定具身形态下的应用和延伸。

**下一步建议**：掌握本文核心概念后，可继续深入中级级别的专题文档——如 BEV 感知专题、端到端规划专题、VLA 驾驶模型专题等。每个专题将在入门基础上进行更深度的技术剖析和前沿追踪。

> 本文中引用的外部课程 / 开源项目 / 文档等一手资源，已收录进站内「资源导航」页（`/resources`），技能文档页的「参考资源」区会自动展示与本文关联的条目。

<!-- course-full-migration:autodrive:规划控制理论-实战课程-278d39fe -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230718-规划控制理论&实战课程-ok · 第一章 课程导论

Planning and Control for Autonomous Driving
自动驾驶之心

Outline
• Autonomous Driving System Introduction
• Planning and Control Module Introduction
• Architecture
• Definition of Coordinate System : Cartesian or Frenet?
• Planning Framework : Decoupling or Coupling?
• Course Outline Introduction
自动驾驶之心

Autonomous Driving System Introduction
自动驾驶之心

Autonomous Driving Applications
Robotaxi
Autonomous Delivery
Robotruck
Advanced Driver Assistance Systems
自动驾驶之心

https://www.autoware.org
Autonomous Driving Software System
自动驾驶之心

Urban Autonomous Driving
https://www.youtube.com/@Waymo/videos
自动驾驶之心

Planning and Control Module Introduction
自动驾驶之心

Planning and Control Architecture
Paden B, Čáp M, Yong S Z, et al. A survey of motion planning and control techniques for self-driving urban vehicles.
自动驾驶之心

Planning and Control Objective
• Planning
• Safety : collision-free with static obstacles(curb, traffic cone, ...) and
traffic participants(vehicle, bicycle, pedestrian, ...).
• Comfortable : the output trajectory is sufficiently smooth.
• Dynamic feasibility : can be executed by the controller.
• Control
• Tracking Accuracy : minimize tracking error.
• Stability : control commands are smoothness.
• Robustness : ability to resist external interference.
自动驾驶之心

Cartesian Frame Frenet Frame
Definition of Coordinate System : Cartesian or Frenet?
自动驾驶之心

Cartesian Frame
Definition of Coordinate System : Cartesian or Frenet?
Zhang Y, Sun H, Zhou J, et al. Optimal vehicle path planning using quadratic optimization for baidu apollo open platform.
• The key idea is to transform the motion planning problem
from map frame to Frenet frame.
• The vehicle motion in map frame is decoupled into two
independent 1-dimensional movements.
• longitudinal movement : along the guide line.
• lateral movement : orthogonally to the guide line.
• Need a smooth guide line.
自动驾驶之心

Pros:
• Make it easier to understand the scene, because most vehicles
travel along the centerline of the road.
Frenet Frame Overview
自动驾驶之心

Cons:
• Need a highly smooth reference line (curvature continuity).
• Curvature has a complicated expression in the Frenet frame, making it
inefficient to impose curvature constraints.
• Vehicle Shape Distortion, it is difficult to perform accurate collision detection.
Frenet Frame Overview
自动驾驶之心

Planning Algorithm Framework : Decoupling or Coupling?
• It has high complexity to directly planning in spatio-temporal space
using search, sampling, optimization methods.
• Decoupling Planning Framework
• Longitudinal-lateral Decomposition
• Path-speed Decomposition
• Coupling Planning Framework
自动驾驶之心

Decoupling Planning Strategy
• longitudinal-lateral decomposition
• Using quintic polynomials to represent longitudinal
and lateral movement.
• Combining lateral and longitudinal trajectories.
• Choosing the best strategy.
Generation of lateral movement
Generation of longitudinal movement
Resulting trajectory set in global coordinates
Werling M, Ziegler J, Kammel S, et al. Optimal trajectory generation for dynamic street scenarios in a frenet frame
自动驾驶之心

Decoupling Planning Strategy
• path-speed decomposition
Fan H, Zhu F, Liu C, et al. Baidu apollo em motion planner
• Projection
• Project obstacles to the lane Frenet frame.
• Decision
• Use DP to firstly obtain a rough solution,
which can provide obstacle decisions.
(nudge, yield and overtake).
• Planning
• Use QP-based optimization to generate
smooth profile.
自动驾驶之心

Decoupling Planning Strategy
• path-speed decomposition
Fan H, Zhu F, Liu C, et al. Baidu apollo em motion planner
自动驾驶之心

Behavior Planning:
• Behavior planning targets at discovering diverse tactical
maneuvers (lane keep, lane change, nudge, overtake,
yield, ...).
Motion Planning:
• Motion planning is for generating a local smooth and
safe trajectory within the corresponding spatio-temporal
space.
Coupling Planning Strategy
Ding W, Zhang L, Chen J, et al. Epsilon: An efficient planning system for automated vehicles in highly interactive environments
自动驾驶之心

Course Outline Introduction
自动驾驶之心

Course Outline
Chapter 2, Section 1
• Search-based methods
• Path Finding Problem Overview
• Graph Basic
• Graph Search Methods
• Breadth First Search (BFS)
• Dijkstra Algorithm
• A* Algorithm
• Dynamic Programming
自动驾驶之心

Chapter 2, Section 2
• Sampling-based methods
• Sampling-based Planning Overview
• Probabilistic Roadmap (PRM)
• Rapidly-exploring Random Tree (RRT)
• Optimal Rapidly-exploring Random Tree (RRT*)
• Case Study
• CL-RRT (MIT’s method for the 2007 DARPA
Urban Challenge)
Course Outline
自动驾驶之心

Chapter 2, Section 3
• Kinematics-based methods
• Bicycle Model
• Motion Primitive Generation
• Dubins Path and Reeds Shepp Path
• Polynomial Curve
• Spiral Curve
• Case Study
• Forward Kinematics Method: Hybrid A*
• Inverse kinematics Method: State Lattice Planning
• Comparison of Forward and Inverse Kinematics Methods
Course Outline
自动驾驶之心

Chapter 2, Section 4
• Optimization-based methods
• Fundamentals of Numerical Optimization
• Case Study
• Path Optimization in Frenet Frame
• State Conversion between Frenet Frame
and Cartesian Frame
• Problem Formulation
Course Outline
自动驾驶之心

Chapter 3
• Planning Algorithm Framework
• Decoupling Strategy
• Path Planning
• Speed Planning
• Coupling Strategy
• Behavior Planning
• Trajectory Planning
Course Outline
自动驾驶之心

Chapter 4
• Controller
• Geometric-based Path Tracking Method
• Pure Pursuit
• Stanley
• PID
• Linear Quadratic Regulator (LQR)
• Case Study: LQR-based Trajectory Tracking
• Model Predictive Control (MPC)
• Case Study: MPC-based Trajectory Tracking
Course Outline
自动驾驶之心

Chapter 5
• PNC Challenges
• Planning under uncertainty
• Data-driven Methods
• Learning-based Planning
• Imitation Learning
• Reinforcement Learning
• Hybrid Approaches
Course Outline
自动驾驶之心

References
1. https://www.autoware.org.
2. Paden B, Čáp M, Yong S Z, et al. A survey of motion planning and control techniques for self-driving
urban vehicles[J]. IEEE Transactions on intelligent vehicles, 2016, 1(1): 33-55.
3. Peng B, Yu D, Zhou H, et al. A motion planning method for automated vehicles in dynamic traffic
scenarios[J]. Symmetry, 2022, 14(2): 208.
4. Zhang Y, Sun H, Zhou J, et al. Optimal vehicle path planning using quadratic optimization for baidu apollo
open platform[C]//2020 IEEE Intelligent Vehicles Symposium (IV). IEEE, 2020: 978-984.
5. Werling M, Ziegler J, Kammel S, et al. Optimal trajectory generation for dynamic street scenarios in a
frenet frame[C]//2010 IEEE International Conference on Robotics and Automation. IEEE, 2010: 987-993.
6. Fan H, Zhu F, Liu C, et al. Baidu apollo em motion planner[J]. arXiv preprint arXiv:1807.08048, 2018.
7. Ding W, Zhang L, Chen J, et al. Epsilon: An efficient planning system for automated vehicles in highly
interactive environments[J]. IEEE Transactions on Robotics, 2021, 38(2): 1118-1138.
自动驾驶之心

Thanks
自动驾驶之心

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-6bf42148 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L1 Introduction

Autonomous Vehicle
Planning and Control
Wu Ning

What’s Autonomous Vehicle?

What’s Autonomous Vehicle?

What are the different levels in
Autonomous Vehicle?

SAE autonomous level
Level Short name Details and example product
Level 0 No control The automated system issues warnings and may momentarily intervene but has no sustained vehicle control.
Level 1 Hands on The driver and the automated system share control of the vehicle. Example: Cruise control, ACC, LKA
Level 2 Hands off
The automated system takes full control of the vehicle: accelerating, braking, and steering.
The driver must monitor the driving and be prepared to intervene immediately at any time if
the automated system fails to respond properly. Example: "Super-Cruise" in the Cadillac CT6
by General Motors or Ford's F-150 BlueCruise.
Level 3 Eye off The driver can safely turn their attention away from the driving tasks, e.g. the driver can text or watch a film.
Level 4 Mind off self-driving is supported only in limited spatial areas (geofenced) or under special circumstances.
Level 5 Fully auto No human intervention is required at all. An example would be a robotic vehicle that works on all kinds of surfaces, all over the world, all year around, in all weather conditions.

SAE autonomous level
LEVEL 0
NO
AUTOMATION
LEVEL 1
DRIVER
ASSISTANCE
LEVEL 2
PARTIAL
AUTOMATION
LEVEL 3
CONDITIONAL
AUTOMATION
LEVEL 4
HIGH
AUTOMATION
LEVEL 5
FULL
AUTOMATION

SAE autonomous level
Level 3: The driver can safely turn their attention away from the driving tasks, e.g. the
driver can text or watch a film. Like co-driver that will alert you in an orderly fashion when it
is your turn to drive.
Achieved: The vehicle will handle situations that call for an immediate response, like
emergency braking.
Limitation: The driver must still be prepared to intervene within some limited time,
specified by the manufacturer, when called upon by the vehicle to do so.
Example: a Traffic Jam Pilot
CONDITIONAL
AUTOMATION
LEVEL 3

SAE autonomous level
Level 4: the driver may safely go to sleep or leave the driver's seat.
Achieved: As level 3, but no driver attention is ever required for safety under
certain condition.
Limitation: self-driving is supported only in limited spatial areas (geofenced) or
under special circumstances. Outside of these areas or circumstances, the vehicle
must be able to safely abort the trip, e.g. slow down and park the car, if the driver does
not retake control.
Example: a robotic taxi or a robotic delivery service that covers selected locations
in an area, at a specific time and quantities
HIGH
AUTOMATION
LEVEL 4

SAE autonomous level
Level 5: No limitation!
This is the dream of autonomous driving!
LEVEL 5
FULL
AUTOMATION

Operational Design Domain (ODD)
“Operation conditions under which a given driving automation system or feature thereof is
specifically designed to function, including, but not limited to, environmental, geographical, and
time-of-day restrictions, and/or the requisite presence or absence of certain traffic or roadway
characteristics“
- SAE J3016 (2018)

Operational Design Domain (ODD)
ODD
Scenery Environment condition Dynamic Element
● Zones
● Drivable area
● Junctions
● Special structures
● Fixed road structures
● Temp road structures
● Traffic
● Subject vehicle
● Weather
● Particulates
● illumination
● Connectivity

General Architecture of Autonomous Vehicle
Destination
Sensors
Steering
Throttle

Localization Key components in Autonomous Vehicle
Goal: Estimates position and orientation of car relative to map; Used by Planner/Controller to follow path
Input:
● Map,
● GPS (inaccurate),
● Motion sensors: odometry: (speedometer, IMU)
(error accumulation),
● LiDAR (Particle and Kalman filters),
Output:
● Vehicle position/orientation.
Bad localization =
reroute/ replan
Bad localization = swerve into other
objects

Mapping/HD map Key components in Autonomous Vehicle
HD map issues: expensive (annotation and maintenance)
Goal: Give planer, perception location based Pre-information:
Input: Map annotation
Output:
Main object types:
● Generic Area
● Intersections
● Road block (and RB connectors)
● Lane (and road/lane dividers, lane edges)
● Baseline path
“Add-on” objects types:
● Crosswalk
● Stop line (various types)
● Precedence Areas
● Traffic Lights
● Walkways
● Parking Area
● Slow zones*

Perception Key components in Autonomous Vehicle
Goal: Understand the world around the vehicle, and classify objects in the environment;
Input:
(Map), Sensor data:
● LiDAR
● Radar
● Camera ..
Output:
Information about the objects in the environment:
position, classification, speed and other information.

Prediction Key components in Autonomous Vehicle
Goal: A system attempts to understand the intents of agents in the environment.
Input:
output- Information about the objects in the environment:
pos, classification and speed;
Output:
Future behaviors for agents; (trajectory + probabilities)

Goal: Provide the controller the safest, correct, predictable and comfortable navigation.
Planner Key components in Autonomous Vehicle
Input:
● Perception: provide us the perceived actual dynamic state of
the environment
● Map: provide the prior information
● Localization: provide the current state estimate of the ego
vehicle
Output:
● Controller: provide a feasible path and bounds (lateral and
longitudinal) for the vehicle to track and stay within.
● Perception: sometimes provide the area affecting our
assessment of behaviors.

Goal: To accurately execute the Planner's requested plan by understanding the vehicle's dynamic state, and
actuating it (e.g., throttle, brake, steering, gear, ...). Optimize for passenger comfort within the bounds of the
Planner's requested plan.
Input:
● Planner
● Localization
Output:
Trajectory, steering, speed or throttle/brake
Controller Key components in Autonomous Vehicle

What’s PnC (Planning and Control) in Autonomous Vehicle?

Basic Planning Control Architecture
● Classical decompose approaches:
○ Breakdown into long, medium, short term horizons
○ Breakdown of spatial path vs velocity planning
○ Homotopy search vs optimization
● Common DARPA urban challenge 2007 structure
Mission/
Route Planning
Behavior Planner/
Decision making
Motion planning/
Local planner Motion Control Vehicle

Mission/Route Planning
Goal: Find preferred route (or routes) over the road network
Input: Start, goal (pick-up/drop-off location), graph, cost function
Output: sequence of lanes/road segments (route)
Common Tech Approach: Graph search (Dijkstra, A*, et al)
Many algorithms shared with local planning methods.
• could plan for lane/connector route rather than
laneGroup/intersection
• Cost function could penalize lane changes, turns (left or right), narrow
lanes, etc.
Mission/
Route Planning
Behavior Planner/
Decision making
Motion planning/
Local planner Motion Control Vehicle

Behavioral Decision Making
Goal: Determine high level actions: Eg. change lane now or later, stick to left or right lane, stop/go for
crosswalk intersection
Input: Planner, localization, Map, Traffic rules, human experience
Output: Planner high level decision
Common Tech Approach:
● Finite State Machine
● Rule based approach: Minimum Violation Planning
● Formal Methods (STL, LTL, process algebra, μ-calculus,...)
● Markov Decision Process
Mission/
Route Planning
Behavior Planner/
Decision making
Motion planning/
Local planner Motion Control Vehicle

Motion planning/Local Planning
Goal: Find higher precision “good” (near optimal wrt cost function) path to execute
Input: Perception, Map, localization
Output: Planed reference path, Trajectory (with speed), Homotopy Space
Common Tech Approach:
- Searching based Methods
- Stochastic Sampling Methods
- MPC
Mission/
Route Planning
Behavior Planner/
Decision making
Motion planning/
Local planner Motion Control Vehicle

Basic Planning Architecture
3 Tier Plan: Mission, Behavior, Local Planner
(Common used in DARPA Urban Challenge 2007).
● Local Planner – Choose finer precision paths,
actions to reach goal and avoid obstacles
● Behavioral Planner – Decision making to interact
with others and follow rules (discrete choices)
● Mission Planner – Set high level goals, i.e., pick-
up/drop-off tasks, route choice
Mission/
Route Planning
Behavior Planner/
Decision making
Motion planning/
Local planner Motion Control Vehicle

Motion Control
Goal: Track the “best“ Trajectory
Input: Planner, localization
Output: Steering, Throttle, Brake
Common Tech Approach: PID, Stanley, Pure pursuit, LQR, MPC
Mission/
Route Planning
Behavior Planner/
Decision making
Motion planning/
Local planner Motion Control Vehicle

Course structure

Course Structure
From developer point of view (low level to high level);
a. How to control the vehicle;
b. How to generate an optimal trajectory;
c. How to generate a path
d. How to choose the best route
● Philosophy: from control to planning
a. Good control is the foundation;
b. Get better understanding of vehicle;
Philosophy of course design

Course Structure
● Model:
○ Vehicle Geometric model
○ Linear kinematic/dynamic vehicle model
○ Nonlinear bicycle vehicle model
● Control theory
○ Classical control theory
○ Modern control theory
● Actual Application
○ Cruise control; ACC (Adaptive cruise control); ABS(Anti-lock brake system)...
○ Trajectory tracking
○ Trajectory optimization
Structure of this course: Control

Course Structure
Introduce the problem first, then we will explain the basic theory. And how to use the algorithm to
solve the actual problem.
3 Tier Mission, Behavior, Local Planner (Common used in DARPA Urban Challenge 2007).
● Local Planner – Choose finer precision paths, actions to reach goal and avoid obstacles
● Behavioral Planner – Decision making to interact with others and follow rules (discrete choices)
● Mission Planner – Set high level goals, i.e., pick-up/drop-off tasks, route choice
Structure of this course: Planning

Course Structure
1. General architecture of autonomous vehicle planning control
2. Vehicle Longitudinal control
3. Vehicle Lateral Control based on Vehicle Geometric Model
4. Vehicle Lateral Control based on Linear Vehicle Dynamics Model
5. Vehicle motion control based on MPC
6. Local Motion Planning
7. Behavior planning
8. Mission Planning
Structure of this course: sessions

Course Structure
Structure of this course: Project
1. ACC design in Vehicle Longitudinal control
2. Trajectory Tracking by using Vehicle Geometric Model
3. Trajectory Tracking by using Linear Vehicle Dynamics Model
4. Trajectory Tracking by using nonlinear Vehicle Dynamics Mode + different method comparison
5. Path planning in the pre-defined scenarios
6. Route Planning in the pre-defined scenarios

Thanks for Listening

## 推荐学习资源

- [CARLA 仿真器文档](https://carla.readthedocs.io/)
- [Baidu Apollo 开源平台](https://apollo.auto/)
- [nuScenes 数据集](https://www.nuscenes.org/)

## 关联技能点

→ `cv-det`、`bev`、`det-3d`、`mot`、`occupancy`、`ad-localization`
