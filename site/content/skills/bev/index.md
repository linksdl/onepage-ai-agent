+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "BEV"
skill_id = "bev"
level = "基础"
status = "learning"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 8
description = "BEV 感知：视图变换（LSS 深度分布/BEVFormer Transformer）、多相机融合、时序 BEV 与占据栅格，含对比表与面试追问链。"
math = true
+++

# BEV 感知

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`bev`

## 技能概述

BEV（Bird's Eye View，鸟瞰图）感知把多个环视相机的图像特征统一变换到鸟瞰坐标系，在 BEV 空间里做检测、分割、占据预测。相比在每张图独立检测再后融合，BEV 让多相机在特征层就融合、天然对齐、便于接下游规划。核心是**视图变换（View Transformation）**：LSS 用深度分布把图像特征"抬"到 3D，BEVFormer 用 Transformer 查询交叉注意力。

主线：**为什么 BEV → 视图变换（LSS vs BEVFormer）→ 多相机/时序融合 → 占据网络 → 应用**。

```mermaid
flowchart TD
    A[多相机图像] --> B[图像 backbone 提特征]
    B --> C{视图变换}
    C --> C1[LSS<br/>预测深度分布 → 体素/pillar → BEV]
    C --> C2[BEVFormer<br/>BEV query + 跨相机/时序注意力]
    C1 & C2 --> D[BEV 特征图]
    D --> E[任务头]
    E --> E1[3D检测]
    E --> E2[车道线/分割]
    E --> E3[占据栅格 Occupancy]
    D --> F[时序融合<br/>BEV 对齐历史帧]
```

## 为什么 BEV

环视多相机各有视野，直接在图像空间检测结果要跨相机去重/关联（后融合，误差累积）。BEV 把特征统一到一个坐标系：多相机信息在特征层自然融合、尺度一致、无重复；且 BEV 表示与规划/控制同坐标系，端到端更顺（见 `e2e-ad`/`cv-det`）。

## 视图变换：LSS vs BEVFormer

**LSS（Lift-Splat-Shoot）**：显式深度方法。对每个图像像素预测一个**深度分布**（categorical depth），把图像特征按深度概率"抬升（Lift）"到 3D 视锥点，再"拍扁（Splat）"到 BEV 网格（体素/pillar 聚合），最后 BEV 卷积。依赖深度估计质量，可解释、工程成熟。

**BEVFormer**：隐式方法。维护一组 BEV 查询网格（BEV queries），每个 query 通过**空间交叉注意力**从多相机图像特征里聚合信息、通过**时序自注意力**融合历史 BEV，无需显式深度监督。端到端学习变换，效果强，但算力大。

| 方法 | 变换方式 | 优点 | 缺点 |
| --- | --- | --- | --- |
| LSS | 显式深度分布 | 可解释、高效 | 依赖深度精度 |
| BEVFormer | Transformer 注意力 | 端到端、强 | 算力大 |
| IPM | 平面假设 Homography | 极简 | 只适地面、忽略高度 |

## 多相机与时序融合

多相机变换要靠**外参**（相机到车体，见 `ad-geo`）把各相机特征投到统一 BEV。时序融合把历史帧 BEV 用 ego-motion 对齐后聚合（BEVDet4D/BEVFormer），能利用时间信息、改善遮挡与速度估计，** Streaming** 场景常用。对齐依赖位姿估计（见 `slam`/`ad-localization`）。

## 占据栅格（Occupancy）

BEV 之上更细的是 **3D 占据网络**（Occupancy Networks）：预测空间每个体素是否被占据及语义，比 3D 框更精细地描述任意形状障碍物（异形车、路障），是纯视觉方案的重要方向（如 Occupancy from camera）。

## 代码：LSS 深度分布升维概念

```python
import torch
# 概念示意：图像特征 [B,C,H,W] + 深度分布 [B,D,H,W] → BEV
def lift_splat(img_feat, depth_prob):
    B,C,H,W = img_feat.shape
    D = depth_prob.shape[1]
    # 每个像素按深度分布复制到 D 个深度 bin（加权）
    feat_3d = img_feat.unsqueeze(2) * depth_prob.unsqueeze(1)   # [B,C,D,H,W]
    feat_3d = feat_3d.flatten(0,1)                               # [B*C,D,H,W]
    # 依相机内外参把 (u,v,d) 投影到 BEV 网格并聚合（splat）
    # bev = scatter_add(feat_3d → bev_grid)  ← 实际需坐标变换+池化
    return feat_3d   # 概念输出
print("LIFT-SPLAT：图像特征 × 深度分布 → 3D 视锥 → BEV 聚合")
```

## 面试追问链

- **Q：为什么要做 BEV 而不是图像空间检测？** → 多相机在特征层融合、无跨相机重复、与规划同坐标系。
- **Q：LSS 和 BEVFormer 的本质区别？** → LSS 显式预测深度再投影；BEVFormer 用注意力隐式学习视图变换。
- **Q：LSS 的深度分布为什么用 categorical？** → 相比回归单一深度，分布能表达不确定性、训练更稳。
- **Q：时序 BEV 融合为什么难？** → 要按 ego-motion 对齐历史帧，位姿误差会造成错位鬼影。
- **Q：占据网络比 3D 检测强在哪？** → 能描述任意形状/异形障碍物，不依赖预定义框。
- **Q：BEV 依赖哪些标定？** → 相机内参、外参（相机-车体）和位姿（见 `ad-geo`/`slam`）。
- **Q：BEV 在端到端自动驾驶里的角色？** → 作为统一感知表征喂给规划/决策模块（见 `e2e-ad`）。
- **Q：IPM 的局限？** → 假设地面平坦、忽略高度，对立体物/上下坡误差大，只能做简单车道线。

<!-- course-full-migration:autodrive:国内首个BEV感知全栈系列学习教程-77b4538e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230420-国内首个BEV感知全栈系列学习教程 · BEV感知算法介绍

一. BEV感知算法介绍
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 BEV感知算法的概念
2 BEV感知算法数据形式
3 BEV开源数据集介绍
4 BEV感知方法分类
5 BEV感知算法的优劣
6 BEV感知算法的应用介绍
7 课程框架介绍与配置

BEV感知算法的概念1.1

BEV感知算法的概念
自动驾驶之心
 什么是BEV?
 Bird’s-Eye-View,鸟瞰图(俯视图)
 尺度变化小
 遮挡小
 什么是感知?
 是一种响应模式,比如人脑对外
界的响应
 什么是算法?
 一种数学模型
 帮助计算机理解不同输入,从而
实现不同任务

BEV感知算法的概念
自动驾驶之心
Li et al., Delving into the Devils of Bird’s-eye-view Perception: A Review, Evaluation and Recipe.
 BEV感知
 BEV感知是一个建立在众多子任务上的
一个概念
 包括,分类、检测、分割等等
 BEV感知输入
 包括毫米波雷达、激光雷达点云、相机
图像等等
 依照输入的不同,BEV感知算法有进一
步的划分

BEV感知算法数据形式1.2

BEV感知算法数据形式
自动驾驶之心
 什么是图像?
 图像是由相机生成的,是将三维世界
中的坐标点(单位为米)映射到二维
图像平面(单位像素)
 图像的优势在于:纹理丰富、成本低
 基于图像的任务、基础模型相对成熟
和完善,比较容易扩展到BEV感知算
法中。

BEV感知算法数据形式
自动驾驶之心
BEVFormer
BEVFusion

BEV感知算法数据形式
自动驾驶之心
 什么是点云?
 点云的基本组成单元是点,点组成的
集合叫点云。
 点云有什么特点?
 稀疏性
 无序性
 是一种3D表征

BEV感知算法数据形式
自动驾驶之心
Point-based
BEVFusion
Voxel-based

BEV开源数据集介绍1.3

BEV开源数据集介绍:KITTI
自动驾驶之心
 KITTI数据怎么采集?
 通过车载相机、激光雷达等传感
器采集
 KITTI数据规模有多大?
 共14999张图像及其对应点云
 其中7481张作为训练集,7518张作为
测试集
 KITTI标注了哪些目标?
 目标类别包括:车、行人和骑车的人
 共计80256个标注对象
https://www.cvlibs.net/datasets/kitti

BEV开源数据集介绍:KITTI
自动驾驶之心

BEV开源数据集介绍:KITTI
自动驾驶之心

BEV开源数据集介绍:KITTI
自动驾驶之心
 转换矩阵
 由于数据采集涉及到多传感器,所以要特别注意多传感器之间的位置关系
 功能:实现从2D图像到3D点云之间的双向转换

BEV开源数据集介绍:KITTI
自动驾驶之心

BEV开源数据集介绍:KITTI
自动驾驶之心
Pedestrian 0.00 0 -0.20 712.40 143.00 810.73 307.92 1.89 0.48 1.20 1.84 1.47 8.41 0.01

BEV开源数据集介绍:nuScenes
自动驾驶之心
 KITTI数据怎么采集?
 通过车载相机、激光雷达等传感
器采集
 KITTI数据规模有多大?
 共14999张图像及其对应点云
 其中7481张作为训练集,7518张作为
测试集
 KITTI标注了哪些目标?
 目标类别包括:车、行人和骑车的人
 共计80256个标注对象
 nuScenes数据怎么采集?
 通过车载相机、激光雷达等传感
器采集
 nuScenes数据规模有多大?
 140 万个相机图像、39 万个激光雷
达扫描结果、140 万个毫米波雷达扫
描结果
 nuScenes标注了哪些目标?
 目标类别包括:细分类别多达23类
 约140万个标注对象

BEV开源数据集介绍:nuScenes
自动驾驶之心
图像数据、点云数据、转换矩阵、目标标注

BEV开源数据集介绍:nuScenes
dataset
|- nuScenes
|- |- maps -Folder for all map files: rasterized .png images and
vectorized .json files.
|- |- samples -Sensor data for keyframes (annotated images).
|- |- sweeps -Sensor data for intermediate frames (unannotated images).
|- |- v1.0-* -JSON tables that include all the meta data and annotations. Each
split (train, val, test, mini) is provided in a separate folder.
自动驾驶之心

BEV开源数据集介绍:nuScenes
自动驾驶之心
 attribute.json: 描绘了一个实例的属性
 calibrated_sensor.json: 车辆上已经校准的特定传感器
(激光雷达/雷达/摄像机)的标定数据
 category.json: 对象类别的分类
 ego_pose.json: 车辆在特定时刻的一个姿态
 instance.json: 一个物体的实例
 log.json: 提取数据的日志的信息
 map.json: 用二值分割掩膜所保存的地图数据
 sample.json: 样例
 sample_annotation.json: 3d bounding box
 sample_data.json: 所有的传感器数据
 scene.json: 场景数据
 sensor.json: 传感器的种类
 visibility.json: 实例的可见性

BEV感知方法分类1.4

BEV感知方法分类:BEV LiDAR
自动驾驶之心
Li et al., Delving into the Devils of Bird’s-eye-view Perception: A Review, Evaluation and Recipe.
 BEV LiDAR的通用模式
 Pre-BEV Feature Extraction:先提取特征,再生成BEV表征,代表性的算法PV-RCNN等
 Post-BEV Feature Extraction:先转换到BEV视图,提取特征,代表性的算法PointPillar等

BEV感知方法分类:BEV LiDAR
自动驾驶之心
 PV-RCNN网络
 Pre-BEV Feature Extraction:point + voxel → BEV feature map
Shi et al., PV-RCNN: Point-Voxel Feature Set Abstraction for 3D Object Detection

BEV感知方法分类:BEV Camera
自动驾驶之心
 BEV Camera的通用模式
 主要包括2D特征提取模块、视角转换模块和3Ddecoder检测模块
Li et al., Delving into the Devils of Bird’s-eye-view Perception: A Review, Evaluation and Recipe.

BEV感知方法分类:BEV Camera
自动驾驶之心
 BEVFormer主体模块
 输入 → 输出
 Backbone、Encoder (Spatial and Temporal)、decoder
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers

BEV感知方法分类:BEV Fusion
自动驾驶之心
Li et al., Delving into the Devils of Bird’s-eye-view Perception: A Review, Evaluation and Recipe.
 BEV Fusion算法的设计,
离不开BEV LiDAR 和 BEV
Camera算法
 BEV Fusion算法的设计,
通常是使用一个fusion模
块进行点云和图像特征的
融合

BEV感知方法分类:BEV Fusion
自动驾驶之心
 BEVFusion主体模块
 图像处理流程、点云处理流程以及BEV融合感知流程

BEV感知算法的优劣1.5

BEV感知算法的优劣
自动驾驶之心
通用3D检测结构 BEV感知算法结构
Li et al., Delving into the Devils of Bird’s-eye-view Perception: A Review, Evaluation and Recipe.

BEV感知算法的概念
自动驾驶之心
 什么是BEV?
 Bird’s-Eye-View,鸟瞰图(俯视图)
 尺度变化小
 遮挡小
 什么是感知?
 是一种响应模式,比如人脑对外
界的响应
 什么是算法?
 一种数学模型
 帮助计算机理解不同输入,从而
实现不同任务

BEV感知算法的优劣
自动驾驶之心
 BEV感知算法对学术研究的意义?
 有利于探讨2D到3D的转换过程;
 有利于利用视觉图像识别远距离物体或
者颜色引导的道路。
 BEV感知算法对工业应用的意义?
 最显著的意义是降低成本。一套LiDAR
设备的成本往往是视觉设备的10倍。
 性能差异?
 BEV感知算法在3D检测任务上,与现有
的点云方案还有一定差距。

BEV感知算法的应用介绍1.6

BEV感知算法的应用介绍
Li et al., Delving into the Devils of Bird’s-eye-view Perception: A Review, Evaluation and Recipe.
自动驾驶之心

BEV感知算法的应用介绍
自动驾驶之心
Tesla Horizon Robotics HAOMO
Li et al., Delving into the Devils of Bird’s-eye-view Perception: A Review, Evaluation and Recipe.

课程框架介绍与配置1.7

课程框架介绍与配置
自动驾驶之心
 第一章 BEV感知算法介绍
 主要是基础概念、基础流程等
 第二章 BEV感知算法基础模块讲解
 主要是视角转换、Transformer等基础模块
 第三章 LiDAR和Camera融合的BEV感知算法
 主要算法和其实战应用
 第四章 基于环视Camera的BEV感知算法
 主要算法和其实战应用
 第五章 BEV感知算法实战介绍
 自己动手搭建一个感知网络

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
39

<!-- course-full-migration:autodrive:国内首个BEV感知全栈系列学习教程-a17d5b85 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230420-国内首个BEV感知全栈系列学习教程 · BEV感知算法基础模块讲解

第二章 BEV感知算法基础模块讲解
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 从2D到3D的转换模块
2 从3D到2D的转换模块
3 BEV感知中的TRANSFORMER

基础模块补充讲解00

基础模块补充讲解:2D图像处理
 图像处理网络基本组成
➢ 卷积层和池化层
➢ 激活函数
 网络层数越深越好吗?
➢ 残差结构
➢ 归一化层
 BEV算法图像处理流程
➢ 多视角输入
➢ Backbone
➢ 多视角输出
自动驾驶之心

基础模块补充讲解:3D特征之点处理方案
自动驾驶之心
 核心动机:如何在3D特征构造时,感知点信息?
 主体结构:围绕如何提取利用点展开
➢ 核心:用两个set abstraction组成特征网络,包括:sampling,grouping和PointNet

基础模块补充讲解:3D特征之体素处理方案
自动驾驶之心
 核心动机:如何在3D特征构造时,感知点信息?
 主体结构:围绕如何提取利用点展开
➢ 核心:将点云先划分为体素,提取体素内特征,进一步地再提取体素的稀疏表示

从2D到3D的转换模块01

从2D到3D的转换模块
自动驾驶之心
 核心动机:目前在自动驾驶领域,比较火的一类研究方向是基于采集到的环视图像信息,
去构建BEV视角下的特征完成自动驾驶感知的相关任务。所以如何准确的完成从相机视
角向BEV视角下的转变就变得由为重要。

从2D到3D的转换模块
自动驾驶之心
Zc
x
y
1
=
f 0 0
0 f 0
0 0 1
0
0
0
Xc
Yc
Zc
1
深度坐标
图像坐标
相机内参矩阵
世界坐标

从2D到3D的转换模块:LSS (Lift, Splat and Shoot)
自动驾驶之心
 核心动机:如何构建BEV空间?
 主体结构:围绕深度分布展开
➢ 核心:利用Lift模块做深度分布,利用Splat做特征映射,利用Shoot做结果预测

从2D到3D的转换模块:LSS (Lift, Splat and Shoot)
自动驾驶之心
 核心动机:如何重建图像深度信息?
 主体结构:围绕深度分布展开
➢ 核心:先为每个像素生成所有可能深度的一系列点,再为每个点生成特征

从2D到3D的转换模块:Pseudo LiDAR
自动驾驶之心
 核心动机:如何重建图像连续深度而非离散深度分布?
 主体结构:围绕连续深度预测展开
➢ 核心:先预测深度图,再根据原始图像和深度图映射至3D点云空间

从3D到2D的转换模块02

从3D到2D的转换模块
自动驾驶之心
 核心动机:从2D到3D构建BEV空间
 主体结构:围绕深度分布展开
➢ 核心:利用深度分布,从环视图像到BEV空间的映射方向

从3D到2D的转换模块
自动驾驶之心
 核心动机:从3D到2D构建BEV空间
 主体结构:围绕特征查询展开
➢ 核心:利用BEV空间的参考点,从多模态输入中查询对应特征

从3D到2D的转换模块:Explicit Mapping
自动驾驶之心
 核心动机:从3D到2D构建BEV空间,是否需要完整构建BEV空间?
 主体结构:利用3d object query进行2d image feature查询
➢ 核心:并没有完整地表示出整个BEV空间,而是一种稀疏表示,效率较高

从3D到2D的转换模块:Explicit Mapping
自动驾驶之心
 核心动机:从3D到2D构建BEV空间
 主体结构:围绕特征查询展开
➢ 核心:利用不同的骨干网络提取多模态特征,再根据查询点聚合多模态特征

从3D到2D的转换模块:Implicit Mapping
自动驾驶之心
 核心动机:从3D到2D构建BEV空间,是否需要完整构建BEV空间?
 主体结构:利用3d object query进行2d image feature查询
➢ 核心:并没有完整地表示出整个BEV空间,而是一种稀疏表示,效率较高

从3D到2D的转换模块:Implicit Mapping
自动驾驶之心
 核心动机:从3D到2D构建BEV空间,是否需要显性的2D-3D映射关系?
 主体结构:构造3d object query和2d image feature间的关系
➢ 核心:将3D坐标的位置信息编码为图像特征,生成3D position-aware的特征

BEV感知中的Transformer03

BEV感知中的Transformer
自动驾驶之心
 什么是注意力?
➢ 我们可以通过眼睛看到各种各样
的事物,感知大量信息。因为人
的选择能力,可以选择重要的信
息,而忽视不重要信息。
 有哪些注意力?
➢ 通道注意力机制;
➢ 空间注意力机制;
➢ 混合注意力机制;
➢ 自注意力机制机制;
➢ ......

BEV感知中的Transformer:空间注意力之STN
自动驾驶之心
 核心动机:在空间中捕获重要区域特征
 主体结构:
➢ 核心:局部网络、参数化网络采样(网络生成器)和差分图像采样

BEV感知中的Transformer:通道注意力之SENet
自动驾驶之心
 核心动机:在通道中捕获重要区域特征
 主体结构:
➢ 核心:全局池化、权重预测,为每一个通道给不同的权重

BEV感知中的Transformer:混合注意力之CBAM
自动驾驶之心
 什么是通道注意力?
➢ 在通道C维度对特征进行的增强或
削弱。
 什么是空间注意力?
➢ 在空间HW维度对特征进行的增强
或削弱。
 什么是混合注意力?
➢ 同时经过了通道和空间两个注意
力机制的处理,自适应细化特征。

BEV感知中的Transformer:Self-Attention
自动驾驶之心
 核心动机:计算给定的input sequence各个位置之间彼此的影响力大小
 主体结构:
➢ 核心:查询向量Query,键值向量Key,值向量Value,相似度计算。

BEV感知中的Transformer:ViT
自动驾驶之心
 核心动机:如何让Transformer处理视觉任务?
 主体结构:
➢ 核心:将图像转换为序列化表示,一张图片无重叠切分成固定大小的Patches

BEV感知中的Transformer:SwinTransformer
自动驾驶之心
 什么是ViT?
➢ 对于整张图做self-attention
➢ 一直保持16倍下采样
 什么是Swin Transformer?
➢ 在window内部做self-attention
➢ 层级结构,类似FPN,抽取不同
层次的视觉特征,使其更适合分
割检测等任务。有一个分辨率逐
渐降低的过程,分别是4倍,8倍,
16倍下采样

BEV感知中的Transformer:DETR
自动驾驶之心

BEV感知中的Transformer:DETR3D
自动驾驶之心

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
31

<!-- course-full-migration:autodrive:国内首个BEV感知全栈系列学习教程-4c2118f1 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230420-国内首个BEV感知全栈系列学习教程 · Lidar和Camera融合感知算法

3.1-3.3 融合算法简介
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 融合背景介绍
2 融合思路介绍
3 融合性能优劣

融合背景介绍3.1

融合背景介绍
自动驾驶之心
Huang et al., Multi-modal Sensor Fusion for Auto Driving Perception: A Survey
 BEV感知
➢ BEV感知是一个建立在众多子任务上的
一个概念
➢ 包括,分类、检测、分割等等
 BEV感知输入
➢ 包括毫米波雷达、激光雷达点云、相机
图像等等
➢ 依照输入的不同,BEV感知算法有进一
步的划分

融合背景介绍
自动驾驶之心
Huang et al., Multi-modal Sensor Fusion for Auto Driving Perception: A Survey
 融合方案
➢ 多模态传感器融合意味着信息互补、稳定,是自动驾驶感知的重要一环。

融合思路介绍3.2

融合思路介绍
自动驾驶之心
Huang et al., Multi-modal Sensor Fusion for Auto Driving Perception: A Survey
 融合方案
➢ 前融合(数据级融合)指通过空间对齐直接融合不同模态的原始传感器数据。
➢ 深度融合(特征级融合)指通过级联或者元素相乘在特征空间中融合跨模态数据。
➢ 后融合(目标级融合)指将各模态模型的预测结果进行融合,做出最终决策。

融合思路介绍
自动驾驶之心
Huang et al., Multi-modal Sensor Fusion for Auto Driving Perception: A Survey
 Asymmetry-fusion
➢ Data+Feature
 Early-Fusion
➢ Data+Data
 Deep Fusion
➢ Feature+Feature
 late Fusion
➢ Object+object

融合思路介绍
自动驾驶之心
Huang et al., Multi-modal Sensor Fusion for Auto Driving Perception: A Survey

融合思路介绍
自动驾驶之心
Huang et al., Multi-modal Sensor Fusion for Auto Driving Perception: A Survey
 主体结构:围绕如何融合展开
➢ 包括相机模块Camera Stream,点云模块LiDAR Stream以及融合模块

融合性能优劣3.3

融合性能优劣

融合性能优劣
 mean Average Precision mAP:最常用的评价指标之一了,不过nuScenes使用的是距离度量,而非IoU
 mean Average Translation Error (mATE):平均平移误差,单位是m
 mean Average Scale Error (mASE):平均尺寸误差,以IoU作为度量
 mean Average Orientation Error (mAOE):平均角度误差,以弧度值作为度量
 mean Average Velocity Error (mAVE):平均速度误差,m/s
 mean Average Attribute Error (mAAE):平均属性错误,1−acc, 其中acc 为类别分类准确度
 nuScenes detection score (NDS):一半基于检测性能(mAP),而另一半基于检测性能根据位置、大
小、方向、属性和速度度量的检测质量

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
15

3.4 算法讲解 BEV-SAN
ACCURATE BEV 3D OBJECT DETECTION VIA SLICE ATTENTION NETWORKS
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

BEV-SAN 算法动机&开创性思路
自动驾驶之心
 BEV算法的通用组成部分
➢ RGB/LiDAR特征提取模块
➢ BEV特征构造模块
➢ 检测头模块
 BEV-SAN算法动机
➢ 主要针对BEV特征构造模块
➢ 已有算法专注于沿高度维度展平BEV空间,因此
丢失了高度信息。例如,障碍物与卡车目标往
往处于不同的高度平面上,高度压缩会使得这
两类目标区分性特征丢失。
➢ 因此,作者的核心设计是切片注意力网络
(Slice Attention Network),以此突出目标高度
信息。
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.

主体结构02

BEV-SAN 主体结构
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
 核心动机:如何在BEV特征构造时,感知高度信息?
 主体结构:围绕如何提取利用高度特征展开。
➢ 挑战一:如何选择特征提取的高度范围?(作者提出LIDAR-guided sampling for slice attention)
➢ 挑战二:如何融合多级特征? (作者提出Fusion Transformer,同时融合全局和局部特征)
通用BEV模块 挑战一解决方案 挑战二解决方案

BEV-SAN 主体结构:通用BEV模块
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
挑战一解决方案
 输入:多视角输入RGB数据
 2D Encoder:通用特征提取网络ResNet-50
 View Transformer:视角转换模块,通过映射关系计算BEV特征
 Voxel Pooling:池化模块,用于提取目标级特征
挑战二解决方案
Ik : 3 × H × W Fk: C × Hf × Wf Dk: D × Hf × Wf Vk: C × D × Hf × Wf维度变化:

BEV-SAN 主体结构:Slice Attention (切片注意力)
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
通用BEV模块 挑战一解决方案 挑战二解决方案
 全局切片:覆盖BEV空间的整体高度范围(查全)
 局部切片:关注不同高度段的信息(查细)
 挑战:如何划分高度段?(作者提出利用点云引导的采样策略,LiDAR-guided Sampling)
define the slice using the height range in BEV space

BEV-SAN 主体结构:Slice Attention (切片注意力)
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
 全局切片:
➢ 三种高度范围[−6,4],[−5,3],[−4,2];
➢ 由于BEV特征中的高度信息被视为通道
维度,因此采用通道注意力机制自适
应地聚合多个级别的全局切片。
 局部切片:
➢ 覆盖不同高度段的信息,[−6; −3], [−3;
−2], [−2; −1],[−1; 0], [0; 2] 和 [2; 4];
➢ 与全局切片类似,将通道注意力机制
应用在局部区间,有效地聚合了不同
高度的信息。
Bsgi
Bsl j

BEV-SAN 主体结构:Multi-level BEV Fusion
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
 主体流程:多级特征融合模块包括两个阶段
 第一阶段:基于SE(Squeeze-and-Excitation)结构分别对局部切片和全局切片特征进行通道间的融合
 第二阶段:基于Transformer融合一阶段得到的全局特征和局部特征。
通用BEV模块 挑战一解决方案 挑战二解决方案
Bsgi
Bsl j

BEV-SAN 主体结构:Multi-level BEV Fusion
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
第一阶段:基于SE模块的通道间加权 第二阶段:基于Transformer的全局局部加权
 SE模块的创新点在于:关注通道之间的关系,
希望模型可以自动学习到不同通道特征的重
要程度。
 利用两个Transformer网络,关注空间特征和
全局局部特征对之间的关系。
Bsl j : J × C × He × We
Bg
Bl
Bl: J × He × We
维度变化:

损失函数03

BEV-SAN 损失函数
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.

性能对比04

BEV-SAN 性能对比
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
 详细实验设置
实验数据集 评价指标 基础框架 输入尺寸 学习率 批处理大小 显卡型号 迭代次数
nuScenes mAP、NDS、ATE、ASE、AOE、AVE、AAE ResNet-50 [256, 704] 2e-4 6 8 V100 40epoch

BEV-SAN 性能对比
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
 nuScene整体性能对比
➢ 没有使用CBGS策略时,SANet在各类中均优于基准BEVDepth, Traffic cone类别的性能增益达到0.038;
➢ 使用CBGS时,SANet也显示出显著的改进,Bicycle类提高0.032,Traffic cone类提高0.023;

BEV-SAN 性能对比
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.

BEV-SAN 性能对比
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.

BEV-SAN 性能对比
自动驾驶之心
Chi et al., Accurate BEV 3D Object Detection via Slice Attention Networks.
 SAN局限
➢ 有参数量和计算耗时的提升,构建局部特征和全局特征带来较大的耗时;
➢ SAN对于高度值以及高度分布比较敏感;
 SAN未来可能改进的方向
➢ 设计计算较小损耗的注意力模块,提取全局和局部特征;
➢ 如何将SAN网络应用到其余的BEV检测框架中,比如BEVFormer?

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
21

3.5 算法讲解 BEVFUSION
A SIMPLE AND ROBUST LIDAR-CAMERA FUSION FRAMEWORK
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

BEVFusion 算法动机&开创性思路
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 核心动机:场景级BEV融合
 主体结构:围绕如何融合展开
➢ 如何区分现有的融合方案:Point-level、Feature-level以及BEVFsuion

主体结构02

BEVFusion 主体结构
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 主体结构:围绕如何融合展开
➢ 包括相机模块Camera Stream,点云模块LiDAR Stream以及融合模块

BEVFusion 主体结构:Camera Stream
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 Camera Stream设计流程:
➢ 输入:多视角图像
➢ 步骤1:2D Backbone提取基础图像特征
➢ 步骤2:FPN+ADP,多尺度特征融合
➢ 步骤3:2D → 3D特征转换模块
➢ 步骤4:3D → BEV特征编码模块
➢ 输出:Camera BEV Features
 FPN+ADP设计流程:
➢ 输入:基础图像特征
➢ 步骤1:每层特征使用ADP模块
➢ 步骤2:ADP模块包括上采样、池化、卷积
➢ 步骤3:多层特征融合
➢ 输出:多尺度融合特征

BEVFusion 主体结构:Camera Stream
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 Camera Stream设计流程:
➢ 输入:多视角图像
➢ 步骤1:2D Backbone提取基础图像特征
➢ 步骤2:FPN+ADP,多尺度特征融合
➢ 步骤3:2D → 3D特征转换模块
➢ 步骤4:3D → BEV特征编码模块
➢ 输出:Camera BEV Features
 2D → 3D 特征转换设计流程:
➢ 输入:多尺度融合特征
➢ 步骤1:深度分布估计
➢ 步骤2:2D到3D投影计算
➢ 输出:3D伪体素特征

BEVFusion 主体结构:Camera Stream
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 Camera Stream设计流程:
➢ 输入:多视角图像
➢ 步骤1:2D Backbone提取基础图像特征
➢ 步骤2:FPN+ADP,多尺度特征融合
➢ 步骤3:2D → 3D特征转换模块
➢ 步骤4:3D → BEV特征编码模块
➢ 输出:Camera BEV Features
 3D → BEV 特征编码设计流程:
➢ 输入:3D伪体素特征
➢ 步骤1:伪体素张量压缩
➢ 步骤2:通道维度压缩
➢ 输出:BEV空间特征

BEVFusion 主体结构
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 主体结构:围绕如何融合展开
➢ 包括相机模块Camera Stream,点云模块LiDAR Stream以及融合模块

BEVFusion 主体结构:LiDAR Stream
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 LiDAR Stream设计流程:
➢ 输入:原始点云
➢ 主要步骤:通过3D Backbone,处理原始点云数据,同时压缩到BEV空间,生成BEV特征
➢ 输出:LiDAR BEV Features

BEVFusion 主体结构
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 主体结构:围绕如何融合展开
➢ 包括相机模块Camera Stream,点云模块LiDAR Stream以及融合模块

BEVFusion 主体结构:Fusion Module
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 Fusion Module设计流程:
➢ 输入:点云和图像BEV特征
➢ 步骤1:按通道维度级联点云和图像BEV特征,再通过卷积网络提取级联后的特征
➢ 步骤2:通过全局平均池化和卷积预测,实现对级联特征的自适应挑选
➢ 输出:融合后的特征

损失函数03

BEVFusion 损失函数
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 主体结构:围绕如何融合展开
➢ 包括相机模块Camera Stream,点云模块LiDAR Stream以及融合模块

BEVFusion 损失函数
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework
 主体结构:围绕如何融合展开
➢ 包括相机模块Camera Stream,点云模块LiDAR Stream以及融合模块
➢ 这篇工作也叫BEVFusion,arXiv: 2205.13542;

性能对比04

BEVFusion 性能对比
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework

BEVFusion 性能对比
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework

BEVFusion 性能对比
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework

BEVFusion 性能对比
自动驾驶之心
Liang et al., BEVFusion:  A Simple and Robust LiDAR-Camera Fusion Framework

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
23

<!-- course-full-migration:autodrive:国内首个BEV感知全栈系列学习教程-a21bcc80 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230420-国内首个BEV感知全栈系列学习教程 · 基于环视Camera的BEV感知算法

4.1-4.3 环视感知算法简介
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 环视背景介绍
2 环视思路介绍
3 主流基于环视CAMERA的算法详解

环视背景介绍4.1

环视背景介绍
自动驾驶之心
 为什么要环视传感器?
➢ 在环视讨论之前,先来了解一下为什
么需要摄像头?与其他传感器相比,
相机具有最密集的信息,这使得从它
们中提取的信息非常具有挑战性,但
同时也是最有用的。
➢ 与其他基于激光的传感器相比,相机
也是最便宜的传感器之一,而且在探
测长距离物体方面非常好。
 为什么要BEV?

环视思路介绍4.2

环视思路介绍
自动驾驶之心

主流基于环视Camera
的算法详解4.3

DETR3D
自动驾驶之心
 主体结构:围绕如何融合展开
➢ 包括图像特征提取模块,特征转换模块,预测和损失计算模块
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

BEVFormer 主体结构
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 主体模块
➢ 输入 → 输出
➢ Backbone、Encoder (Spatial and Temporal)、decoder

BEVDet主体结构
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 主体结构:
➢ 包括图像特征编码模块,视角转换模块,BEV空间编码模块,检测头

PETR主体结构
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 主体结构:围绕隐式映射展开
➢ 包括图像特征提取模块,3D编码模块,解码模块和损失计算模块

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 主体结构:核心内容围绕深度估计展开
➢ 包括图像特征提取模块,视角转换模块,BEV特征编码模块和检测模块

BEVDistill主体结构
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION
 主体结构:核心内容围绕特征蒸馏展开
➢ 包括LiDAR Stream,Camera Stream,Feature Distillation

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
15

4.4 算法讲解 DETR3D
3D OBJECT DETECTION FROM MULTI-VIEW IMAGES VIA 3D-TO-2D QUERIES
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

DETR3D 算法动机&开创性思路
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 核心动机:如何构建BEV空间?
 主体结构:围绕深度分布展开
➢ 核心:利用Lift模块做深度分布,利用Splat做特征映射,利用Shoot做结果预测

DETR3D 算法动机&开创性思路
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 核心动机:如何重建图像连续深度而非离散深度分布?
 主体结构:围绕连续深度预测展开
➢ 核心:先预测深度图,再根据原始图像和深度图映射至3D点云空间

DETR3D 算法动机&开创性思路
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 核心动机:从3D到2D构建BEV空间,是否需要完整构建BEV空间?
 主体结构:利用3d object query进行2d image feature查询
➢ 核心:并没有完整地表示出整个BEV空间,而是一种稀疏表示,效率较高

主体结构02

DETR3D 主体结构
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 主体结构:围绕如何融合展开
➢ 包括图像特征提取模块,特征转换模块,预测和损失计算模块

DETR3D 主体结构
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 Image Feature Extraction设计流程:
➢ 输入:多视角图像,相机内外参
➢ 步骤1:2D Backbone提取基础图像特征
➢ 步骤2:FPN,多尺度特征融合
➢ 输出:Camera Features

DETR3D 主体结构
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 特征转换模块设计流程:
➢ 输入:多视角图像特征以及
Object Queries
➢ 步骤1:提取reference points
➢ 步骤2:points → image pixels
➢ 步骤3:图像特征提取
➢ 步骤4:2D特征优化3D物体表征
➢ 输出:Object Features

DETR3D 主体结构
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 预测模块设计流程:
➢ 输入:Object Query Features
➢ 主要步骤:通过多级、多相机特征,预测最终的3D检测结果
➢ 输出:预测的检测框及其类别

损失函数03

DETR3D 损失函数
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

DETR3D 损失函数
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 主体结构:围绕如何融合展开
➢ 包括图像特征提取模块,特征转换模块,预测和损失计算模块

DETR3D 损失函数
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

性能对比04

DETR3D 性能对比
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

DETR3D 性能对比
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

DETR3D 性能对比
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

DETR3D 性能对比
自动驾驶之心
Wang et al., DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
22

4.5 算法讲解 BEVFORMER
BEVFORMER: LEARNING BIRD’S-EYE-VIEW REPRESENTATION FROM MULTI -
CAMERA IMAGES VIA SPATIOTEMPORAL TRANSFORMERS
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比
5 BEVFORMERV2

算法动机&开创性思路01

BEVFormer 算法动机&开创性思路
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 算法动机及开创性思路
➢ Spatiotemporal Transformer
➢ Generating BEV Representation

BEVFormer 算法动机&开创性思路
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 什么是BEV表征?
➢ 第一,是一个重构空间
➢ 第二,是一个多传感器融合的空间
➢ 第三,是固定视角(俯视视角)的空间

BEVFormer 算法动机&开创性思路
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 什么是Transformer?
➢ 其实就是视觉注意力,突出强调视觉重要部分

BEVFormer 算法动机&开创性思路
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 什么是Transformer?
➢ 其实就是视觉注意力,突出强调视觉重要部分
Squeeze and Excitation(SE)

主体结构02

BEVFormer 主体结构
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 主体模块
➢ 输入 → 输出
➢ Backbone、Encoder (Spatial and Temporal)、decoder

BEVFormer 主体结构 :Backbone
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 Backbone模块
➢ 输入 → 输出
➢ 实现的功能:原始图像 → 卷积图像特征

BEVFormer 主体结构 :SpatialTemporal Attention
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 Backbone模块
➢ 输入 → 输出
➢ 实现的功能:卷积图像特征、历史BEV特征、BEV query → 当前BEV 特征

BEVFormer 主体结构 : Temporal Attention
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 主要考虑以下方面
➢ 第一,如何引入前一时刻特征?
➢ 第二,考虑不同帧中车的偏移量不同,如何选择需要的呢?
Deformable Attention

BEVFormer 主体结构 : Spatial Attention
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers
 主要考虑以下方面
➢ 第一,还是讨论如何选择需要的特征呢?
➢ 第二,如何建模高度信息?
Deformable Attention

损失函数03

BEVFormer 损失函数
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers

性能对比04

BEVFormer 性能对比:Backbone
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers

BEVFormer 性能对比:temporal attention
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers

BEVFormer 性能对比:attention
自动驾驶之心
Li et al., BEVFormer: Learning Bird’s-Eye-View Representation from Multi -Camera Images via Spatiotemporal Transformers

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
21

4.6 算法讲解 BEVDET
BEVDET: HIGH-PERFORMANCE MULTI-CAMERA 3D
OBJECT DETECTION IN BIRD-EYE-VIEW
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

BEVDet算法动机&开创性思路
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 核心动机:从2D到3D构建BEV空间
 主体结构:围绕深度分布展开
➢ 核心:利用深度分布,从环视图像到BEV空间的映射方向

主体结构02

BEVDet主体结构
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 主体结构:
➢ 包括图像特征编码模块,视角转换模块,BEV空间编码模块,检测头

BEVDet主体结构
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 Image-view Encoder设计流程:
➢ 输入:多视角图像
➢ 步骤1:2D Backbone提取基础图像特征
➢ 步骤2:多尺度特征融合
➢ 输出:Camera Features

BEVDet主体结构
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 View Transformer设计流程:
➢ 输入:多视角图像特征
➢ 步骤1:深度分布预测
➢ 步骤2:2D → 3D 特征映射
➢ 输出:3D视锥特征(伪体素)

BEVDet主体结构
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 BEV Encoder设计流程:
➢ 输入: 3D视锥特征(伪体素)
➢ 步骤1:Pooling
➢ 步骤2:多尺度融合
➢ 输出:BEV空间特征

BEVDet主体结构
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 数据增广:
➢ Image层面的增广并不会改变BEV空间结构,所以BEVDet的增广应用于View Transformer模块后

BEVDet主体结构
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View
 Scale-NMS设计流程:
➢ 输入:检测结果
➢ 主要步骤:通过Scaling → NMS → Rescaling 步骤,去除误检框
➢ 输出:后处理结果

损失函数03

BEVDet损失函数
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View

性能对比04

BEVDet性能对比
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View

BEVDet性能对比
自动驾驶之心
Huang et al., BEVDet: High-Performance Multi-Camera 3D Object Detection in Bird-Eye-View

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
18

4.7 算法讲解 BEVDET4D
BEVDET4D: EXPLOIT TEMPORAL CUES IN MULTI-CAMERA 3D OBJECT
DETECTION
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

BEVDet4D算法动机&开创性思路
自动驾驶之心
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection
 主体结构:
➢ 包括图像特征编码模块,视角转换模块,BEV空间编码模块,检测头

BEVDet4D算法动机&开创性思路
自动驾驶之心
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection

主体结构02

BEVDet4D主体结构
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection
 核心思路:
➢ 与BEVDet相比,BEVDet4D的核心就是时序信息的引入,通过历史帧的辅助,提高检测性能

BEVDet4D主体结构
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection
 核心思路:
➢ 两帧BEV特征的融合,把前一帧的BEV特征根据自车的运动信息与当前帧BEV特征对齐

BEVDet4D主体结构
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection
 核心思路:
➢ 两帧BEV特征的融合,把前一帧的BEV特征根据自车的运动信息与当前帧BEV特征对齐

损失函数03

BEVDet4D损失函数
自动驾驶之心
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection
 核心思路:
➢ 与BEVDet相比,BEVDet4D的核心就是时序信息的引入,通过历史帧的辅助,提高检测性能

性能对比04

BEVDet4D性能对比
自动驾驶之心
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection

BEVDet4D性能对比
自动驾驶之心
Huang et al., BEVDet4D: Exploit Temporal Cues in Multi-camera 3D Object Detection

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
16

4.8 算法讲解 PETR
POSITION EMBEDDING TRANSFORMATION FOR
MULTI-VIEW 3D OBJECT DETECTION
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

PETR算法动机&开创性思路
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 核心动机:从3D到2D构建BEV空间,是否需要完整构建BEV空间?
 主体结构:利用3d object query进行2d image feature查询
➢ 核心:并没有完整地表示出整个BEV空间,而是一种稀疏表示,效率较高
1
2
34
5

PETR算法动机&开创性思路
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 DETR设计流程:
➢ 输入1:2D位置编码
➢ 输入2:Object Query
➢ 解码模块:Decoder
 DETR3D设计流程:
➢ 输入1: Object Query
➢ 流程1:提取ref point
➢ 流程2:采样图像特征
➢ 解码模块:Decoder
 PETR设计流程:
➢ 输入1:3D位置编码
➢ 输入2:Object Query
➢ 解码模块:Decoder

主体结构02

PETR主体结构
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 主体结构:围绕隐式映射展开
➢ 包括图像特征提取模块、3D坐标生成模块、3D位置编码模块、 query生成模块以及解码模块
Ii: 3 × HI × WI
Fi 2d: C × HF × WF
Fi 3d: C × HF × WF

PETR主体结构
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 Image-view Encoder设计流程:
➢ 输入:多视角图像
➢ 步骤:2D Backbone
➢ 输出:Camera Features
 3D Coordinates Generator设计流程:
➢ 输入:图像空间
➢ 步骤:视角转换
➢ 输出:3D空间
Ii: 3 × HI × WI
Fi 2d: C × HF × WF

PETR主体结构
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 3D Coordinates Generator设计流程:
1. 将相机视锥空间离散成大小为 的网格,
网格中的每一个点用
表示;
2. 以nuScene为例,包含6个视角的相机图像,相机i的
视锥空间中的一个点j在3D世界空间的坐标用
表示;
3. 通过相机内外参可以将相机视锥空间转换到3D世界
坐标 ,Ki是相机i的转换矩阵。
4.    最后进行归一化。
图1 DGSN的空间转换示例
https://zhuanlan.zhihu.com/p/508238456 图2 3D世界空间
ud
vd
d
1
= K
xij
yij
zij
1
pj m pij 3d

PETR主体结构
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 3D Position Encoder设计流程:
➢ 输入1:2D图像特征
➢ 输入2:3D坐标
➢ 步骤:特征-坐标自适应映射
➢ 输出:3D Position-aware Feature
 Decoder设计流程:
➢ 输入1: 3D Position-aware Feature
➢ 输入2:Object Query
➢ 步骤:特征 → 目标
➢ 输出:连接预测模块,得到检测结果
Fi 2d
pi 3d
公式3:

PETR主体结构
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 3D Position Encoder设计流程:
➢ 输入1:2D图像特征
➢ 输入2:3D坐标
➢ 步骤:特征-坐标自适应映射
➢ 输出:3D Position-aware Feature
 特征-坐标自适应映射设计流程:
➢ 步骤1:2D特征卷积进行通道降维
➢ 步骤2:3D坐标进行位置编码
➢ 步骤3:特征整合,再展平

PETR主体结构
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection
 3D Position Encoder设计流程:
➢ 输入1:2D图像特征
➢ 输入2:3D坐标
➢ 步骤:特征-坐标自适应映射
➢ 输出:3D Position-aware Feature
 Decoder设计流程:
➢ 输入1: 3D Position-aware Feature
➢ 输入2:Object Query
➢ 步骤:特征 → 目标
➢ 输出:连接预测模块,得到检测结果

损失函数03

PETR损失函数
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection

性能对比04

PETR性能对比
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection

PETR性能对比
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection

PETR性能对比
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection

PETR性能对比
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection

PETR性能对比
自动驾驶之心
Liu et al., PETR: Position Embedding Transformation for Multi-View 3D Object Detection

PETR V2
自动驾驶之心
Liu et al., PETRv2: A Unified Framework for 3D Perception from Multi-Camera Images
1 2 3

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
23

4.9 算法讲解 BEVDEPTH
ACQUISITION OF RELIABLE DEPTH FOR MULTI-VIEW 3D OBJECT DETECTION
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

BEVDetph算法动机&开创性思路
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 2D → 3D
➢ 方式一:类似LSS式,离散深度分布;
➢ 方式二:类似伪点云,连续深度估计;
 现有方式的缺点
➢ 没有明确的深度监督,很难输出准确的
深度感知
➢ 深度子网络不能充分利用相机的内外参
数,无法有效推断像素深度
➢ 相同的分辨率输入,相同的主干网络,
基于深度的目标检测器速度较慢

BEVDetph算法动机&开创性思路
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection

主体结构02

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 主体结构:核心内容围绕深度估计展开
➢ 包括图像特征提取模块,视角转换模块,BEV特征编码模块和检测模块

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 Image-view Encoder设计流程:
➢ 输入:多视角图像
➢ 步骤:2D Backbone
➢ 输出:Image Features

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 视角转换设计流程:
➢ 输入:Image Features
➢ 步骤1:深度估计
➢ 步骤2:2D → 3D 特征映射
➢ 输出:3D 视锥特征
 深度估计模块设计流程:
➢ 输入1:Image Features
➢ 输入2:相机参数
➢ 步骤:Depth Net
➢ 输出:深度分布

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 深度估计模块设计流程:
➢ 输入1:Image Features
➢ 输入2:相机参数
➢ 步骤1:利用MLP,将相机参数特征化
➢ 步骤2:Squeeze-and-Extraction
➢ 步骤3:相机参数特征对特征加权
➢ 步骤4:残差操作
➢ 步骤5:DCN,可形变卷积
➢ 输出:深度分布

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 视角转换设计流程:
➢ 输入:Image Features
➢ 步骤1:深度估计
➢ 步骤2:2D → 3D 特征映射
➢ 输出:3D 视锥特征
 深度估计模块设计流程:
➢ 输入1:Image Features
➢ 输入2:相机参数
➢ 步骤:Depth Net
➢ 输出:深度分布

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 BEV特征编码设计流程:
➢ 输入:3D视锥特征
➢ 步骤1:深度修正
➢ 步骤2:高效体素池化
➢ 输出:BEV Feature

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 主体结构:核心内容围绕体素池化加速展开
➢ 主要想法是为每个截锥特征分配一个CUDA线程,该线程用于将该特征添加到相应的BEV网格中;用改进
的高效体素化替换原来的体素池化操作可以将BEVDepth加速到3倍。

损失函数03

BEVDetph损失函数
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
深度 loss 检测 loss

性能对比04

BEVDetph性能对比
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection

BEVDetph性能对比
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection

BEVDetph性能对比
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
21

4.10 算法讲解 BEVDISTILL
BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT
DETECTION
主 讲:柒柒
单 位:上海交通大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 算法动机&开创性思路
2 主体结构
3 损失函数
4 性能对比

算法动机&开创性思路01

BEVDistill算法动机&开创性思路
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION
 主体结构:围绕如何融合展开
➢ 包括相机模块Camera Stream,点云模块LiDAR Stream以及融合模块

BEVDistill算法动机&开创性思路
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION

主体结构02

BEVDistill主体结构
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION
 主体结构:核心内容围绕特征蒸馏展开
➢ 包括LiDAR Stream,Camera Stream,Feature Distillation

BEVDistill主体结构
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION
 BEVDistill 整体设计流程:
➢ 输入:3D Points及Camera images
➢ 步骤1:LiDAR Stream
➢ 步骤2:Camera Stream
➢ 步骤3:Distillation
➢ 输出:检测结果
 LiDAR Stream 整体设计流程:
➢ 输入:3D Points
➢ 步骤1:3D Backbone
➢ 步骤2:DETR Encoder,生成BEV Feature
➢ 步骤3:DETR Decoder
➢ 输出:检测结果

BEVDistill主体结构
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION
 BEVDistill 整体设计流程:
➢ 输入:3D Points及Camera images
➢ 步骤1:LiDAR Stream
➢ 步骤2:Camera Stream
➢ 步骤3:Distillation
➢ 输出:检测结果
 Camera Stream 整体设计流程:
➢ 输入:Camera images
➢ 步骤1:2D Backbone
➢ 步骤2:DETR Encoder,生成BEV Feature
➢ 步骤3:DETR Decoder
➢ 输出:检测结果

BEVDistill主体结构
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION
 BEVDistill 整体设计流程:
➢ 输入:3D Points及Camera images
➢ 步骤1:LiDAR Stream
➢ 步骤2:Camera Stream
➢ 步骤3:Distillation
➢ 输出:检测结果
 Distillation 整体设计流程:
➢ 输入1:BEV Feature
➢ 输入2:双流检测结果
➢ 步骤1:Dense Feature Distillation
➢ 步骤2:Sparse Instance Distillation

损失函数03

BEVDistill损失函数
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION
检测 loss
Feature loss Instance loss

性能对比04

BEVDistill性能对比
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION

BEVDistill性能对比
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION

BEVDistill性能对比
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION

BEVDistill性能对比
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION

BEVDistill性能对比
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION

BEVDistill性能对比
自动驾驶之心
Chen et al., BEVDISTILL: CROSS-MODAL BEV DISTILLATION FOR MULTI-VIEW 3D OBJECT DETECTION

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
更多硬核干货
公众号
知识星球
21

<!-- course-full-migration:autodrive:单目3D与单目BEV全栈教程-34820f13 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230925-单目3D与单目BEV全栈教程 · 第四章-单目BEV

单目BEV
主  讲:wind
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 单目BEV范式介绍
2 单目BEV评测标准
3 单目BEV如何做自动标注
4 单目CADDN+BEVDET算法详解
5 PETR算法详解

单目BEV范式介绍01

自动驾驶之心
单目BEV范式介绍
• 目的
• 梳理BEV领域发展脉络
• 帮助不同背景同学快速理解BEV检测领域, 有所收获
• 背景介绍
• Multi view, 3D Detection, Map Segmentation, BEV, View Transformer
• 核心分析
• 什么是视角转换?
• 为什么进行视角转换?
• 如何实现视角转换?
• 相关工作
• MLP流派
• LSS流派
• Transformer流派
• 总结回顾

自动驾驶之心
背景介绍
• Multiview
• 3D Detection
• Map Segmentation
• BEV(Bird’s-Eye-View)
• View Transformer

自动驾驶之心
核心分析
• 什么是视角转换
• 前视 -> 俯视
• 为什么进行视角转换 -> BEV
• 直观统一的框架
• 便于多目融合, 便于拓展
• + 多模态输入
• 激光, 毫米波, 时序, occupancy等
• + 多任务输出
• 检测, 分割, 轨迹预测等
• 如何实现视角转换

自动驾驶之心
核心分析
• MLP方案
• VPN, PON
• LSS方案
• LSS, FIERY, BEVDET, BEVDET4D, BEVDepth
• Transformer方案
• DETR3D, BEVFormer, PETR, PETRv2

自动驾驶之心
MLP方案

自动驾驶之心
LSS方案

自动驾驶之心
Transformer方案

自动驾驶之心
总结回顾
• 核心
• 如何高效进行视角转换
• MLP -> 粗糙
• LSS -> voxel 显存占用大
• Transformer
• PETR -> Global Attention -> 显存占用大
• BEVFormer -> Deformable Attention -> 内外参投回图像
• 如何将同一目标在不同路特征关联起来
• LSS -> 预测深度 + 内外参 -> 确定3D位置
• Transformer
• BEVFormer -> 确定3D位置 + 内外参 -> 索引图像特征
• PETR -> 通过PE利用attention机制

单目BEV评测标准02

自动驾驶之心
单目BEV评测标准
• 检测
• 3DAP, NDS
• 分割
• mIOU

自动驾驶之心
检测: NDS, 3DAP
• 3DAP
• 每个预测置信度
• 计算IoU
• 根据IoU阈值确定正例
• 移动置信度阈值, 生成PR曲线
• 计算AP

自动驾驶之心
检测: NDS, 3DAP

自动驾驶之心
检测: NDS, 3DAP

单目BEV如何做自动标注03

自动驾驶之心
基于点云方案
• 手工标注
• 价格昂贵(10元/张)
• 精度高
• 伪label
• 价格极其便宜(几乎无成本)
• 精度差
• 伪label + 手工微调
• 价格便宜(1元/张)
• 精度高

自动驾驶之心
基于NeRF方案
• 流程
• 场景NeRF建模
• 3D标注框
• 新视角渲染
• 优点
• 采集成本低
• 生成大量次优的数据集
• 现状
• 主流厂商积极探索阶段

单目CADDN+BEVDET算法详解04

自动驾驶之心
目录
• LSS核心
• 积分图
• BEVDET 核心
• LSS + CenterPoint检测头
• IDA + BDA + scale NMS
• CADDN核心
• LSS + 深度监督
• ImvoxelNet 方案生成Voxel Feats

自动驾驶之心
网络结构设计
• LSS 核心
• 积分图

自动驾驶之心
网络结构设计
• LSS 核心

自动驾驶之心
网络结构设计
• BEVDET 核心
• LSS 换了检测头
• BDA 进行BEV特征数据增广
• IDA 图像数据增广

自动驾驶之心
网络结构设计

自动驾驶之心
网络结构设计

自动驾驶之心
消融实验

自动驾驶之心
消融实验

自动驾驶之心
算法主要思路
• CADDN 核心
• LSS + lidar深度监督
• 生成Voxel Feats
• BEVDET -> LSS -> 特征 + 内外参 -> point pillar
-> BEV Feats
• CaDDN -> LSS -> 特征 + 内外参 -> 根据预设的
voxel格点, 从Frustum Feats采样 -> BEV Feats

自动驾驶之心
网络结构设计

自动驾驶之心
网络结构设计

自动驾驶之心
网络结构设计

自动驾驶之心
网络结构设计

自动驾驶之心
Loss设计

自动驾驶之心
消融实验

自动驾驶之心
代码实战
• 输入参数
• 框架
• 得到ego视锥格点坐标
• 生成img坐标系视锥格点
• 转换ego坐标系视锥格点
• 得到视锥特征
• Voxel Pooling
• https://github.com/nv-tlabs/lift-splat-shoot

自动驾驶之心
代码实战
• 输入参数

自动驾驶之心
代码实战
• 框架
• 得到ego视锥格点坐标
• 得到视锥特征
• Voxel pooling

自动驾驶之心
代码实战
• 生成img坐标系视锥格点

自动驾驶之心
代码实战
• 转换ego坐标系视锥格点

自动驾驶之心
代码实战
• 得到图像特征

自动驾驶之心
代码实战
• Voxel Pooling

自动驾驶之心
代码实战
• Voxel Pooling

PETR算法详解05

自动驾驶之心
算法主要思路
• 核心
• 通过PE来关联同一目标在不同路的特征
• 位置信息编码在PE里, 利用attention机制解码

自动驾驶之心
算法主要思路
• 架构

自动驾驶之心
网络结构设计
• 3D Coordinates Generator
• 3D Position Encoder
• Query Generator and Decoder

自动驾驶之心
网络结构设计
• 3D Coordinates Generator
• 3D Position Encoder
• Query Generator and Decoder

自动驾驶之心
网络结构设计
• 3D Coordinates Generator

自动驾驶之心
网络结构设计
• 3D Coordinates Generator
• 3D Position Encoder
• Query Generator and Decoder

自动驾驶之心
网络结构设计
• 3D Position Encoder

自动驾驶之心
网络结构设计
• 3D Position Encoder

自动驾驶之心
网络结构设计
• 3D Coordinates Generator
• 3D Position Encoder
• Query Generator and Decoder

自动驾驶之心
网络结构设计
• Query Generator and Decoder

自动驾驶之心
网络结构设计
• Query Generator and Decoder

自动驾驶之心
Loss设计

自动驾驶之心
消融实验

自动驾驶之心
消融实验

自动驾驶之心
消融实验

自动驾驶之心
消融实验

自动驾驶之心
总结
核心 对应特征
• Q1: 单目也可以吗? 多目有什么优势?
• 从不同view提取对应特征 (what)
• Q2:和DETR3D 区别
• 如何从不同view找到对应特征 (how)
• Q3: 和体素化的区别?
• 省显存
• 没有显示预测深度
• 没有体素特征, 以及BEV特征
• Q4:为什么要用Transformer的结构?
• 3D PE 告诉我们那些是对应特征
• Transformer结构帮我们利用这些对应特征 (why)

自动驾驶之心
代码实战
• mm3d 框架
• Config
• Data Pipeline
• Model
• https://github.com/megvii-research/PETR/tree/main

自动驾驶之心
代码实战

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
65

<!-- course-full-migration:autodrive:单目3D与单目BEV全栈教程-1a7d839d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230925-单目3D与单目BEV全栈教程 · 第五章-Occupancy network

OCCUPANCY NETWOK
主  讲:wind
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

主要内容
1 行业OCC的做法
2 训练标签生成
3 基于3D-3D的VOXFORMER
4 基于2D-3D的OCCUPANCYM3D

Occ的整体概览
自动驾驶之心

Occupancy的评价指标
自动驾驶之心
Occupancy实际上是3D的语义分割
TP: the number of true positive
FP: the number of false positive
FN:the number of false negative
Iou:intersection over union
m-Iou: mean intersection over union

行业整体做法01

英伟达EGF(early grid fusion)
自动驾驶之心
Near-Range Obstacle Perception with Early Grid Fusion
问题:
• 泊车的超声波传感器安装在前后两个保险杠上,用于检测车辆前后的障碍物,导致系
统无法感知车辆两侧的障碍物,尤其是动态行人和车辆
• 鱼眼相机提供广角视野,能覆盖更多区域,但是在低光照条件和恶劣环境会受到影响。
解决:
• 相机和超声多传感器集成,减少车辆盲区,增加感知冗余
• 前融合,把不同传感器的输入数据融合在一起,提供准确,高效的近场3D感知

英伟达EGF(early grid fusion)-模型结构
自动驾驶之心

英伟达EGF(early grid fusion)
自动驾驶之心
Light blue表示地面
Yellow表示较低的obstacle,像路沿
Red表示高的obstacle,像停放路边的车辆的和树

英伟达EGF(early grid fusion)
自动驾驶之心

英伟达EGF(early grid fusion)
自动驾驶之心

Occupacny Network的基本概念回顾
自动驾驶之心
Occupancy Network基本思想:
• 把3D空间划分成voxel,通过对0/1赋值对voxel进行二分类。有物体占据
的voxel设为1,表示占据,没有物体占据的voxel设为0
• 占据值也可以用概率表示,表示voxel被占据的概率,跟NeRF中的密度
和透明度是一样的
• Voxel的语义属性,表示voxel属于哪个类别
• Voxel的速度信息(occupancy flow)表示voxel运动的速度和方向,来判
断物体是否运动
• Occupancy和occupancy flow都是low-level信息,适合非刚体场景的检测
(两节公交车)

Occupancy Network的非刚体检测
自动驾驶之心
两节的大公交车,occupancy net的输出可以很好地反映物体形状,并
且稠密测速也很灵敏,前半截在动,后半截还是静止
红色是静止,蓝色是运动

通用障碍物识别
自动驾驶之心
• 感知主要为规控服务
• 规控的速度规划需要场景中的运动物体信息(测速,测距,轨迹)
• 轨迹规划需要静态可行驶区域的信息
• 现有3D检测获取运动物体的信息,包括轨迹信息,再通过车道线,路沿等检测
任务,结合高精地图得到可行驶区域。
• 现有的3D检测依赖白名单,即通过人工标注,训练网络实现检测或分割
• Occupancy network的优点:对白名单外的物体进行检测,真实世界中存在非白名单
的物体,如路上石块,异型车和散落的纸箱,这些通用障碍物很难通过白名单方式进
行穷举识别。
• 业界的通用障碍物识别方法,通过几何信息(深度或高度)来进行通用障碍物识别

地平线的高程网络
自动驾驶之心
Parallax-net进行路面高度的估计

输入两帧图像:这两帧
图像经过前后wrap,并
通过单应变换得到的,
1.地面方程N/d, N:地面法向量,d=地面方程与相机原点的的距离
2. 高程网络学习gamma= height / depth=img_h / f
Gamma具有语义特征,所以网络能学习到
3. 引入相机高度信息得到绝对尺寸信息
偏离地面的程度

高程网络parallax-net demo
自动驾驶之心

地平线-
BEV-Elevation-Net
自动驾驶之心
地平线近期的一个工作,Bev-Elevation-Net, 用于估计驾驶场景
bev空间中的路面高度信息,通过高度信息识别障碍物

地平线的通过vidar生成occupancy
自动驾驶之心

地平线的occupancy和BEV框架
自动驾驶之心

BEV模型的时序融合
自动驾驶之心

训练数据生成
自动驾驶之心

百度的occupancy network
自动驾驶之心

商汤的occupancy方案
自动驾驶之心

商汤的occ方案
自动驾驶之心

OCCUPANCY标签生成02

occupancy的标签生成
自动驾驶之心

Nuscene-occupancy的标签生成
自动驾驶之心
Occupancy Network的真值可视化
物理范围:[-60m, -60m, -5m, 60m, 60m, 3m]
Voxel_size : 0.2m
BEV_size: 512*512*40

3D-2D-VOXELFORMER03

VoxFormer
自动驾驶之心
输入:连续单目视频
输出:3D语义场景补全
动机:
• 3D场景的遮挡物体对识别对规控和建图十分重要
• 人类可以根据有限的观测推理出被遮挡物体和场景的完整的3D几何和语义信息
方法:3D-to-2D occupancy
• Reconstruction-before-hallucination(stage 1):基于可见区域的3D重建信息来预测不可见区
域的3D信息
• Sparsity-in-3D-space:3D空间大部分voxel是空的,采用稀疏的query表达更高效

Voxelformer网络结构
自动驾驶之心
• 第一阶段Query的类别不知道,只知道是否占用,借助深度图,挑出非
空query去第二阶段refine,用二分类loss监督
• 第二阶段的refine,输出每个voxel的类别信息

Voxelformer的具体实现
自动驾驶之心
第一阶段class-ag query proposal
• Masked token是一组可学习参数,去补全没有2D特征关联的query
• Masked token是数量确定:总query数 – 根据深度图计算的voxel数量
深度预测:
• 深度图建立voxel与2D图像特征的关联,不能通过深度图关联的voxel,需要用Masked token去补全
• 深度图问题:
• 远距离的深度预测不准,导致投影的点云质量差
• 消失点的深度不一致
• 几个像素点决定大片物理区域
• Depth correction模块纠正深度预测的误差:
• 在低分辨率的特征图上做深度预测
• 采用U-net结构去预测occupancy是否占用
• M_in是深度图投影出来的点云转成binary voxel map,每个voxel至少包含一个点云,即为占用
•      M_out是校准后的binary voxel map,M_out分辨率小于M_in,因为低分辨率对深度误差更鲁棒
• Query proposal
• 把empty voxel去掉,减少计算量
• 去除2D-3D特征的模糊性

Voxelformer的实验分析
自动驾驶之心
• 在近距离深度小于12.8米,Voxformer在几何和语义的m-iou提升70%
• 深度在25m~50m指标下降严重,因为,深度预测不准导致的,
• 方法:采用解耦方法,模型分近处和远处预测两部分。

Voxelformer的实验分析
自动驾驶之心
行人检测指标低
杆和交通标识的检测高
于其他方法.激光雷达检
测在杆和行人上效果也
会差。
Lidar-based方法

Voxelformer的实验分析
自动驾驶之心
Comparison against LiDAR-based methods
在近处检测效果接近lidar检测
深度预测换成双目,效果提升明显
采用1/16分辨率的效果和参数量最合适 去掉cross-attention掉点最多

voxelformer实验分析
自动驾驶之心
采用occupancy当做query在显存占用和指标都有优势
因为深度预测过滤掉有歧义的query。
因为截断有歧义query会干扰模型学习
Temporal输入越多,效果越好
历史帧和未来帧都当输入

Voxelformer的检测效果可视化
自动驾驶之心

2D-3D-OCCUPANCYM3D04

OccupancyM3D
自动驾驶之心
• Baseline: CaDDN
• 创新点:在单目3D检测中引入occupancy的辅助监督
• Occupancy与深度图区别:
• 相同点:表示物体的空间几何信息
• 不同点:深度图是2维,只利用物体表面深度信息,
• occupancy是3维,点云的3维信息都用到,对遮挡造成的未知空
间,occupancy可以推理出合理结果
• 在frustum和3D空间的occupancy监督,使得模型学习更具有几何
信息的特征
• 深度图和occupancy的学习是互相促进,深度图监督减少模型的
搜素空间,促进occupancy feature的学习

OccupancyM3D-模型结构
自动驾驶之心

OccupancyM3D-标签生成
自动驾驶之心
• Voxel的类别定义:
• Free: 0, occupied:1, unknown:-1
• Occupancy label in frustum space(img_h*img_w*D):
• 点云投影到图像上,得到像素位置,对应的深度值经过
LID编码成类别信息index,对应于D个深度类别中的某
个深度,小于index的occupany都设为free,等于index的
occupancy设为occupied,大于index occupancy设为
unknown
• Occupancy label in 3D space(XYZ)
• Voxel至少包含一个点云则为occupied
• 雷达点到相机中心的连线上的voxel设为free.(ray-tracing)
• 剩下的voxel设为unknown

OccupancyM3D结果分析
自动驾驶之心
• 相对于baseline,OccupancyM3D涨了6个点
• Occupancy learning in frustum space模块涨点高
于occupancy learning in 3Dspace

OccupancyM3D可视化
自动驾驶之心

自动驾驶之心
附录

Tesla的occupancy
自动驾驶之心
两节的大公交车,occupancy net的输出可以很好地反映物体形状,并
且稠密测速也很灵敏,前半截在动,后半截还是静止
红色是静止,蓝色是运动

tesla
自动驾驶之心
左侧的半挂车在左右晃动,做检测很难,但是occupancy network可以输出

训练数据生成
自动驾驶之心

自动驾驶之心

自动驾驶之心

L栏杆
路沿

Tesla的自动标注
自动驾驶之心

Tesla-3D重建
自动驾驶之心

Tesla新版occupancy network
自动驾驶之心

自动驾驶之心

Tesla近场感知
自动驾驶之心

自动驾驶之心

Tesla的数据闭环
自动驾驶之心

4D重建效果
自动驾驶之心

OCCUPANCY标签生成01

地平线的occupancy的标签生成
自动驾驶之心

地平线的occupancy的标签生成
自动驾驶之心

赵行老师组的occupancy标签生成方法
自动驾驶之心

NYU-Occ4cast的occupancy的标签生成方法
自动驾驶之心
生成occupancy flow

地平线的occupancy的标签生成
自动驾驶之心

3D-2D occupancy
自动驾驶之心
VoxelFormer
TPVFormer

2D-3D的occipancy
自动驾驶之心
OpenOccupancy
OccDepth

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
73

## 推荐学习资源

- [LSS 论文](https://arxiv.org/abs/1906.05099)
- [BEVFormer 论文](https://arxiv.org/abs/2203.17270)
- [nuScenes 数据集](https://www.nuscenes.org/)

## 关联技能点

→ `cv-det`、`ad-geo`、`slam`、`e2e-ad`、`mm-fusion`、`sensors`

