+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多模态传感器融合"
skill_id = "mm-fusion"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 10
description = "多模态传感器融合：视觉-深度/触觉/惯性融合、早中晚期融合架构、时空对齐与模态缺失鲁棒性，含对比表与面试追问链。"
math = false
+++

# 多模态传感器融合

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`mm-fusion`

## 技能概述

机器人和自动驾驶靠多种传感器看世界：相机（纹理/颜色）、深度/LiDAR（几何距离）、IMU（运动）、触觉/力（接触）、毫米波雷达（全天候）。每种模态各有盲区，**多模态融合**把它们互补起来，得到比单一传感器更准确、鲁棒的环境理解。核心问题是：**在哪一层融合（早/中/晚期）、如何对齐（时空）、某模态失效怎么办**。

主线：**模态特性 → 融合层次（早/中/晚）→ 时空对齐 → 融合架构（Transformer/注意力）→ 模态缺失与鲁棒性**。

```mermaid
flowchart TD
    A[多模态输入] --> A1[RGB 相机]
    A --> A2[深度/LiDAR]
    A --> A3[IMU/里程计]
    A --> A4[触觉/力矩]
    A --> A5[毫米波雷达]
    A1 & A2 & A3 & A4 & A5 --> B{融合层次}
    B --> C[早期融合<br/>输入级拼接]
    B --> D[中期融合<br/>特征级 交叉注意力]
    B --> E[晚期融合<br/>决策级 投票/加权]
    C & D & E --> F[统一表征]
    F --> G[任务<br/>检测/分割/位姿/操作]
    F --> H[鲁棒性<br/>模态缺失/噪声]
```

## 模态特性与互补

| 模态 | 提供 | 弱点 |
| --- | --- | --- |
| RGB 相机 | 纹理/颜色/语义 | 受光照、无深度 |
| 深度/LiDAR | 精确几何距离 | 稀疏、贵、无纹理 |
| IMU | 高频运动/姿态 | 漂移 |
| 触觉/力 | 接触/材质/滑移 | 局部、难建模 |
| 毫米波雷达 | 全天候/速度 | 分辨率低 |

## 融合层次

- **早期融合（输入级）**：原始数据直接拼接（如 RGB-D 四通道），简单但模态异构难对齐、易受单模态噪声污染；
- **中期融合（特征级）**：各模态用独立骨干提特征，再在特征空间融合（拼接+MLP、交叉注意力、门控）——**最主流**，兼顾表达与灵活；
- **晚期融合（决策级）**：各模态独立出结果再投票/加权平均，鲁棒、模块化好，但丢失底层交互信息。

## 时空对齐

融合的前提是对齐：
- **时间**：不同传感器频率/延迟不同（相机 30Hz、IMU 200Hz、LiDAR 10Hz），用时间戳 + 插值/缓存把观测对齐到同一时刻（见 `proprio-fusion`）；
- **空间**：各传感器外参 $T$ 把数据转到统一坐标系（见 `ad-geo`/`slam`）；
- **像素级对齐**：RGB-D 需深度图与彩色图内参/外参标定对齐。

## 融合架构

**交叉注意力融合**：以一种模态作 query、另一种作 key/value，让模型自动学模态间关联（如视觉 token query 深度特征），Transformer 是主流载体。

**门控/专家混合（MoE）**：为每个模态或专家学一个门控权重，动态决定信谁——某模态噪声大时自动降权，天然支持**模态缺失**。

**操作场景**：视觉-触觉融合用于抓取（视觉定位 + 触觉判断接触/滑移，见 `pose-6d`/`lerobot`）；视觉-惯性融合用于 VIO/位姿（见 `proprio-fusion`/`slam`）；视-深融合用于 3D 检测（见 `cv-det`）。

## 模态缺失与鲁棒性

真实场景传感器可能失效（相机过曝、LiDAR 脏污、触觉脱落）。鲁棒融合要：
- 训练时**随机丢弃模态**（modality dropout），让模型学会缺任一模态仍能工作；
- 门控机制动态降权坏模态；
- 一致性正则约束不同模态预测一致。

## 代码：特征级融合骨架

```python
import torch, torch.nn as nn
# 两模态特征 → 交叉注意力融合（概念示意）
class CrossFusion(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
    def forward(self, f_vis, f_dep):        # [B, N, d]
        Q, K, V = self.q(f_vis), self.k(f_dep), self.v(f_dep)
        attn = torch.softmax(Q @ K.transpose(-1,-2) / (d**0.5), dim=-1)
        return attn @ V + f_vis           # 深度信息注入视觉特征

# 模态 dropout 提升鲁棒性
def modality_dropout(f, p=0.1):
    return f * (torch.rand(f.size(0),1,1,device=f.device) > p)
```

## 面试追问链

- **Q：为什么要多模态融合？** → 单模态各有盲区，融合互补、更鲁棒准确。
- **Q：早/中/晚期融合区别？** → 输入级/特征级/决策级；中期融合最主流，兼顾表达与灵活。
- **Q：融合前为什么要时空对齐？** → 不同传感器频率/坐标系不同，不对齐会融合错误的信息。
- **Q：交叉注意力为什么适合融合？** → 让一种模态按相关性自适应地从另一模态取信息，学习跨模态关联。
- **Q：某传感器失效怎么办？** → modality dropout 训练 + 门控动态降权 + 一致性正则，保证模态缺失鲁棒。
- **Q：视觉-触觉融合用在哪些任务？** → 抓取/操作：视觉定位、触觉判断接触与滑移（见 `lerobot`）。
- **Q：视-惯融合和激光 SLAM 的区别？** → 前者紧耦合估计本体运动（VIO），后者建地图定位（见 `slam`）。
- **Q：多模态融合的挑战？** → 异构数据对齐、标注成本高、模态缺失/噪声、计算开销、过拟合某一模态。

<!-- course-full-migration:autodrive:多模态融合3D目标检测教程-558f5c4b -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230820-多模态融合3D目标检测教程（视频+答疑） · 多模态感知基础介绍

第一章:多模态感知基础介绍
主  讲:阡陌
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
3 多模态感知基础介绍
1 主讲人介绍
2 课程整体规划

主讲人介绍01

个人介绍
1. 华中科技大学博士在读
2. 目前主要研究方向:三维目标检测、三维多目标跟踪、多模态融合
3. 研究成果:以主要作者(一作/共一/通讯)在相关顶级期刊/会议TPAMI、
AAAI、ECCV、ICRA等发表6篇,Google scholar引用量600+
4. 担任ICCV,AAAI,IJCAI,ICRA,RAL,TCSVT等众多顶级会议或期刊的
审稿人
5. 授课内容:多模态融合的三维目标检测
自动驾驶之心

课程整体规划02

第一章:多模态感知基础介绍
自动驾驶之心
2.1 相机传感器
2.2 激光雷达传感器
2.3 毫米波雷达传感器(optional)
2.4 不同传感器的优劣
2.常用传感器介绍
3. 二维/三维感知基础知识
3.1 二维感知基础
3.2 三维感知基础
4.1 KITTI数据集
4.2 nuScenes数据集
4.3 Waymo数据集
4.常用公开数据集
1.自动驾驶系统
Faster RCNN
SSD
CenterNet
PointNet
PointNet++

第二章:3D目标检测
自动驾驶之心
1. 2D和3D目标检测异同点
2. 基于图像的3D目标检测
2.1 Monocular-based 3D检测:FOCS3D
2.2 Stereo-based 3D检测:DSGN
2.3 Multi-view 3D检测: BEVFormer
3. 基于激光雷达的3D目标检测
3.1 Point-based 3D检测: PointRCNN
3.2 Voxel-based 3D检测: SECOND,PointPillars
3.3 Hybrid-based 3D检测: PV-RCNN
4.1 前期输入融合
4.2 深度特征融合
4.4 后期结果融合
4. 基于融合的3D目标检测

第三章:多模态之前期输入融合
自动驾驶之心
1. 前融合方法介绍
2. PointPainting
3. PointAugmenting
4. MVP
1.1 什么是前融合?
1.2 前融合主要方法介绍
3.1 动机及算法介绍
3.2 方法详解
3.3 性能比较
3.4 消融实验

第四章:多模态之深度特征融合
自动驾驶之心
1.特征级融合方法介绍
1.1 什么是特征级融合?
1.2 特征级融合主流方法介绍
2. EPNet/EPNet++
3. AutoAlignV2
4. DeepFusion
5. TransFusion
6. DeepInteration
7. CMT
8. SparseFusion
5.1 动机及算法介绍
5.2 方法详解
5.3 性能比较
5.4 消融实验

第五章:多模态之后期结果融合
自动驾驶之心
1.后融合方法介绍
2. CLOCs
3. Fast CLOCs
2.1 动机及算法介绍
2.2 方法详解
2.3 性能比较
2.4 消融实验

第六章:BEV时序多模态3D检测
自动驾驶之心
1.基于时序感知的优势
2.常见时序建模方法
3.BEV融合方法
4.BEVFusion4D
4.1 动机及算法介绍
4.2 方法详解
4.3 性能比较
4.4 消融实验
BEVFusion-MIT
BEVFusion-PeK
Semantic BEVFusion

代码实战
自动驾驶之心
前融合: MVP
深度特征融合:
后融合:
EPNet/EPNet++
TransFusion
CLOCs
环境配置
代码详解
实战效果

课程整体规划
自动驾驶之心

自动驾驶系统01
多模态感知基础介绍

自动驾驶系统
自动驾驶之心
nuScenes数据集中传感器部署图
典型的自动驾驶系统[1]
[1] Wang Y, Mao Q, Zhu H, et al. Multi-modal 3d object detection in autonomous driving: a survey[J]. IJCV, 2023: 1-31.
自动驾驶系统
1.定位:知道自己在哪?
2.感知:知道周围环境长啥样?(动态+静态物体)
3.规划:接下来如何走?
4.控制:行动起来!

多模态感知的
常用传感器
02

自动驾驶中常用传感器
➢ 相机传感器
➢ 激光雷达传感器
➢ 毫米波雷达传感器(可选)
➢ 不同传感器的优劣
自动驾驶之心

相机传感器
19
主要功能:相机传感器能够很好地对目标的颜色和纹理进行描述,
因此,在自动驾驶场景中,主要完成交通灯识别、车道线检测等。
近年来,以Tesla为代表的相关自动驾驶公司将相机图像转换到BEV
空间下,实现类似LiDAR的相关BEV感知任务。
挑战:难以获得目标物精准的深度信息,易受光照条件以及极端天气的影响。
车道线检测(OpenLane-V2)
交通灯识别
BEV感知(BEVFormer)

相机传感器
20
相机安装位置 功能
前视(单目/双目) 交通标志识别、车道线检测、防撞预警以及3D目标检测等
后视 倒车影像
侧视 盲点监测
环视 实现全景感知
车内主驾驶位 驾驶员疲劳及注意力监测
优点:成本低,部署相对简单
双目
多目(环视)
单目
缺点:难以实现准确的深度估计,从而导致定位精度低
优点:深度估计准确,定位精度高
缺点:立体匹配算法计算量大,对系统要求较高
优点:感知范围大,安全性较高
缺点:对系统的配置(安装位置及计算资源)要求较高

激光雷达传感器
21
Velodyne的激光雷达
LiDAR数据可视化
主要功能:能够获取目标精确的三维信息,且对光照不敏
感,在夜晚能够正常工作。因此,在自动驾驶中,能够帮
助实现车辆的环境感知、定位和路径规划,使车辆的自主
行驶能力得到提升,为人类出行带来更多的便利和安全。
挑战:i)产生的点云数据稀疏,难以捕捉目标物的纹理信
息,ii)在雨、雾、雪等恶劣天气下性能降低;iii)易受灰
尘、水雾等影响产生噪点。
KITTI数据采集车

激光雷达传感器
22
1. 障碍物检测和识别:激光雷达的测距能力可实现高精度的障碍物检测和识别。在自动驾驶中,激光雷达
可通过激光束扫描周围环境,检测和建立周围环境的三维模型,识别出道路上的障碍物,如车辆、行人和
建筑物等。
2. 环境建模和定位:激光雷达能够获取周围环境的物体及其位置信息,通过点云数据可建立高分辨率的三
维环境模型,包括道路、路标、障碍物和建筑物等,并实现对车辆位置的测量和定位。
3. 自主导航和路径规划:基于环境建模和定位结果,自动驾驶车辆可实现自主导航和路径规划。激光雷达
的数据可以用于车辆的行驶规划和行驶路径预测,帮助车辆避免障碍物、狭窄的道路和复杂路况等情况。
4. 车辆对车辆间的通信:激光雷达还可被用于车辆间的通信。通过在车载激光雷达上安装通信器件,车辆
可与周围车辆进行通信,实现智能交通系统中的车与车(V2V)通信。
激光雷达作为自动驾驶技术中最核心的传感器之一,其在自动驾驶中的几个主要用途:

毫米波雷达传感器(可选)
23
博世BOSCH毫米波雷达
主要功能:提供精确的距离和速度信息,可以全天候工作。在
自动驾驶中,其产生的数据通常与相机图像及激光雷达点云进
行融合,从而改善系统的稳健性和性能。
挑战:i)分辨率低  ii)难以提供物体的高度信息
毫米波雷达在自动驾驶技术中拥有独特的功能,主要解决车辆驾驶中的环境感知和安全问题,
是车辆自主驾驶技术中一个非常重要的传感器。具体功能如下:
1. 高精度的测距能力:毫米波雷达是一种主动式传感器,能够发射微波信号,并通过接收回
波信号测定周围物体的位置和距离,精度高、结果可靠。
2. 高精度的速度测量:毫米波雷达还可以测量车辆与周围物体之间的速度差异,通过实时监
测速度变化,在发现交通紧急状况时,自动减速或停车以保障行车安全。
3.   实时的环境监测:毫米波雷达能够在恶劣天气、低光、夜间等多种环境条件下,实时监测
周围道路环境的情况,为自动驾驶车辆提供高精度的周围环境感知能力。

不同传感器之间的优劣
24
指标 相机 激光雷达 毫米波雷达
成本 较低 较高 适中
夜间环境 差 优 优
3D信息 差 优 差
全天候 差 差 优
恶劣天气 差 差 优
路标及红绿灯识别 优 差 差
本课程主要关注:图像+激光雷达点云的融合

相关2D/3D感知基础知识03

相关2D/3D感知基础知识
自动驾驶之心
➢ 2D感知基础
➢ 3D感知基础

2D感知基础-Faster R-CNN
自动驾驶之心
S. Ren, K. He, R. Girshick and J. Sun, Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks[J], TPAMI 2017.
Faster RCNN网络结构
RPN网络结构
Faster R-CNN分为2个阶段:
RPN:提取出高质量的建议框(proposals)
RCNN:对proposals进行精调,得到最终的定位和识别结果

2D感知基础-SSD
自动驾驶之心
Liu W, Anguelov D, Erhan D, et al. Ssd: Single shot multibox detector[C], ECCV 2016.
主要思想:借鉴Faster RCNN的anchor机制,但
SSD不需要RPN,直接用预先定义的anchor作为
proposals,然后进行框的回归和分类,因此,
SSD是一个单阶段的算法。
SSD网络结构

2D感知基础-CenterNet
自动驾驶之心
核心思想:将图片输入到网络中,产生一个表示物体置信度分布的热力图(heatmap)。在heatmap中,
峰值对应的位置就是目标的中心,其对应的特征图上的特征则用于预测目标的中心偏差以及目标的宽高。
Anchor-based方法:
基于正anchor(IoU>0.7)对目标物进行估计
CenterNet方法:
基于中心点来对目标物进行估计
Zhou X, Wang D, Krähenbühl P. Objects as points[J]. arXiv preprint arXiv:1904.07850, 2019.

3D感知基础-点云表示
自动驾驶之心
点云表示
Raw Point Cloud(原始点云):直接将点云中的每个点视为一个数据点,并使用点的
三维坐标、颜色、法向量等属性作为特征进行建模和分析。这种表示方法的优点是数据直观,
无需任何转换即可进行处理和分析,适用于点云的可视化和简单的分析任务。
Mesh(三角网格):由一组三角形面片组成,每个三角形面片由三个点的坐标构成,
也可以包含法向量、纹理、颜色等属性。这种表示方法适用于许多计算机图形学应用,
如三维建模、动画制作和游戏开发等。
Voxel(体素):点云数据转换成一个三维网格,将空间划分成许多小的立方体,
每个立方体称为一个体素,每个体素包含该体素内部的所有点云信息。这种表示方法适用于
计算机视觉应用,如三维物体检测识别、场景分析与重建等。

3D感知基础-PointNet
自动驾驶之心
Qi C R, Su H, Mo K, et al. Pointnet: Deep learning on point sets for 3d classification and segmentation[C], CVPR. 2017: 652-660.
http://stanford.edu/~rqi/pointnet/docs/cvpr17_pointnet_slides.pdf
挑战:点云是无序的,从数学形式上可以用集合来表示
例子:一个点集P,大小为N ∗ D,其中N表示点的数目,D表示点的特征维度
等价
对称函数 (Symmetric Function):
满足对称函数的例子:

3D感知基础-PointNet
自动驾驶之心
Qi C R, Su H, Mo K, et al. Pointnet: Deep learning on point sets for 3d classification and segmentation[C], CVPR. 2017: 652-660.
http://stanford.edu/~rqi/pointnet/docs/cvpr17_pointnet_slides.pdf
如果g是对称函数,那么f也是对称函数:
Vanilla PointNet的结构可以设计为:

3D感知基础-PointNet
自动驾驶之心
Qi C R, Su H, Mo K, et al. Pointnet: Deep learning on point sets for 3d classification and segmentation[C], CVPR. 2017: 652-660.
PointNet的网络结构
空间特征对齐(仿射变换矩阵A):
期望为一个正定矩阵

3D感知基础-PointNet++
自动驾驶之心
Qi C R, Yi L, Su H, et al. Pointnet++: Deep hierarchical feature learning on point sets in a metric space[C]. NeurIPS, 2017, 30.
动机:PointNet没有考虑局部区域的几何结构信息,导致在点云分割等具有挑战性任务上性能不足
解决方案:PointNet++
➢ Set Abstraction: 通过Sampling & Grouping构建一个多尺度的局部区域的点集,并使用PointNet来提取每
个局部区域的特征
➢ Feature Propagation: 通过将点特征上采样到与输入点云数目一样的规模,以完成点级的分割任务

常用公开数据集04

KITTI数据集
自动驾驶之心
Geiger A, Lenz P, Stiller C, et al. Vision meets robotics: The kitti dataset[J]. IJRR, 2013, 32(11): 1231-1237.
坐标系:
LiDAR:x=朝前,y=朝左,z=朝上
Camera: x=朝右,y=朝下,z=朝前
坐标系之间的转换关系:
3D点(点云坐标系)2D像素点(图像坐标系)
y = P ∗ x
LiDAR到图像平面的投影矩阵
KITTI数据采集车
2个彩色和2个灰度相机
1个旋转的64线激光雷达
1个组合的GPS/IMU惯性导航系统
KITTI数据可视化
数据(3D检测任务):整个3D检测任务数据集包括
7481个训练样本和7518个测试样本。
评价指标:mAP (mean Average Precision)作为综合评价
指标(如果预测的包围盒和真实的GT的IoU大于某个阈
值,则作为True Positive(TP),否则作为False Positive(FP)。
评测对象主要包括“Car”,“Pedestrian”和“Cyclist”三
类物体,且每类分“Easy”,”Moderate”以及“Hard”
三个等级。

nuScenes数据集
自动驾驶之心
1个32线激光雷达
6个1600*900分辨率的相机
5个毫米波雷达
1个IMU/GPS惯性导航系统
数据(3D检测任务):包含700个场景作为训练集,
150个场景作为验证集以及150个场景作为测试集。
每个样本主要包含1个360°的点云以及6张不同视角
的图像。
评价指标:
mAP(mean Average Precision)BEV下2D中心点的距离来评
价,而不是像2D/3D检测里用IoU来评价
mATE(Average Translation Error)中心点的2D欧式距离
mASE(Average Scale Error)中心点和朝向对齐后的尺度误
差,1 – IOU
mAOE(Average Orientation Error)朝向误差
mAVE(Average Velocity Error)速度误差
mAAE(Average Attribute Error)属性误差
NDS(nuScenes detection score)对上述所有进行加权平均
nuScenes数据可视化
nuScenes传感器部署
{mATE,mASE,mAOE,mAVE,mAAE}
Caesar H, Bankiti V, Lang A H, et al. nuscenes: A multimodal dataset for autonomous driving[C], CVPR. 2020.

Waymo数据集
自动驾驶之心
Waymo传感器部署
5个激光雷达
5个高分辨率相机
Waymo数据可视化
数据(3D检测任务):包含798个场景作为训练集,
202个场景作为验证集。每个场景大约为20秒连续帧序列。
类别为“Vehicle”,“Pedestrian”和“Cyclist”
评价指标(类似于KITTI): PR曲线
考虑角度信息的AP
Sun P, Kretzschmar H, Dotiwalla X, et al. Scalability in perception for autonomous driving: Waymo open dataset[C], CVPR.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
39

<!-- course-full-migration:autodrive:毫米波雷达和视觉融合感知全栈教程-深度学习+传统方式-ecfd0f0a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） · 毫米波雷达介绍

毫米波雷达介绍

主要内容
3 雷达信号处理流程与数据格式
5 雷达/激光雷达/相机特性比较
6 毫米波在多个领域的应用介绍
7 3D/4D雷达领域公司产品
2 毫米波雷达种类
1 工作原理与传感器特性
4 4D毫米波雷达

工作原理与特性01

工作原理
 原理:RADAR (RAdio Detecting And Ranging),利用毫米波信号来探测和测量目标的雷达系统,工作在微
波频段(毫米波是微波的一个子频段)探测的雷达,工作频段一般为30GHz ~ 300 GHz, 波长 1~10mm,其
他波段的电磁波包括:无线电、红外光、可见光、紫外线等
 构成:主要包括天线、收发模块、信号处理模块
自动驾驶之心

基本特性
 传播特性:
• 传播方式:反射、吸收、透射、衍射
• 反射强度:取决于目标的形状、大小、材质、角度等,一般来说:金属目标 >
水 > 土壤 > 人体 > 塑料和木材
 波段:工作频段一般为30GHz ~ 300 GHz, 波长 1~10mm
• 民用频段:24GHz(工业和医学)、77GHz(远程车载雷达)、79GHz
 目标测量特性:
• 测距:TOF(Time Of Flight)
• 测速:Dopler原理
• 测角度:多根天线+阵列信号处理
 其他特性:
• 沿直线传播:电磁波是由正交的电场和磁场相互作用而产生并以波的形式传播
• 多径干扰:传播过程中遇到障碍物并反射、散射等产生多条路径,导致接收到
的信号由多个分量组成
• 透射:
• 绕射:由于物体表面的不规则,导致信号的一部分绕过物体的边缘向后散射
• 波束:发射出去的电磁波是一个锥状的波束,而不像激光是一条线
• 全天候工作:不受光线影响,恶劣天气工作
自动驾驶之心

毫米波雷达种类02

分类
发展:历经24GHz、77GHz、4D雷达、4D成像雷达(高分辨率)四个阶段
 信息维度:
• 3D:信号天线只在二维方向上排布,输出X / Y/ V
• 4D:水平与垂直方向上,都布置了天线,输出量:输出X、Y、Z、V、
 按照探测距离:短程毫米波雷达(SRR)、中程毫米波雷达(MRR)、远程毫米波雷达(LRR)
 按照安装位置(汽车):角雷达和前向雷达
 按照工作频段:24GHz、77GHz和79GHz毫米波雷达
 波形调制方式:
• 脉冲体制:
• 连续调频波体制:FSK(频移键控)、PSK(相移键控)、CW(恒频连续波)、FMCW(调频连续波)
短、中、远程雷达
角雷达与前向雷达
自动驾驶之心

FMCW毫米波雷达
 FMCW原理:
• 利用高频电路产生特定调制频率(FMCW)的电磁波,并通过天线发送电磁波和接收从目标反射回来的电磁波,
通过发送和接收电磁波的参数来计算目标的各个参数
• 波形:FMCW发送的是频率随时间变化的波形,通常是线性变化的,也称线性调频连续波(LFMCW)
 工作频率:
• 76–81GHz
• 相比24GHz,能做到长距离探测和高距离分辨率
 以大陆ARS408-21为例:
• 测距范围: 0.20 - 250m (长距模式),0.20 - 70m  (短距模
式,±45°),0.20 - 20m (短距模式,±60°)
• 距离分辨率:1.79m(长距模式),0.39m(短距模式)
• 扫描频率:17Hz
自动驾驶之心大陆ARS408-21
短距模式
长距模式

雷达信号处理流程与数据格式03

信号处理和数据格式
 处理流程:
• 发射天线在每一帧中都会发出M个Chirp的信号,每个Chirp的采样个数为N。同时,K个接收天线会收到K组返
回信号
• 混频器将它们与发射信号混合后得到中频信号IF,IF信号经过滤波和ADC,得到三维的ADC数据块
• 对数据块依次进行Range FFT和Doppler FFT,得到RD数据块
• 对RD数据块进行峰值检测,Angle FFT和后处理,得到Target list(Point cloud),采用聚类算法和卡尔曼滤
波检测并跟踪目标
• 对RD数据块进行Angle FFT,得到RAD数据块
RD数据块
Point cloud
RAD数据块
自动驾驶之心

4D毫米波雷达04

4D毫米波雷达
 3D毫米波雷达:
• 3D信息(x, y, v)
• 缺乏高度信息,无法辨别同距离桥洞与前车,虚警造成误刹
• 不能很好地识别静止物体、物体高度或者区分相邻障碍物
 4D毫米波雷达:
• 测高能力:具有高度(俯仰角)信息
• 更高的分辨率
• 探测距离也能更远,最远可达到300m以上
• 输出更密集的目标点云,因此有助于引入神经网络等AI算法处理数据
• 对静态目标检测能力
自动驾驶之心

4D毫米波成像雷达架构
 技术路线:
• 多芯片级联:两片、四片、六片芯片级联,级联方式增加天线数量,形成多发多收通道
• 高集成芯片:将多发多收天线集成在一颗芯片中
• 级联+虚拟孔径:借助虚拟孔径成像算法进行相位调制
 射频硬件部分:大多数雷达厂家采用两片芯片级联、四片芯片级联等
 信号处理硬件:采用FPGA或者高速MCU,利用硬件加速器等,并行处理多颗射频芯片的高速采样信号
 软件和算法:超分辨算法、软件定义雷达、基于深度学习和神经网络点云识别等
Tesla双芯片级联
采埃孚四芯片级联
4D毫米波成像雷达是在现有的毫米波雷达基础上,在硬件、软件和算法上大幅度升级而形成的产品

各类传感器特性对比05

各类传感器特性对比
Radar & Lidar Radar & Camera
• 检测可靠性高,深度信息准确
• 主动式传感器,不受光线影响
• 检测距离远
• 类别和形状感知能力低
• 角度分辨率低
• 毫米波雷达点云更加稀疏,角度分辨率低
• 波束更大
• 相比激光雷达具有更高波动性和时变性
• 毫米波雷达对雨雪雾鲁棒性更强
• 能够测量目标径向速度
自动驾驶之心

各类传感器特性对比
性能指标 4D雷达 3D雷达 激光雷达 摄像头
测速 精度高 精度高 - -
测距 精度高 纵向低、横向高 精度高 精度低
探测距离 300-350m 150-200m 210-250m 150-160m
分辨率(距离\角度) 7.5-60cm/1° 20-60cm/5° 最小1mm/1° -
交通标志\车道线 - - - 可识别
行人识别 可识别 难以识别 易识别 可识别
恶劣天气 不受天气影响 不受天气影响 特殊天气穿透
差
特殊天气成像
差
成熟度 较高 高 一般 高
各传感器基本性能对比
自动驾驶之心

毫米波在多个领域的应用06

毫米波雷达在多个领域的应用
 交通运输领域:
帮助汽车感知周边环境,发现识别物体,通过距离、角度、速度等参数对汽车
避让物体、防碰撞等进行引导,用于实现自适应巡航(ACC)等功能。
 无人机:植保机中稳定保持无人机飞行高度,辅助作业。
 安防监控:
“视频+雷达”联动应用解决方案。与传统摄像机监控相比,能够全面弥补视
频监控的不足,比如光线恶劣天气影响等问题。
 智能家居:
对人体静止状态感应更为灵敏,不受温度、亮度和湿度等影响,可以隐藏在外
壳里面进行检测。
 智慧农业:
实现对昆虫和鸟类的识别,探测跟踪迁飞生物群体了解运动特性,对迁飞的生
物量进行估计,对迁飞的轨迹等进行预测。
 医院和酒店:
在不侵犯个人隐私的情况下,对病人和酒店入住人员的健康状况进行监测,来
调整开关和功率,从而降本增效。
自动驾驶之心

毫米波雷达在多个领域的应用
自动驾驶之心

典型毫米波配置与功能
功能 短程雷达SRR 中程雷达MRR 远程雷达LRR
盲点识别(BSD) 后方 后方 -
变道辅助(LCA) 后方 后方 -
自动代客泊车(AVP) 后方 后方 -
交通拥堵辅助(TJA) - 前方 前方
自适应巡航(ACC) - 前方 前方
前方碰撞预警(FCW) - 前方 前方
自动紧急制动(AEB) - 前方 前方
行人检测系统(PDS) 前方 前方 -
ADAS功能与雷达配置
三种探测距离的雷达各自承担着不同的ADAS功能
自动驾驶之心

3D/4D雷达的领域产品07

领域产品
类别 企业名称 产品名称 合作车企 汽车 量产情况
多芯片级
联
大陆 ARS540 宝马 宝马IX 已量产
安波福 FLR4+\FLR7 集度汽车 2024量产
采埃孚 Premium 上汽 非凡R7 已量产
森斯泰克 SAT77-6 深蓝、理想、
长安等
理想L7 已量产
博世 4D radar第五
代
- - 已量产
集成芯片 Arbe Phoenix和
Lynx
特斯拉和北
汽
- -
虚拟孔径 傲酷 Eagle 通用、长城 - 已量产
 上游:英飞凌、德州仪器等:射频前端MMIC、基带数字信号处理器、天线高频PCB板:
 中游:生产企业:博世、大陆、傲酷、德尔福、森斯泰克、智波科技等
 下游:主要用于无人机、车联网、ADAS等领域
主要玩家:Tier 1、科技巨头、新兴企业
自动驾驶之心

总结
 信号处理流程与数据格式:RAD, RD, 点云
 各类传感器特性对比:信号特性、性能指标...
 毫米波在多个领域的应用:交通、安防、无人机、农业
 3D/4D雷达的领域产品:各公司领域产品
 毫米波雷达种类:3D\4D、探测距离、安装位置、FMCW
 工作原理与传感器特性:检测原理、基本构成、信号特性
 4D毫米波雷达:与3D对比、基本原理
自动驾驶之心

<!-- course-full-migration:autodrive:毫米波雷达和视觉融合感知全栈教程-深度学习+传统方式-8e60de8e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） · 毫米波雷达基础算法详解

毫米波基础算法详解

主要内容
1 毫米波雷达数据处理
2 聚类算法
3 匹配算法
4 滤波算法
5 基于EKF/UKF的跟踪实战

毫米波雷达数据处理01

毫米波雷达点云检测流程
信号发送与接收
信号解析&处理
生成点云
检测&跟踪
自动驾驶之心

雷达信号处理框架
1 合成器:生成一个线性调频信号;
2 发射天线(TX ):发射线性调频信号;
3 接收天线(RX ):捕获反射信号;
4 混频器: 合并RX 和 TX 信号,生成 中频(IF)信号;
雷达信号处理流程 FMCW雷达主射频组件的简化框图
自动驾驶之心

合成器
 作用:用于产生FMCW调制的连续波信号,以实现目标检测和距离测量等功能。
 参数:B为带宽,Tc为chirp周期,tc为起始频率,S为频率变化率
 特性:
• 频率连续变化:FMCW信号的频率随时间连续变化,通常呈线性增长,称为“chirp”。
• 信号周期性:FMCW信号呈周期性变化,这个周期称为“chirp周期”。
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554

混频器
 作用:将TX和RX信号合并生成一个具有新IF信号
 发射信号:
 接收信号:
 IF信号:
其中:
• 输出X_out瞬时频率等于两个输入正函数的瞬时频率之差
• 输出 Xout的相位等于两个输入信号的相位之差
• X_out是正弦波,且频率恒定
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554

目标距离估计
 RX和TX信号之间的时间差:
• 其中,r为目标距离,c表示光速
∆f : Sτ, IF信号的频率(RX和TX信号的频率差),S: 频率变化率(斜率)
 特性1:最大探测距离:
• 带宽限制:∆f<B:频率变化小于带宽
• 采样定理:∆f<Fs/2,中频信号的大小取决于ADC采样频率,需要信号自
身频率两倍的采样频率
• 最大测量距离主要受限于IF的采样频率
 特性2:距离分辨率:雷达能区分两个不同目标的最小距离
• 傅里叶变换理论:观测时间窗口T,可以分辨间隔超过 1/THz的频率分量。
• |∆f1-∆f2 |>1/Tc(一个Chirp的时间Tc就是一个观测窗口)。
• 距离分辨率=∆r>c/(2STc )=c/2B,才能从傅里叶变换的频谱上分离出来。
τ = 2r c
τ = 2r c r = τc 2 = Δfc 2S
傅里叶变换
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554

多目标距离估计
 Tx发送一个chirp,Rx接收来自三个目标的信号
 对IF信号进行FFT操作,产生具有不同的峰值的频谱,每个
峰值表示在特定距离处的目标
 问题?当多个目标距离一致:无法通过range区分
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554

目标速度估计
 测速需要多个调频脉冲信号
• 假设雷达发出两个线性调频脉冲,得到两个相应的IF信号X1和X2:
∆∅1 = 2πfτ = 2πτ c λ = 4πr1 λ
 例子:假设目标的速度为10m/s
• 频率:Chirp时间内物体距离∆s变化只有0.4mm, ∆f1≈∆f2,不显著
• 相位:相位变化为∆∅1-∆∅2= 0.4π ,较为显著
为了避免测量模糊性,最大测量速度:| ΔΦ| < π 代入目标速度公式得: v <
λ
4Tc
两个Chirp在同一频率出现峰值,相位不同
∆∅2 = 2πfτ = 2πτ c λ = 4πr2 λ
∆∅1 − ∆∅2 =
4π(r1−r2)
λ =
4πvTc
λ
中频信号的相位对物体范围的微小变化非常敏感
X2:
X1:
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554
v = (∆∅1 − ∆∅1)λ 4πTc
Φ

生成RDM(Range-Doppler Map)
range-FFT doppler-FFT
 步骤:
1. 与啁啾(chirp)相对应的ADC数据存储为矩阵的行
2. 每行上进行Range- FFT解析范围信息
3. 沿着列进行Doppler- FFT解析每一列(Range Bin)的速度信息
 当目标距离、速度都相同,如何辨别?
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554

目标角度估计
∆φ = 2πfτ = 2πτ c λ = 4πd λ
∆∅1 − ∆∅2 =
4π(d1−d2)
λ =
4πΔd
λ
∆d = dsinθ
θ = arcsin(λ(Δφ1 − Δφ2) 4π )
 最大视场角: ∆∅1 − ∆∅2 < π 得θmax = arcsin(
λ
2l)
 角度分辨率:Δθ >
λ
Ndcosθ
 特性
1)目标的方位角:越靠近雷达FOV的边缘,角度分辨率越低。
2)天线的个数:角度分辨率与天线个数成正比关系
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554

雷达数据格式
 RAD:
1. ADC数据作Range-FFT
2. Doppler-FFT,构建Range-Dopper map
3. Angle-FFT
4. 得到RAD map
RAD(数据格式2)RD(数据格式1)
Point cloud(数据格式3)
 RD:
1. ADC数据作Range-FFT
2. Doppler-FFT,构建RD map
 Point cloud:
1. ADC数据作range-FFT
2. Doppler-FFT,构建Range-Dopper map
3. CFAR后处理
4. 最后对候选点作Angle-FFT,后处理
5. 得到target list
自动驾驶之心
Towards Deep Radar Perception for Autonomous Driving: Datasets, Methods, and Challenges

后处理CFAR (Constant False-Alarm Rate)
阈值1:误检率很低,但是召回率也很低
阈值2:召回率很高,但是误检率也很高
动态阈值:在提高召回率的同时,将误检率保持在一个较低的水平
自动驾驶之心
https://www.ti.com/cn/lit/wp/zhcy075/zhcy075.pdf?ts=1683205103554

后处理CFAR (Constant False-Alarm Rate)
• 对输入数据的每个单元,计算其领域单元的均值(不包括保护单元)
• 该均值乘以比例因子后与当前单元值对比
• 如果当前单元值大,则认为是正确的目标检测
• 反之则认为的噪声
• 比例因子控制着误检率的级别
2D CFAR流程1D CFAR流程
自动驾驶之心

聚类算法02

回顾:毫米波雷达点云检测流程
信号发送与接收
信号解析
生成点云
检测
多目标跟踪框架
点云聚类
目标跟踪
自动驾驶之心

聚类算法
 为了提高自动驾驶的检测性能, 需要进行目标
跟踪
 同时跟踪多个目标需要大量的处理能力和内存
 目标存在多个点云难以直接区分
通过将来自目标的所有检测结果聚类减小开销
自动驾驶之心

聚类算法:K-Means系列
 经典K-Means算法:
1. 定义损失函数,数据标准化
2. 随机选择K个聚类中心
3. 对每个点云,分配其距离最近的中心
4. 所有点云分配完成后,重新计算所有点云簇各自中心作为下一
轮迭代中心,重复第三步
 K-Means++算法:
1. 缺点:随机选择K个中心的做法,需要迭代次数多
2. 改进:在选择下一个中心时选择最远的点
 评价:
• KMeans尤其容易受到异常值的影响
• 很难找到一个合适的K值
• Kmeans 算法会把所有的数据点都进行分类,一些离群点无法剔除
• 主要适用于球形分布的数据
自动驾驶之心

聚类算法:DBSCAN
Density-Based Spatial Clustering Algorithm with Noise,一种基于密度,对噪声鲁棒的空间聚类算法
 核心思想:可以找出形状不规则的cluster,聚类时不需要事先知道cluster的个数
 特点:
• 基于密度,对远离密度核心的噪声点鲁棒
• 无需知道聚类簇的数量
• 可以发现任意形状的聚类簇
https://towardsdatascience.com/explaining-dbscan-clustering-18eaf5c83b31
自动驾驶之心

聚类算法:DBSCAN
 基本参数:
• ε:描述了某一样本的邻域距离阈值;
• MinPts:描述了ε-邻域中的最小样本数。
• 核心点(Core point):点云ε邻域内至少包含了MinPts个点云
• 边界点( Border point):样本x的ε邻域内包含的样本数目小于
MinPts,在其他核心点的邻域内
• 噪音点(Noise):既不是核心点也不是边界点的点
 步骤:
1. 找到所有核心点,纳入核心点列表
2. 遍历每一个未处理的核心对象
3. 搜索ε半径内密度直达点,加入该核心点聚类簇
4. 如果ε内有核心点,则继续第三步,直到找不到新的
核心样本
https://github.com/lyhue1991/PythonAiRoad
自动驾驶之心

匹配算法03

匹配算法:匈牙利
 作用:多目标跟踪中用来解决多目标跟踪中
的数据关联问题
 本质:二分图的最大匹配问题
匹配
T - 1 T
自动驾驶之心

匈牙利算法流程
按照一定规则(距离、类
别)的关系初次分配图
左一分配 左二分配 左三分配(冲突)
首先与左一冲突,将左一分配给右2
分配右2时又与左2冲突,因此将左2分配
给右3
左1分配给右2,左3分配给右1,但是左4
由于占满不进行分配
自动驾驶之心

滤波算法04

KF
https://www.kalmanfilter.net/kalman1d.html
 在许多工程实践中,往往不能直接得到所需要的状态变量的真实值。
 卡尔曼滤波(Kalman filter)是一种利用线性系统状态方程,通过系统输入输出观测
数据,对系统状态进行最优估计的算法。
结合分配结果, 对已经关联的状态值和观测值计算目标状态的最优估计
目标关联
自动驾驶之心

KF流程
https://www.kalmanfilter.net/kalman1d.html
流程
 初始化(只执行一次):初始化系统状态(x0, P0)
 预测:使用状态方程根据上帧状态(目标位置
和速度)计算下个状态
 测量:提供传感器测量值与测量不确定度
 更新:基于 t 时刻的测量和预测,得到一个在 t
时刻更精确的状态
自动驾驶之心

KF:预测
 以2维运动为例:
• 假设:
• 系统对运动的建模是线性(linear)的
• 噪声是符合正态分布(Gaussian)的
• 预测方程:
ෞxk = Fk ෟxk−1 + Bk ෞuk
Pk = FkPk−1Fk T + Qk
• 其中:
• ෞxk为k时刻的估计状态值
• Fk为状态转移矩阵
• ෟxk−1代表k-1时刻的状态
• Bk代表控制转移矩阵
• ෞuk代表控制向量
我们用均值和方差来表
示某一时刻的状态
 其中:
• 均值:均值就是我们定义要知道的一些变量状态,例如位置,速度,
体积,温度等等。它表示随机分布的中心,即最可能的状态。
• 方差:方差表示一种偏离均值的程度
自动驾驶之心

KF:预测
 状态更新:
pk = pk−1 + Δtvk−1
vk = vk−1
• 表示为矩阵形式:
xk = 1 Δt 0 1 Ԧxk−1 = Fk Ԧxk−1
 协方差矩阵更新:
Cov x = Σ
Cov Ax = AΣAT
 综上,得状态和协方差更新方式:
xk = 1 Δt 0 1 Ԧxk−1 = Fk Ԧxk−1
Pk = FkPk−1Fk T
 引入控制变量后:
pk = pk−1 + Δtvk−1 + 1 2 a(t)2
vk = vk−1 + a∆t
• 表示为矩阵形式:
xk = Fk Ԧxk−1 +
∆t2
2
∆t a = Fk Ԧxk−1 + Bkuk
 引入外部干扰:简单地添加Q(过程噪声
协方差矩阵
新的最优估计是根据上一最优估计预测得到的,并加上已知外部控制量修正。而新的不确定性由上一不确
定性预测得到,并加上外部环境的干扰
ෞxk = Fk ෟxk−1 + Bk ෞuk
Pk = FkPk−1Fk T + Qk
状态更新前后的概率分布

KF:更新
Hk转换状态的数据,使它的单位和尺度和传感器一致
联合分布
其感知过程符合贝叶斯法则,其最终分布是
两个分布相乘
预测分布
测量分布
Ԧzk = Hk Ԧxk
Σ = HkPkHk T
观测过程分布:(u1, σ1) = (Z, R),其中观测误差协方差矩阵R,测量值Z
观测状态分布:(u0, σ0) = ( Ԧzk, Σ)
自动驾驶之心

KF:更新
Ԧzk = Hk Ԧxk
Σ = HkPkHk T
自动驾驶之心

EKF:简介
 卡尔曼滤波是用于线性系统,预测模型和观测模型是在假设高斯和线性情况
 扩展卡尔曼滤波将非线性的预测方程和观测方程进行求导,以切线代替的方式来线性化。
 应用于卡尔曼滤波的运动模型,恒速模型CV:
pk = pk−1 + Δtvk−1
vk = vk−1
 假定目标是直线运动的,并不考虑物体的转弯
运动模型的关系转化图
 CTRV模型(恒定转弯率和速度模型):
X t = (x y v θ ω)T
 CTRV状态转移函数:
 此时预测的第一步变成了如下非线性函数:
 其中,g ( ) 表示CTRV运动模型的状态转移函数,u表示处理噪声
自动驾驶之心

EKF:原理简述
一阶泰勒展开
Gt, Ht为雅可比矩阵
自动驾驶之心
用均值“切线”近似
KF&EKF对比

UKF
 1. EKF计算雅可比矩阵很费时 2. 忽略了高阶项,不可避免的引入线性误差
 无损卡尔曼滤波:使用无损变换(unscented transformation),主要通过n个在先验分布中采集的点(sigma points)通
过采样用新的高斯分布去逼近非线性变换的分布
 无损变换
1. 计算多个sigma point,能够代表当前的分布
2. 将这些点通过非线性函数变换成一些新的点
3. 基于这些新的sigma点计算出一个高斯分布
 流程
1. 原变量高斯分布采样
2. 采样点非线性变换
3. 加权统计变换结果
自动驾驶之心
UKF

UKF
3. 预测均值和方差:系统状态量的k+1步预测
均值和协方差矩阵
a. 首先要计算出各个sigma点的权重
b. 基于每个sigma点的权重去求新的分布
的均值和方差
 预测
1. 产生sigma point: n维度高斯分布,产生 2n+1个sigma点,其中第一个就
是当前状态的均值 μ,剩余点为:
2. 预测sigma point,用非线性函数 g()来进行预测
λ是一个超参数,λ越大, sigma点就越远离状态的均值
自动驾驶之心

UKF  测量更新
1. 预测测量(将先验映射到测量空间然后算出均值和方差)
以Radar为例:
得到sigma point
2. 更新状态
自动驾驶之心

基于EKF/UKF的跟踪实战05

<!-- course-full-migration:autodrive:毫米波雷达和视觉融合感知全栈教程-深度学习+传统方式-03dd9eec -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） · 基于深度学习的雷达点云目标检测

基于深度学习的雷达点云目标检测

主要内容
1 雷达检测背景
2 基于原始数据检测方法
3 基于稀疏点云检测方法

雷达检测背景01

各类数据形式检测流程
毫米波雷达检测算法:背景
数据类型特点
 RD数据:
• 距离与多普勒信息
• RD数据对于静止目标的检测和定位相对较差
• 在需要高分辨率的近场应用中不适合
 RA数据:
• 距离和方位角信息
• RA图很难分离静态杂波和运动物体
 RAD数据:
• 距离,角度,多普勒频移信息
 PointCloud:
• Points(x, y, v, RCS, ...)
• 信息损失较大
数据流
 输入:
• Pre-CFAR:RD, RA, RAD Map:信息丰富,不直观, 难以解释
• After CFAR :Point cloud:信息稀疏,易于解释,处理速度快
 处理:卷积,聚类,PointNet变体,体素化...
 输出:Target list(x, y, cls...)
Towards Deep Radar Perception for Autonomous Driving: Datasets, Methods, and Challenges

毫米波雷达检测算法:背景
检测算法分类
 RA数据: RODNet[2]
• 数据处理:使用Range FFT,Angle FFT处理,为每个采样的chirp获得一个复杂的RA图
• 算法:RA图序列被发送到卷积层,检测头预测每个类别的置信度分布图
 RD数据:[1]
• 数据处理:使用Range FFT, Doppler FFT,产生范围-多普勒(RD)图
• 算法:使用UNet分割模型用于拓展和点目标检测
 RAD数据:RADDet:
• 数据处理:Range-Azimuth-Doppler雷达数据,以及边界框、类别标签和极坐标的2D边界框
• 算法:基于YOLO,通过2D卷积提取特征并在RD, RA数据上分别预测目标2D边界框
 PointCloud:RadarPointNet, RadarPointGNN
• 迁移现有点云检测算法:Voxel-based, Point-based...
雷达点云3D检测效果图
自动驾驶之心
雷达RF数据检测效果
[1]Range-Doppler Detection in Automotive Radar with Deep Learning
[2] RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization

毫米波雷达数据格式与数据集概览
 点云数据集(稀疏点云)
➢ 3D数据集: RadarScenes(点云级别标注),NuScenes(RC融合常用),
PixSet, Pointillism,Zendar,Dense,RADIATE
➢ 4D数据集: Astyx Hires2019, TJ4DRadSet,View-of-Delft(多模态)
 原始数据集( Range-Azimuth-Doppler数据块,Range-Azimuth数据块)
➢ CRUW(RA),RADDet(RAD)、K-Radar(4D Tensor), Zendar, CARRADA
Yi Zhou:Towards Deep Radar Perception for Autonomous Driving: Datasets, Methods, and Challenges
RadarScenes:点云数据标注
CRUW: RA tensor
K-Radar: 4D radar tensor
RADDet: RAD tensor

NuScenes
•传感器配置:
• 大陆ARS 408-21
• 13Hz 采样率
• FMCW 77GHz
• 最远250m探测
• 速度分辨率:0.03米/秒
 第一个公开发表的大型包含雷达数据的多模态数据集
• 波士顿和新加坡采集的1000个驾驶场景
• 每个场景20秒,共计大约15 小时的驾驶数据
• 140 万个对象边界框
• 当前融合检测主流工作常用的数据集之一(CenterFusion, CRAFT,
FUTR3D, RCBEV)
 传感器参数
• 140万帧图像数据(6个Camera, 12Hz)
• 40万帧激光雷达数据(1个LiDAR, 20Hz)
• 130万帧毫米波雷达数据(5个Radar, 13Hz)
nuScenes: A multimodal dataset for autonomous driving
传感器布置
数据集场景示例
自动驾驶之心

RadarScenes
 第一个点云级别标注的数据集
• 场景:城镇、隧道、乡村
• 大小:158个sequences,点云上7500个被标注数据
• 类别:五大类,Car、Large Vehicle、Two-Wheeler、Pedestrian和Pedestrian Group
• 多个天气下的数据采集
• 忽略了静止和形变物体
• 雷达数据直接标注在Global Coordinates,数据包含(RCS,  v, x,  y, label_id, track_id)
RadarScenes: A Real-World Radar Point Cloud Data Set for Automotive Applications
传感器布置
数据示例
自动驾驶之心

CARRADA
 RAD 数据集
• 大小:12666帧(21.1分钟)7193帧包含标注
• 种类,行人,自行车和汽车
• 标注的格式,sparse point,bounding box和dense mask
• 数据格式:RA, RD, RAD
• 半自动化标注(camera)
• RD和RA数据分辨率:256x64, 256x256
 雷达参数
• FMCW 77 GHz
• 带宽B=4 GHz
• 每帧Chirp个数 64
• Chirp的采样个数 256
• 最大测量距离 50 m,距离分辨率 0.20 m
• 径向速度分辨率 0.42 m/s
CARRADA Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations
RD & RA数据块
自动驾驶之心

CRUW
 大规模的Range-Azimuth数据集:
• 场景:Parking lot,Campus road, City street, Highway
• 大小:3.5小时, 40万帧图像和雷达数据
• 标注:位置,类别
• 评价指标:point-based detection: AP, AR, DQF1
Rethinking of Radar’s Role: A Camera-Radar Dataset and Systematic Annotator via Coordinate Alignment
传感器配置
RA数据生成
多模态融合自动化标注流程

View-of-Delft
 大规模的多模态4D雷达数据集:
• 大小:8600帧的64线LiDAR, camera和3+1D雷达数据
• 标注:3D object box, 轨迹ID
 传感器配置
• ZF FRGen21 3+1D雷达(13Hz)
• 立体摄像机(1936 × 1216 px, 30 Hz)
• Velodyne HDL-64 S3激光雷达(∼10 Hz)
• RTK GPS, IM, 车轮里程计
https://tudelft-iv.github.io/view-of-delft-dataset/
传感器配置
自动驾驶之心

数据集的发展趋势与挑战
 趋势:
➢ 多模态数据
➢ 多数据类型
➢ 多雷达协同
➢ 大规模数据
➢ 丰富的标注信息
 挑战:
➢ 真值的标注:
1. 其他传感器作为真值会有域间差异
2. 不同传感器间测量距离差异
3. 时间空间对齐
➢ 更优质的数据:
1. 更加密集的点云数据
2. 提高高度、水平方向的分辨率
➢ 更多极端场景:
1. 强光或者夜间环境下
2. 雨雾等天气下
自动驾驶之心

基于原始数据的检测方法02

原始数据检测范式
 RA Map:ADC – Range FFT – Angle FFT – RA Map – Conv – Detection Head
Vehicle Detection With Automotive Radar Using Deep Learning on Range-Azimuth-Doppler Tensors

RODNet:简介
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization
 数据:
• 数据输入:RF Images:dimension (CRF, T, n, H, W)
• 真值:多模态融合(camera-radar)自动生成监督信号
 模型pipeline:
• 输入RF Images第一帧(T=1), input=(CRF, n, H, W)
• RODNet处理得ConfMaps(Ccls, T, H, W)
• L-NMS后处理得target list
RODNet流程

RODNet:数据处理
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization
预处理:RF Images
Radar & Camera Supervised
合
并
多
模
态
预
测
模型

RODNet:网络结构
 Pipeline:
Input(CRF, n, H, W)  - M-Net  - RODNet - NMS  - Target list
 M-Net:
提取同帧不同chirp的动态运动特征,得(C1, H, W),
C1=filter num
 编码-解码器结构:
利用时序可变形卷积(TDC),Inception的卷积结构,U型
特征融合方式得到不同帧的ConfMaps(Ccls, T, H, W)
RODNet网络架构
TDCM-Net
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization

RODNet:M-Net
 输入: (2, n, H, W),其中2为每个chirp复数图像的通
道数,由实值和虚值构成
 Temporal connvolution:3D卷积, (w, 1, 1)的卷积核,
对n个chirp提取运动信息
 Temporal max-pooling:合并n个chirp的信息
 对多帧RF Images: 得到T帧输出(C, T, H, W)
M-Net
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization

RODNet:encoder-decoder
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization
多帧时序融合
 动机:由于物体的相对运动,物体在RA坐标中的位置可能会发生
偏移
 输入: M-Net的输出(C, T, H, W)
 TDC:卷积核对不同帧相同一处采样位置不同
RODNet
TDC
DCN

RODNet:后处理
 基于位置的 NMS 后处理
• 预测 ConfMap,预测分数致密分布
• 提出目标位置相似性 (OLS),借助非最大抑制(NMS)的思想去除冗余预测
 其中:
• S:目标距离
• κcls= [0, 1]表示类别容错能力, 决定于类别目标平均尺寸
• 相比欧几里德、马氏距离,考虑了对象的大小和距离
 步骤:
• 获得每个grid中,所有Ccls通道中的与8个相邻的峰相比较得最大值(peak),作为一个待定目标集合P
• 选择P中最大得分p,放入最终选择P*
• 计算当前p与所有P集合内的OLS
• OLS大于阈值,从P集合中删除
• 重复步骤2和3,直到P变成空
ConfMap(Ccls, H, W)
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization

RODNet:Loss
 其中:
• 使用binary cross-entropy loss
• D代表由CRF annotations生成的ConfMaps真值
• ෡D代表某个类的ConfMaps
• i, j代表像素位置
• Cls代表某类的ConfMaps
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization

RODNet:实验结果
RODNet: A Real-Time Radar Object Detection Network Cross-Supervised by Camera-Radar Fused Object 3D Localization
不同方法对比
黑夜 强光
消融实验

基于稀疏点云的检测方法03

点云检测范式
 点云生成
• RD数据块做Range-Dopper FFT
• RD Map进行CFAR
• 峰值处Angle FFT得点云数据
 点云目标检测流程
• 使用点云经典的特征处理方法提取特征
• 预设Bbox采样局部点云特征
• 提取预设box特征回归目标属性
自动驾驶之心
雷达点云检测流程框架

Radar-PointGNN:简介
 一种基于GNN的毫米波点云3D目标检测方法
 数据:
• 数据处理:NuScenes官方数据,堆叠5帧点云,点云属性(x, y, RCS, T)
• 真值:汽车,行人
 模型Pipeline:
• 雷达向量编码(non-contexual embeddings)
• 图生成(generate contexual-embeddings) 与 图卷积
• 预测(decoder)
自动驾驶之心

Radar-PointGNN:模型结构
点云图构建
 MLP对单个点云特征进行特征编码
 边和节点定义
• 边:两点距离小于r则认为两点相连
• 节点:点云
 引入T=(0,1...N)帧的雷达信息增加点云密
度,mi为图节点,其中:
• δi为雷达点云的RCS
• ui为目标2D坐标
• Ti为时间帧
• deg(v) 代表点云所连接的边数量
 预测
• 对节点预测类别,尺寸残差,中
心位置残差
 后处理:NMS
 节点特征更新:
• 聚合边(max-pool)的特征
• MLP处理
• 加入节点历史节点特征,生成最后
contexual-embeddings

Radar-PointGNN:Loss
 预测:
 尺寸:类别尺寸+预测尺寸
 位置:节点(点云)位置+预测位置
 损失计算:
• 类别损失:每个点云作为base unit
• 其他损失:3D Box作为base unit
自动驾驶之心

Radar-PointGNN:后处理
 后处理
• 雷达数据稀疏,其预测结果也较为稀疏,作者将threshhold设置为0.1,避免重复
预测
自动驾驶之心后处理伪代码

Radar-PointGNN: 实验
 点云稀疏:个别类仅有10%召回率
 图神经网络更有效地聚合上下文信息
自动驾驶之心

RadarPointNet:简介
 Pipeline:
• 输入点云 – 产生2d proposal – 点云分类&分割 – 预测
 数据:
• 数据输入:点云数据(Ulm University)
 主要模块:
• 借鉴Frustum-PointNet基于点云生成Proposal初步划分前背景
• Classification and 2D Segmentation:提取前景点云
• Amodal 2D Box estimation:提取patch全局信息回归目标属性
自动驾驶之心
2D Car Detection in Radar Data with PointNets

Radar PointNet:数据处理
 数据采集:
1. 目标:一辆测试车
2. 传感器:两个大陆公司的ARS 408-21 Premium雷达传感器,安装在车辆的前角。
3. 车辆配置:GeneSys ADMA(测量汽车位置\朝向\速度信息)
 真值生成:points
• 根据ADMA自动标记car points
• 对points生成proposal
 输入数据:
• 数据:n x 4, 其中 4 => (x, y, v, σ)
• 数据构成:单帧雷达数据
自动驾驶之心
ARS 408-21 Premium
2D Car Detection in Radar Data with PointNets

Radar PointNet:Proposal点云分割与分类
主要结构
 Classification Network:
• 多层MLP提取单个点云特征
• Max pool提取proposal全局特征
• FC输出类别得分
 Segmentation Network:
• 拼接多层次特征:local, global, scores
• MLP预测多个点类别得分
自动驾驶之心

Radar PointNet:目标属性预测
主要结构
 Amodal 2D Box Estimation Network:
• T-Net:预测平移加之到input points纠正偏移
• 多层MLP:提取点云特征
• Max pool:提取全局特征
• FC:回归目标属性:
• 尺寸:分类任务,类别尺寸模板
• 朝向:预测bins + 回归值(修正)
• 中心位置:中心绝对坐标+T-Net偏移值+相对偏移值(相对中心偏移)
自动驾驶之心
最终目标中心位置
朝向分类为多个bins
[1]Frustum PointNets for 3D Object Detection from RGB-D Data

Radar PointNet:Loss
 损失
 其中:
• Lcls, patch类别损失
• Lseg, patch内点云分割损失
• Lc1−reg,中心回归的残差损失(from T-Net)[1]
• Lc2−reg,中心回归损失(from Regression PointNet)
• Lh−reg,朝向回归损失
• Lh−cls, 朝向分类损失(bins class)
• Ls−reg, 尺度类别预测(类别尺寸模板)
• Lcorner,综合损失,优化box的中心、尺寸和角度
自动驾驶之心
[1]Frustum PointNets for 3D Object Detection from RGB-D Data

总结与对比04

对比与结论
 对点云处理:Point-wise和Voxel-wise
1. point-wise,计算复杂度与点云数量呈线性,大量的voxel等于0值造成计算资源浪费,受到检测距离和效率之间做平衡
2. 通过voxel等方法会造成过度降采样和中心特征丢失。由于radar的稀疏性采用point-wise的方法并不会导致很大的延迟
 原始和点云两种数据对比
1. 基于radar点云的检测都是需要预定义每个需要检测的类的bouding box大小
2. regression任务上缺乏可参考的尺寸特征(仅有RCS)
3. 在RAD数据中带有目标的横截面积等信息,更好回归目标属性。
 TIPS
1. 深度学习适于处理底层数据:Range-Azimuth-Doppler数据,Range-Azimuth-Chirp数据
2. 3D可变形卷积用于融合多帧数据
3. 点云相对稀疏,迁移lidar算法存在较大差距
4. 单帧数据噪声较大,更加依赖于时序融合
自动驾驶之心

感谢聆听04

<!-- course-full-migration:autodrive:毫米波雷达和视觉融合感知全栈教程-深度学习+传统方式-06427432 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） · 毫米波雷达视觉融合的2D检测任务

毫米波雷达视觉融合2D检测

主要内容
1 RV融合背景
2 融合思路
3 常用评价指标
4 常用数据集
5 CRFNET
6 RRPN
7 主流融合思路汇总6
7 2D融合检测算法实战

RV融合背景01

融合背景:为什么融合?
雨滴遮挡 光线昏暗
传感器性能分布
 毫米波雷达优势?
• 价格便宜
• 全天候工作:对雨雪雾穿透性
• 距离测量精准
• 能够获得目标精准速度
 毫米波雷达劣势?
• 点云稀疏
• 噪声多(多径干扰等问题)
• 角度分辨率等较低
• 缺乏高度信息(3D雷达)
 我们希望从相机雷达融合获得什么?
• 感知系统对光线、天气的鲁棒性
• 提高对目标其他属性(速度)感知能力
• 减小相机位置估计不确定性
• 整体提高感知系统边界
自动驾驶之心

融合背景:实例场景
自动驾驶之心
 黑夜天气:漏检,虚警
 雨夜(摄像头水滴):漏检,虚警
真实 融合检测 相机检测

融合背景:融合带来的问题
点云与标注框分布图
车载传感器对比
无可避免的引入了一些需要解决的问题:
 传感器的信噪比不同带来的融合特征融合问题
 降低系统运行的实时性(尤其是双分支结构)
 融合算法复杂度提高(融合阶段、模态对齐等)
自动驾驶之心

RV融合思路02

融合思路 三种融合方法代表性工作
Early Fusion Feature Fusion
Late Fusion
名称 代表工作 优势 劣势
Early Fusion RRPN, RadSegNet 减小数据损失
全面、更丰富的输入信息
计算量大
易受数据噪声影响
Feature Fusion CRFNet, RVNet 减小计算复杂度
处理传感器异构性
发挥模态互补
中间特征交互设计复杂
算力要求大
Late Fusion Yodar 更大灵活性
即插即用
延迟
缺乏传感器间深入交互

融合思路 发展脉络
CRFNet
(2020/01)
CenterFusion (2020/11)
CRAFT (2022/09)
Yodar (2020/11)
SAF-FCOS(2020/11)RPRN (2019/05)
GRIF Net(2020/10)
特征融合(3D检测)
特征层融合
后融合
早融合
自动驾驶之心
RCBEV(2022)
CRN(2023)
REDFormer(2023)

常用评价指标03

评价指标: PASCAL VOC
自动驾驶之心
 基础定义:
• IOU:预测的框和真实框的重叠比例,判断pred属于哪个GT(Ground Truth)
• TP (True Positive):正确的检测,IOU  ≥  Threshold,置信度 > confidence
• FP (False Positive):错误的检测,没有匹配上 GT (IOU < T, GT已被分配)
• FN (False Negative):漏检的 GT,即没有被匹配上目标的 GT
 准确率(Precision):某类预测目标(preds)中,预测正确目标的占比:Precision = TP / (TP + FP)
 召回率(Recall):某类真实目标(GT)中,模型预测正确目标的比例: Recall = TP / (TP + FN)
Preds && GT
IOU

评价指标: PASCAL VOC
自动驾驶之心
当设定不同的 confidence 时,输出的检测目标数量不同,由此计算得到的 Precision 和 Recall 也不同
 PR曲线
• 根据不同的Confidence ,得到一系列 Precision 和 Recall ,连起来得到PR曲线
 AP: PR曲线与x轴所围成的面积,即为当前类别的AP值
 问题:
 对于大部分判定为 TP 的目标,一个网络的目标 IOU 值很高,框非常贴合 GT;另一个网络的目标 IOU 值刚刚
超过阈值,两个网络计算出来的 mAP 值近似
PR曲线
相似IOU的Preds(红色)与GT(黑色)匹配对

评价指标(2D融合检测)
自动驾驶之心
 考察不同 IOU 阈值下的性能表现
• AP:在所有11个 IOU 阈值上计算出来的 mAP 的均值(最主要的度量指标)
• AP@.5IOU:阈值取0.5时的 mAP 值(等价于 VOC mAP)
• AP@.75IOU:阈值取0.75时的 mAP 值
 针对目标大小分别进行了统计
• AP(small):像素面积小于32^2的目标,在所有11个 IOU 阈值上的AP
• AP(medium):像素面积介于32^2和96^2之间的目标,在所有11个 IOU 阈值上的AP
• AP(large):像素面积大于96^2的目标,在所有11个 IOU 阈值上的AP
CRFNet
SAF-FCOS
不同IOU的PR曲线
COCO数据集评价指标

RV融合数据集介绍04

nuScenes:简介
•五个长程毫米波雷达:
• 大陆ARS 408-21
• 13Hz 采样率
• FMCW 77GHz
• 最远250m探测
• 速度分辨率:0.03米/秒
 第一个公开发表的包含雷达数据的多模态数据集
• 数据集来源于波士顿和新加坡采集的1000个驾驶场景
• 每个场景选取了20秒长的视频,共计大约15 小时的驾驶数据
• 140 万个对象边界框
• 当前融合检测主流工作常用的数据集之一(Centerfusuion,
CRAFT, FUTR3D, RCBEV)
 传感器参数
• 140万帧图像数据(6个Camera, 12Hz)
• 40万帧激光雷达数据(1个LiDAR, 20Hz)
• 130万帧毫米波雷达数据(5个Radar, 13Hz)
自动驾驶之心
https://www.nuscenes.org/nuscenes

nuScenes:文件结构
自动驾驶之心
主目录
sweepssamples
maps
V1.0-trainval

nuScenes:标注
Schema流程图
自动驾驶之心

nuScenes:标注
注释和元数据都涵盖在一个关系型数据库中
 Vehicle:采集设备
• log:日志信息,Extraction的信息都来自这里;
• map:地图数据;
• calibrated_sensor:特定传感器的标定参数;
• sensor:特定的sensor类型;
 Extraction:提取的数据
• scene: 20s长的连续帧序列;
• sample: 带标注的关键帧,多个sample指向一个scene ;
• sample_data: 具体传感器的数据,多个sample_data指向一个sample;
• ego_pose:自车相对于世界坐标系的位姿;
 Annotation:标注
• instance:某个目标的标注信息;
• lidarseg:sample_data的lidarseg标注;
• sample_annotation:一帧中某个目标的包围框(世界坐标系下);
 Taxonomy:分类
• category:类别;
• attribute:属性;
• visibility:可见性,分为:0-40%,40-60%,60-80%,80-100%;

nuScenes:数据分布
自动驾驶之心

nuScenes:雷达数据
自动驾驶之心

CRFNET05

CRFNet:特征融合
 一种基于特征融合的2D检测网络(Camera Radar Fusion Net)
 数据:NuScenes + TUM数据集(自采)
 Baseline: RetinaNet
 创新点:
 数据:
• Line expansion:点云从点扩张到与地面垂直的直线
 训练
• BlackIn:随机丢失图像数据,增强Radar学习比重
 Learned Fusion:自适应融合多尺度多模态特征
 对融合时雷达特性进行了丰富的实验挖掘和验证
https://github.com/TUMFTM/CameraRadarFusionNet
CRFNet
自动驾驶之心

CRFNet:数据处理
主要部分
 相机和雷达传感器的空间校准
• 根据外参内参投影矩阵投影到FOV
 处理雷达回波中缺失的高度信息
• 根据距离(深度)设置3m定高扩充
 处理雷达数据的稀疏性
• 叠加多帧点云并补偿自车偏移
 减少雷达数据中噪声或杂波的地面实况过滤方法
• AF: 将不含有radar points目标去除
• GRF: 将目标外雷达点滤除
数据处理pipeline:
点云输入: (x, y, RCS)
转换到垂直的图像平
面
雷达投影图像
点云高度扩展
融合13个雷达周期(约1秒)数据
AF & GRF
过滤前
过滤后

CRFNet:网络结构
 雷达输入: (2, H, W)
• Distance, RCS
• 在没有雷达返回的图像像素位置通道值设置为0
 雷达分支:
• 输入:点云图像
• Max-pooling
 图像分支:
• 输入:augmented images(5, H, W)
• VGG-16
 特征融合(neck):
• 输入:不同尺度融合特征
• FPN
 检测头(head):
• 输入:不同尺度融合后的多模态特征
• Class , bbox(using focal loss)
A Deep Learning-based Radar and Camera Sensor Fusion Architecture for Object Detection
网络架构

CRFNet:backbone & neck
A Deep Learning-based Radar and Camera Sensor Fusion Architecture for Object Detection
自动驾驶之心
Backbone
 建立在RetinaNet的基础上:
• VGG-16 backbone: 主分支,处理多模态数据,在
浅层、深层融合多模态数据(辅助分支)
• Max-pooling backbone: 辅助分支,处理雷达数据,
提供多尺度雷达原始信息
Neck
 建立在FPN的基础上:
• 以5-level核心向浅层、深层融合多尺度特征
• 融合radar, image分支的多尺度特征
• 在3, 4, 5, 6, 7获取不同尺度特征图用于head输入
输入: augmented images
雷达特征
雷达特征
图像特征
融合特征

CRFNet:detection head
A Deep Learning-based Radar and Camera Sensor Fusion Architecture for Object Detection
自动驾驶之心
 输入:五张特征图:P3, P4, P5, P6, P7
 框回归与分类子网络:
• 框回归子网络
1. 输入:Pi层的特征
2. 输出:[batch_size, anchor_nums, 4]
• 分类子网络
1. Pi层的特征
2. [batch_size, anchor_nums, class_nums]
 后处理:NMS
 训练策略:
• BlackIn (Dropout启发), 以一定概率随机停用摄像机图像数据的所有输入神经元。
1. 提升弱模态融合贡献
2. 减小对强模态的过度依赖(camera失效)
RetinaNet

CRFNet:Focal loss
A Deep Learning-based Radar and Camera Sensor Fusion Architecture for Object Detection
自动驾驶之心
pt,类别接近程度
γ, 类别接近程度
 RetinaNet保持一致
 One-stage vs Two stage:
• One-Stage: 铺设密集锚框导致正负样本不均匀
• Two-Stage: 候选区域样本比例相对均衡

CRFNet: 实验
可视化对比 消融实验
TUM数据集
 总结
1. 仅加入雷达数据带来的提升非常微小(0.35%)
2. 去除背景点云(GRF)并仅保留融合目标(num_pts > 0)(AF) 提升较大(12.96%)
3. 通过加重雷达数据的学习比重能够带来一定的性能提升(0.13%)
4. 引入先验丰富毫米波原始表征:Line Expansion使得毫米波覆盖范围增大,弥补缺乏高度的不
足
 AF:它只考虑被至少一个雷达点检测到的标注
 GF:过滤掉2D Bbox外的雷达点云

RRPN06

RRPN:背景
自动驾驶之心https://github.com/rbgirshick/rcnn
https://arxiv.org/pdf/1504.08083.pdf
1.候选区域生成: selective search生成1K~2K个候选区域
2.特征提取: 对每个候选区域,使用深度卷积网络提取特征
3.类别判断: 特征送入每一类的SVM 分类器,判别是否属于该类
4.位置精修: 使用回归器精细修正候选框位置
1. 生成提议:使用selective search选取建议框
2. 提取区域特征:每个建议框,从特征图中找到对应
位置截取出特征框并输出定长向量
3. 属性预测:全连接计算分类得分和bounding box。
4. 对输出的得分矩阵使用非极大抑制方法选出少数框
RCNN Fast RCNN

RRPN:背景
自动驾驶之心
https://github.com/mrnabati/RRPN
替代Selective Search
 传统RCNN based方法区域提议步骤计算昂贵
 它仅依靠雷达检测来提出感兴趣的区域
 替代Fast R-CNN最初使用的Selective Search算
法
 更快的运行速度下(100× faster)
 更高的平均精确度(AP)和平均召回率(AR)

RRPN:数据处理
自动驾驶之心
https://github.com/mrnabati/RRPN
 类别标注:
• 三维边界框转换为二维
• 合并了类似的类别:儿童、成人和警察
• 使用的类别是汽车、卡车、人、摩托车、自行车和公共汽车
 数据集构成:
• NS-F::只包含来自前置摄像头和前置雷达的数据,有23000个样本
• NS-FB:来自后置摄像头和两个后置雷达的数据,这个子集有4500张图像
 0.85-0.15的比例分割,分别用于训练和测试

RRPN:网络结构
自动驾驶之心
https://github.com/mrnabati/RRPN
Points of Interest (POI)
 4种不同的尺寸和3种不同的长宽比来生成锚点
 每幅图像的物体提议数量限制为2000个
 COCO数据集预训练,并在NS-F和NS-FB微调
 评价指标:同COCO
Points of Interest (POI)

RRPN:实验
自动驾驶之心
https://github.com/mrnabati/RRPN
 RRPN在几乎所有指标上都优于选择性搜索。
 对于NS-F数据集,RRPN在人、摩托车和自行车类别中的表现远远超过了选择性搜索
 对于NS-FB数据集,RRPN在所有类别中都优于选择性搜索,除了公共汽车类别
 检测实时性:RRPN:70~90 FPS, selective search: 0.5 FPS
 重叠目标:RRPN能够分辨重叠目标
检测结果(GT, SR, RRPN)

主流融合思路汇总07

其他工作
Yodar(后融合)
RVNet
(特征融合)
SAF-FCOS
(特征融合)
RadarFPN(特征融合)

总结
 雷达数据处理方式:
• 直接投影到FOV:1. 高度扩宽(line expansion) 2. 半径扩宽
• 叠帧:叠加5-13帧不等,自车偏移补偿
 对齐方式
• 前融合:投影点云数据作为POI(point of interest)
• 后融合:雷达分支与图像分支预测结果交集
• 特征融合:
1. 在经典2D检测网络额外引入雷达特征分支,生成图像特征补充
2. 融合方法:通过相乘、直接相加、叠加等操作对图像特定ROI提供所需特征
3. 特征获取:对融合后的特征进行深度融合,提取不同尺度融合特征
 优缺点&局限性
• 点云投影后,角分辨率带来的模糊问题进一步放大(数据对齐)
• 2D卷积的局部相关性错误关联
• 点之间的重叠
• 投影矩阵误差 + 毫米波雷达定位误差

2D特征融合算法实战08

后融合
 对齐方式
• 在传统的2D(anchor-based, anchor-free)方法中额外引入雷达特征分支
• 对齐方式:将点云通过外参矩阵投影到图像平面,直接使用点云或者直线扩展生成特征补充通道
• 融合方法:通过相乘、相加、叠加等操作对图像特定ROI提供所需特征
• 特征获取:对融合后的特征进行深度融合,以在不同特征尺度进行检测
 融合方法
 优缺点&局限性
• 雷达点云投影后,角分辨率带来的模糊问题进一步放大(数据对齐)
• 2D卷积的局部相关性并不适用于雷达投影后的点云数据,造成信息损失

<!-- course-full-migration:autodrive:毫米波雷达和视觉融合感知全栈教程-深度学习+传统方式-b5aa7643 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） · 毫米波雷达视觉融合3D检测

毫米波雷达视觉融合3D检测

主要内容
1 RV 3D融合检测背景介绍
2 RV融合思路介绍
3 常用评价指标
4 常用数据集
5 CENTERFUSION
6 RCBEV
7 CRAFT
8 主流融合思路
9 FUTR3D实战

融合背景01

融合背景:定义
自动驾驶之心
 3D环境感知:通过使用多种传感器和技术,对周围的三维环境进行感知、理解和建模的能力
 3D检测:
• 2D目标检测方法只能提供图像平面信息,无法获取物体的真实尺寸和深度信息
• 规控模块是在以自车为中心的世界坐标系下进行工作的,要求感知模块也要输出相应坐标系的结果
 3D融合感知挑战:
• 图像平面空间融合拓展到3D空间
• 对图像信息的融合挑战增加(FOV -> BEV)
• 算力要求更高
增强现实 机器人导航 自动驾驶

融合背景:极端场景
自动驾驶之心
真实目标 融合方案 相机方案4D毫米波雷达

融合背景:自动驾驶感知层
自动驾驶之心
Towards Deep Radar Perception for Autonomous Driving: Datasets, Methods, and Challenges
 自动驾驶车辆的感知系统作为车辆路径规划的依据,是至关重要的环节
 多传感器融合感知:
• 提高感知准确性,可靠性和稳健性
• 有效降低成本,多个低精度传感器融合下的精度通常优于使用单个高精度传感器
多传感器融合感知框架Apollo软件架构

融合背景:业界多传感器融合方案
自动驾驶之心
等级 功能 传感器
L0-L2 前向ADAS 1 Radar 1 Vision
侧后方ADAS 2 Radar
L2+ 5R1V、5R2V、5R5V
L4 L+V+R
5R1V
2R 7V 1L

融合背景: 学术界RV融合发展
CRFNet
(2020/01)
CenterFusion (2020/11)
CRAFT (2022/09)
Yodar (2020/11)
SAF-FCOS(2020/11)RPRN (2019/05)
GRIF Net(2020/10)
特征融合(3D检测)
特征层融合
后融合
早融合
自动驾驶之心
RCBEV(2022)
CRN(2023 SOTA)
REDFormer(2023)
3D融合检测的时代早已到来!

融合思路介绍02

融合思路:融合方式
自动驾驶之心
 Early-Fusion
• Data + Data
 Deep-Fusion
• Feature + Feature
 Late-Fusion
• Object + Object
 Asymetry-fusion
• Different level
Multi-modal Sensor Fusion for Auto Driving Perception: A Survey

融合思路:融合方式
自动驾驶之心
Multi-modal Sensor Fusion for Auto Driving Perception: A Survey
Early-fusion
Late-fusion
Deep-fusion
Asymetry-fusion

常用评价指标03

常用指标: nuScenes
自动驾驶之心
 mAP:AP的阈值匹配不使用IoU来计算,而使用在地平面上的2D中心距离d(0.5,1,2,4)来计算。解耦了物体的尺
寸和方向对AP计算的影响
 mATE:Average Translation Error,平均平移误差(ATE) (单位为米).
 mASE:Average Scale Error, 平均尺度误差(ASE) 是1 – IoU
 mAOE:Average Orientation Error.平均角度误差(AOE) , 偏航角差
 mAVE:Average Velocity Error.平均速度误差(AVE) , 二维速度差的L2 范数(m/s)
 mAAE:Average Attribute Error,平均属性错误(AAE) 被定义为1−acc
  NDS: 综合考虑mAP和各项指标

常用指标: Waymo
自动驾驶之心
 两个难度LEVEL1和LEVEL2
• bbox内点数量小于5:LEVEL2
• 其余LEVEL1
 WOD还从距离远近来考察检测效果,0-30m,30-50m,50m以上
 AP & APH,传统AP和平均角度误差

常用数据集04

常用数据集:NuScenes: 3D检测相关(补充)
自动驾驶之心
 标注真值的坐标是全局坐标系下的坐标,所有转换都必须先转到车身坐标系(ego vehicle frame),
然后再转换到目标坐标系
坐标转换关系坐标转换关系
Radar frame

常用数据集:VoD
 相机:
• 30赫兹的速度提供1936×1216像素的彩色图像
 4D毫米波雷达
• ZF FRGen21 3+1D雷达
• [x, y, z, RCS, v_r, v_r_compensated, time]
 里程计:RTK GPS, IMU, and wheel odometry with rate around 30 Hz
 激光雷达:
• Velodyne 64传感器,工作频率为10赫兹
• 数据格式:[x,y,z,reflectance]
 评估指标:
• AP,  AOS
 标注:
• 属性:x, y, z, l, w, h: length, width, height, yaw pitch,
roll
• 类别:Car, Pedestrian, Cyclist, Rider, Unused bicycle,
Bicycle rack, Motor, Truck...
• 其他:occusions(0, 1, 2), activity, unique tracking id

常用数据集:VoD
自动驾驶之心
 ImageSets:
• val.txt、trainval.txt、test.txt
• *.txt内包含用于训练\验证\测试的帧的编号
 calib:
• 每一帧的校准信息
• 相机内参、相对激光雷达或雷达的坐标变换
矩阵(外参)等信息
 velodyne:每一帧的激光雷达或雷达点云数据
 image_2:存储了每一帧的图像
 label_2:存储了每一帧的标注信息(包含边界框参
数、类别等)
数据集文件结构
Multi-Class Road User Detection With 3+1D Radar in the View-of-Delft Dataset

常用数据集:baseline
自动驾驶之心
PP-radar\lidar: PointPillar build on OpenPCDet
主流Radar数据集比较 不同IOU与AP值趋势不同检测距离与AP趋势
[−4 m<x< +4 m, z < 25 m]
Multi-Class Road User Detection With 3+1D Radar in the View-of-Delft Dataset

常用数据集:VoD
自动驾驶之心
雷达点云分布
场景图像
激光雷达点云图
多传感器数据分布
Multi-Class Road User Detection With 3+1D Radar in the View-of-Delft Dataset

CENTERFUSION05

CenterFusion
自动驾驶之心
CenterFusion: Center-based Radar and Camera Fusion for 3D Object Detection Ramin
 基于CenterNet(单阶段,基于中心点预测的方式来定位和识别目标)
 特征融合(Deep fusion),利用雷达和相机进行3D物体检测
 Pipeline:图像首次生成提议 -> 关联雷达数据 -> 生成融合特征图 -> 第二次回归
 双分支结构:
• 图像分支生成初次目标提议
• 雷达分支生成扩充特征
CenterFusion网络架构

CenterFusion:数据处理
自动驾驶之心
 输入:
• 点云:P = (x, y, z, vx, vy)
• 多帧数据:3次累加(0.25s)
 Pillar expansion
• 雷达扩展为一个固定大小的支柱[0.2, 0.2, 1.5]
• 引入先验高度信息,提高图像雷达关联数量
模态关联
雷达通道图
(vx,vy,d)

CenterFusion:网络结构
自动驾驶之心
Primary
Regression
width and height, center offset, 3D
dimensions, depth and rotation
Frustum
Association
Secondary
Regression
Secondary
Regression
Final Results

CenterFusion: Primary Regression Heads: CenterNet
自动驾驶之心
 密集的Anchor(正负样本比例失衡)
 繁杂的调参:base_size, scales, ratio
Objects as Points:https://github.com/xingyizhou/CenterNet
 CenterNet
 应用:2D检测,3D检测,姿态估计
 贡献:去除Anchors,去除了耗时的NMS后处理操作,还
可以应用3D目标检测与人体关键点检测等其它的任务
 Backbone: Hourglass Network, ResNet, DLA
 Head:
• HeatMap: (W/4, H/4, C),C个类别物体中心点的位置热图
• Offset: (W/4,H/4,2),HeatMap精炼,提高定位准确度
• Height&Width: (W/4,H/4,2),点为中心的检测框的宽高
CenterNet

CenterFusion: Primary Regression Heads: CenterNet
自动驾驶之心
Objects as Points:https://github.com/xingyizhou/CenterNet
(W/4, H/4, C)
NMS:是寻找某点与其周围的八个
点之间最大值(3 x 3 max-pooling) 寻找topk个最大值
寻找对应宽高和
offset
检测头预测流程
损失计算
p表示中心点坐标,R表示Heatmap的缩
放因子,෤p为

CenterFusion: Primary Regression Heads
自动驾驶之心
 任务:x, y, h, w  任务:x, y, z, h, w, l, θ, v
 更多预测分支
第一回归头输出
 HM: HeatMap
 WH: 2D Bounding box
 Dimention: H, W, L(3D Bounding box)
 Off: 2D Bounding box
 Dep: depth
 Rot: rotation
 Local offset: 不变

CenterFusion: Frustum Association
自动驾驶之心
 Frustum Association:
• 输入: Dimention(H, W), Depth, σ
• 过程:关联3D Frustum与前景点云
• 得到:雷达图像(channel = depth, velocity)
Primary Regression Heads Outputs
Depth Map
Depth取决于3D Frustum最近点
3D Frustum 关联 点云
生成2D Box
点云高度扩充

CenterFusion: Secondary Regression Heads
自动驾驶之心
 输入:Image + radar features(channels: c + 2)
 输出:depth, rotation, velocity, attribute(H, W, L)
 结构:
• Encoder: 相比一次回归头, 更深卷积层:三个卷积层组成,3×3 2D Conv + 1×1 2D Conv
 Decoder:
• 使用二级回归头属性(depth, rotation, velocity, attribute) ,从一级回归头获取其他物体属性(offset...)
 Loss:
• 中心点热图使用focal loss和属性回归头使用二元交叉熵(BCE)损失
• 其他:L1 Loss

CenterFusion: 实验分析
自动驾驶之心
SOTA对比
消融实验
 速度指标提升较大: mAVE
 金属目标提升较大:car, truck, bus
 消融实验:
• PE:15.4%
• FA:25.9%
• PE+FA:34.5%
• PE+FA+FT:37.8%

CenterFusion: 总结
自动驾驶之心
 如何解决稀疏性问题?
• 多帧堆叠
 如何解决噪点问题?
• 使用相机初步预测滤除
 如何解决相机和雷达视图差异?
 在BEV下关联特征并投影到2D FOV平面
 模态对齐?(本质)
• Feature level

CenterFusion: 一些想法(坑)
自动驾驶之心
1. Radar Images: 加入更多特征信息(目前仅有: depth, velocity)?
1. 引入RCS等更多通道
2. Radar Association:
1. 关联更多雷达信息?
• 当前:3D Frustum深度由最近点云决定:鲁棒性差,丢失信息
• 改进:提取BEV下Frustum点云特征填充Radar Image feature

RCBEV06

自动驾驶之心
RCBEV:Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
 主要贡献:
1. 提出一种双阶段融合3D检测网络(Point Fusion & ROI Fusion)
2. 使用Temporal Spatial Encoder(ConvLSTM)处理多帧雷达时序信息
3. 跨视角融合特征

自动驾驶之心
RCBEV:数据预处理
Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
数据处理流程
 稀疏性问题:
• 多帧点云对齐到当前帧(10 sweeps)
• 环视雷达点云(5 radar: 前向x1, 侧方x4)
 最终输入:
• 雷达点云:(x, y, RCS, velocity_comp)
• 环视图像(6 camera)

自动驾驶之心
RCBEV:网络架构
Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
Image Branch
Radar Branch
Fusion Layer & Detection Head

Image branch 图像特征与深度值外积
自动驾驶之心
RCBEV:Image Branch
Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly Unprojecting to 3D
1. 特征提取&深度估计
• 提取环视特征,同时利用一个深度估计网络估计出Depth
2. 外积(Outer product)
• Depth的信息是“ambiguous”(模棱两可)的,不直接预测的Depth,使用Depth distrbution的方式来表示每个
pixel的Depth
3. Grid Sampling
• Frustum Feature 利用相机外参和内参转换到BEV视角下
• 投影到相应grid 的 Feature 汇总到一个grid 里,之后再进行

自动驾驶之心
RCBEV:Radar Branch
[1]Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
[2]Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting
雷达信息处理流程
 输入:多帧点云
 Spatial Encoder
 Temporal Encoder
 输出:点云体素特征
ConvLSTM:时序对齐

自动驾驶之心
RCBEV:Fusion Layer & Detection Head
[1]Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
 Point Fusion
• 作用:BEV空间中使用卷积融合对齐两个模态数
据,生成多模态heatmap
• 过程:
1. 上采样雷达特征并concate图像BEV特征
2. Conv + BN + ReLU
3. 得到融合特征(256 x
H
8 x
W
8 )
4. 预测heatmap
 ROI Fusion
• 作用:融合两种模态的目标级别特征融合
• 过程:
1. 通道相乘得到(256, 6,
H
8,
W
8 )的heatmap
2. 1x1卷积合并通道(256 ,
H
8,
W
8 )
3. 多任务头预测
多个任务头:cls, reg

自动驾驶之心
RCBEV:Loss
[1]Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection

自动驾驶之心
RCBEV:实验
[1]Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
主流工作对比
多天气实验

自动驾驶之心
RCBEV:消融实验
雷达叠帧数量
雷达特征消融实验(v:velocity, I:intersity)
雷达编码形式
模块消融实验
SOTA对比
 特征:V+I
 叠帧:1->5->15帧,1-5帧提升多,5-15边际效应递减
 编码形式:voxel > pillar
 消融实验:
 Only radar < only camera
 Multi-modal > single modal
 没有雷达时间处理的RCBEV网络,没有设计两阶段融
合的RCBEV模块都没有获得理想的性能

自动驾驶之心
RCBEV:总结
 如何解决稀疏性问题?
• 堆叠到当前帧(most)
• 时序融合(Conv-LSTM)
 如何解决噪点问题?
• 卡阈值
 如何解决相机和雷达视图差异?
 投影到BEV
• Image features(Query-based, LSS-based)
• Radar features(voxel, pillar)
 模态对齐?(本质)
• 二阶段对齐:feature-level & object level
Bridging the View Disparity Between Radar and Camera Features for Multi-modal Fusion 3D Object Detection

CRAFT07

主要贡献
 非对称融合: Proposal level + feature level
 基于极坐标系建模(预测x,y, z   >>>   直接在depth和angle回归目标)
 Soft Polar Association:减弱图像质量对最终融合检测结果的影响:
 Spatio-Contextual Fusion Transformer:充分建模模态间交互
CRAFT架构
动机:雷达具有低精度和测量模糊性
1. 低精度:径向有很高的分辨率和精度,
方位角测量是不准确的
2. 测量模糊: 漏检(低反射目标)和虚警(多
径干扰)
CRAFT:Camera-Radar 3D Object Detection with Spatio-Contextual Fusion Transformer
自动驾驶之心

CRAFT:网络架构
Radar backbone
Camera detector
Fusion layer Detection head
 Radar backbone(PointNet++): 点云级别特征:N1 x C
 Camera detector(CenterNet): Initial proposals: N2 x M
 Fusion layer: 融合来自 Soft Polar Association & Spatio-Contextual Fusion Transformer的多模态信息
 Detection head: 最终结果
CRAFT: Camera-Radar 3D Object Detection with Spatio-Contextual Fusion Transformer
自动驾驶之心

CRAFT :Radar backbone & Camera detector
PointNet++
CenterNet
1. 输入:原始雷达点云 (x, y, z, RCS, vx, vy)
2. 改进自PointNet++, 提取多尺度点云级特征
3. 输出:点云特征 (N x 64)
1. 输入:环视图像(I ∈ RN×H×W×3)
2. 输出:
• Proposals: (x, y, z, w, l, h, θ)
• Proposals数量:64 proposals x 6 = 384
自动驾驶之心

Soft Polar Association
◆ Soft: 深度关联范围自适应
◆ Polar: 极坐标系下(r, θ),关联image proposal和radar points
◆ 步骤:
1. 3D Bbox八个角点转化到极坐标系
2. 划定扇形区域范围(公式2,3)
3. 采样范围内点云(K = 128)关联到Proposal
关联点云与目标框
◆ (r, θ)直接的深度、方位角描述方式,为后面的关联方式
服务
◆ 毫米波在径向距离上误差小更具有关联价值
极坐标系下proposals与点云关联的示意图
径向范围界定
(引入深度不确定性)
方位角范围界定
CRAFT : Soft Polar Association
自动驾驶之心
ri
∅i
rc目标bbox中心, δ可调节参数, σ proposals的预测方差

Image-to-Radar Feature Encoder :图像特征增强毫米波点云
提升点云表征能力
◆ 将image patches下采样到固定大小wxw,在wxw的固定区域进行提取特
征
◆ 利用decoder结构将radar feature作为q, image patch作为k,v,自适应融合固
定区域大小内的图像特征
◆ 得到语义增强后的点云
Radar-to-Image Feature Encoder:自适应融合点云特征
模态对齐与特征融合
◆ 将每个image proposal的八个角点,转换到极坐标系下,并关联对应的点
云
◆ 采样毫米波特征加入3D可学习位置编码
◆ 通过encoder结构自适应融合当前proposal所需要关联的点云并完成融合
◆ 得到融合雷达特征后的proposal feature
CRAFT : Fusion layer
Augmented proposal feature

CRAFT : Fusion layer: Image-to-Radar Feature Encoder
ri
∅i
PointNet++
Radar points(x,y,z)
.....
Image  featurePatches
Deformable MCA
DEFORMABLE DETR: DEFORMABLE TRANSFORMERS FOR END-TO-END OBJECT DETECTION

CRAFT : Detection head
 输入:Augmented proposal feature
 预测头:2- layer multi-layer-perceptron (MLP):
• 融合得分(fusion score):proposal至少有一个前景点的概率
• 位置偏移:proposal center  + offset(极坐标系)
• 中心度(center-ness): proposal至中心的接近程度
• 速度(极坐标系)
• 类别
 最终3D Bbox得分:final_score = [proposal score, fusion score
+ center-ness]
 后处理:NMS(0.05)
自动驾驶之心
 损失:
M,K表示图像建议的数量和相关的雷达点

消融实验
CRAFT:实验分析
自动驾驶之心
FP:FPointNet
FC:Max pooling & concate
FT:Fusion transformer
RoIPool: proposal
Ball Query:proposal center circle
SPA: Soft Polar Association
 对比实验:
 FPS, mAVE, mATE, mAP
 消融实验:
• Fusion method
• 基于注意力机制的融合方法有
效降低定位误差
• Association method
• 有效提高关联点云召回率
• Coordinate system
• 极坐标系使网络更容易学习空
间信息

Proposal与点云注意力权重随Encoder层数加深的变化
 随着层数加深,点云所关联的图像patches逐渐收敛到汽车中心
 红色虚线框为原始的patch大小(后经双线性插值到指定大小)
 红色->蓝色注意力权重增加
 蓝色框为修正后的proposal,黑色是GT 3D Bbox
 修正后proposal的深度精度得到进一步提升
 随着层数加深,image proposal的中心点逐渐从关
联外部点到内部的点
点云(中间红点)与相应图像patch的注意力随着Encoder层数加深的变化
CRAFT : Spatio-Contextual Fusion Transformer

1. 在(r, θ)坐标系中采用自适应的深度误差估计,在径向上更加包容预测误差,给后面融合对齐模块留足提升空间
2. 减小传感器域间差异:渲染radar点云后进行融合,引入模态对齐线索
3. mAP和NDS分别提升8.7和10.8
4. 模型带来的主要收益,是关联方法(SPA)和极坐标系的组合带来的组合收益
5. 极坐标系专注于直接解决径向和角度问题
CRAFT:总结
自动驾驶之心
 如何解决稀疏性问题?
• 堆叠到当前帧(most)
 如何解决噪点问题?
• Soft Polar Association
 如何解决相机和雷达视图差异?
 图像预测proposal投影到BEV下进行模态对齐
 模态对齐?(本质)
• 自适应对齐:
1. Image-to-Radar Feature Encoder
2. Radar-to-Image Feature Encoder

主流融合思路08

主流融合方法
Radar和Camera融合方法目前的一些工作着重于:
◆ 如何选择较优radar特征组织形式服务于最终融合方法:point-wise, voxel-wise, proposal-wise, etc.
◆ 从lidar领域迁移一些新的特征提取方法:例如Lidar由于点云数量巨大,其point-wise feature extractor成本过高的
问题在radar中并不明显
◆ 如何高效关联两个模态的数据:从CRFNet的concatenate到Centerfusion的ROI-Frustum的超参关联,再到CRAFT
的自适应关联
◆ 融合工作中Radar的表征学习占用的篇幅和工作越来越多,从max-pooling,到单层卷积,再到PointNet++和
Transformer,表征能力愈强
◆ 寻求多阶段的融合方法,如CRAFT同时结合proposal-level和feature-level
◆ 引入某些先验,改变毫米波点云在真实空间中的分布和形态(pillar-expansion, line-expansion)
自动驾驶之心

FUTR3D实战09

<!-- course-full-migration:autodrive:毫米波雷达和视觉融合感知全栈教程-深度学习+传统方式-60a64f66 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） · 课程第四章节实战

2D特征融合算法实战:SAF-FCOS
项目代码地址:https://github.com/nacayu/SAF-FCOS.git

主要内容
1 FCOS基础
2 SAF-FCOS简介
3 网络架构
4 数据处理
5 环境配置
6 代码详解
7 效果展示

FCOS基础01
学习目标:对Anchor free的检测算法流程,优势等有大致了解

FCOS: Fully Convolutional One-Stage Object Detection
 锚框缺点
• 繁杂的超参调节: 尺寸、长宽比、数量
• 对极端变形物体适应性差
• 正负样本失衡
• 锚框相关计算占用较多时间
 FCOS优势:
• 节省空间:避免了复杂的IOU和匹配计算步骤,减小训
练内存占用空间
• 可拓展性:其他的视觉任务:关键点检测、3D等
anchor Anchor-free
FCOS: Fully Convolutional One-Stage Object Detection
自动驾驶之心

FCOS: 网络架构
ResNet
C3, C4, C5
FPN
P3, P4, P5,
P6,P7
Head
共享卷积层+3 heads
Network architecture
FCOS: Fully Convolutional One-Stage Object Detection
自动驾驶之心

FCOS: Head
 输入:P3, P4, P5, P6, P7
 构成:
• 共享4层卷积(k=3, p=1, s=1) :特征
图尺寸不变, out_channels = 256
• 输出:
• Classification: [bs, c, h, w]
• Center-ness: [bs, 1, h, w]
• Regression: [bs, 4, h, w]
Network architecture
FCOS: Fully Convolutional One-Stage Object Detection
自动驾驶之心

FCOS: 后处理
Center-ness
 作用:
• 相应的分类分数相乘,计算最终得分,抑制低质量的预测边界框
• Points该位置到中心点的距离
 构成:Center-ness: [bs, 1, h, w]
 真值:
Regression
 构成:
• Regression: [bs, 4, h, w]
 BBox Encoder & Decoder:平衡分类和回归 loss
• Encoder: 编码regression用于监督
• Decoder: 解码regression用于最终2D BBox生成
自动驾驶之心
[1] OpenMMLab: https://zhuanlan.zhihu.com/p/337375549
FasterRCNN与FCOS编解码对比
Train pipeline [1] Test pipeline [1]
FCOS回归值

FCOS: 后处理 Anchor-based
 AnchorGenerator
• 多个level的anchor生成
 Bbox Assigner
• 投影到原图计算IOU
• 分配anchor到GT(max IOU)
 Bbox Sampler(非必须)
• 正负样本不平衡进行采样
 Encoder
 Loss
Anchor-free
 Points generator:多个level的anchor points生成
 Bbox(Points) Assigner
• Points投影回原图(stride)
• Bbox(points) Assigner:
1. Center sampling(没有考虑 FPN stride )
2. regress_ranges(根据stride限制回归范围)
3. Min area原则
 Encoder
 Loss
Center sampling
Point regression
Train pipeline [1]
[1]https://zhuanlan.zhihu.com/p/337375549

FCOS: Test
 BBox decoder:
 PostProcess:
• 判断pre_nms_thresh,限制pre_nms_top_n
• box_cls * centerness得综合得分
• 剔除outside bboxes & small bboxes
• NMS
自动驾驶之心
[1]https://zhuanlan.zhihu.com/p/337375549
Test pipeline [1]

SAF-FCOS简介02
学习目标:在FCOS的基础上,了解SAF-FCOS融合雷达信息的检测范式

自动驾驶之心
SAF-FCOS简介
 融合层级:特征融合
 主要工作
• Anchor-free
• 雷达特征图像生成方法:将雷达点转换为雷达RGB图像
• 多尺度空间注意融合(SAF)
SAF-FCOS FCOS
项目代码地址:https://github.com/nacayu/SAF-FCOS.git

网络架构03
学习目标:对比FCOS结构,SAF-FCOS主要的改进

自动驾驶之心
SAF-FCOS: 网络结构:总览
Radar branch
Image branch
FCOS Head
Fusion branch
项目代码地址:https://github.com/nacayu/SAF-FCOS.git

自动驾驶之心
SAF-FCOS: 网络结构:Radar branch
SPF: 提供多尺度雷达空间注意力矩阵
Radar Image
Maxpooling
Conv2d add
R-Stem
x3
Conv2d Conv2d Conv2d
Conv2d
SPF
Cat+sum+div
R-Block1[H, W, 3]
[H, W, 3]
[1, H1, W1]

[1, H1, W1]
V-Stem:
[64, H1, W1]
自动驾驶之心
SAF-FCOS: 网络结构:Image branch & Fusion branch
 V-Block1: ResNet50的stage1
 Block2, 3, 4: ResNet50的stage2, 3, 4
特征融合
1. V-Block1输出逐层乘(add, concate...)SPF输出[1, H1, W1]得到融合特征
2. Block2, 3, 4对特征逐层融合
3. 输出Block2, 3, 4融合后的特征
4. V-Block1 & V-Stem冻结
V-Block1:
[256, H1, W1]

SAF-FCOS: Head
 FPN + Detection Head和FCOS保持一致
 类别:1类:obstacle (bicycle, car, motorcycle, bus, train, truck)
 真值生成:FCOS生成2D  BBoxes
FPN+Detection Head
3D投影2D框

数据处理04
学习目标:SAF-FCOS如何将3D世界雷达点云生成雷达图像

自动驾驶之心
SAF-FCOS: 数据预处理
数据处理步骤
1. 点云投影(点云像素坐标)
2. 点云像素值渲染(depth, vx, vy) -> (R,G,B)
3. 半径区域生成(R pixels)
点云图像生成流程
(depth, vx, vy) -> (R,G,B)
点云渲染重叠与非重叠 最终图像(1600 x 900 x 3)

实验分析05
学习目标:SAF-FCOS的提升、提升主要的关键模块

SAF-FCOS: 实验分析
Baseline对比
Radar points渲染半径
SPF融合方式对比

环境配置06
项目代码地址:https://github.com/nacayu/SAF-FCOS.git

SAF-FCOS: 环境配置
自动驾驶之心
环境配置
安装步骤

代码详解07

SAF-FCOS: 数据生成部分
1. 数据集下载
6. 最终文件结构
3. 生成雷达图像
2. 解压文件
4. 生成雷达图像均值、方差
5. 生成真值(非nuscenes数据集真值)

SAF-FCOS: Train
自动驾驶之心
详情见代码README文件与视频讲解
训练代码

SAF-FCOS: Test
自动驾驶之心
详情见代码README文件与视频讲解
下载预训练checkpoints
测试代码

效果展示08

SAF-FCOS: 结果展示
自动驾驶之心

<!-- course-full-migration:autodrive:毫米波雷达和视觉融合感知全栈教程-深度学习+传统方式-2380392e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230605-毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式） · 课程第五章节实战

3D特征融合算法实战:FUTR3D
项目代码地址:https://github.com/nacayu/FUTR3D

主要内容
1 3D RV融合检测回顾
2 BEV 3D检测方法简介
3 SPARSE & DENSE BEV融合对比
4 FUTR3D
5 代码详解
6 效果展示

3D RV融合检测回顾01
学习目标:贯通前后,了解3D RV融合检测的发展趋势

3D RV融合检测回顾:Perspective View
自动驾驶之心
CenterFusion
RADIANT
1. CenterFusion:  CenterFusion: Center-based Radar and Camera Fusion for 3D Object Detection
2. RADIANT: Radar-Image Association Network for 3D Object Detection
 Baseline:CenterNet
 融合级别:特征级融合
 关联方式:Frustum association
 融合方式:Concate
 Baseline:FCOS3D
 融合级别:特征级融合(中间特征+深度)
 关联方式:像素匹配
 融合方式:Concate

3D RV融合检测回顾:BEV动机
自动驾驶之心1. CenterFusion:  CenterFusion: Center-based Radar and Camera Fusion for 3D Object Detection
2. RADIANT: Radar-Image Association Network for 3D Object Detection
PV(Perspective View) 检测不足, 为什么做BEV?
 视角复杂: 需要每个Camera分别独立处理,目标空间关系不清晰
 多任务: 适用PV平面的其他任务,无法通用于occupancy等任务,扩展性不强
 下游任务:结果需要经过系列复杂坐标系变换到BEV下
 尺度一致性:相机检测会出现近大远小的情况,不同距离目标尺寸差异较大
 视野重叠区域:对横跨多个视图的目标检测效果较差
Pseudo LiDAR
PV To BEV
FCOS3D[2]

3D RV融合检测回顾:PV - BEV
自动驾驶之心
CenterFusion
RADIANT
CRAFT RCBEV
1. CenterFusion:  CenterFusion: Center-based Radar and Camera Fusion for 3D Object Detection
2. RADIANT: Radar-Image Association Network for 3D Object Detection
3. CRAFT: CRAFT: Camera-Radar 3D Object Detection with Spatio-Contextual Fusion Transformer
4. RCBEV: Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection

3D RV融合检测回顾:发展脉络
自动驾驶之心
1. CenterFusion:  CenterFusion: Center-based Radar and Camera Fusion for 3D Object Detection
2. RADIANT: Radar-Image Association Network for 3D Object Detection
3. CRAFT: CRAFT: Camera-Radar 3D Object Detection with Spatio-Contextual Fusion Transformer
4. RCBEV: Bridging the View Disparity of Radar and Camera Features for Multi-modal Fusion 3D Object Detection
5. CRN: Camera Radar Net for Accurate, Robust, Efficient 3D Perception
CenterFusion(开源) RADIANT RCBEV CRAFT CRNFUTR3D(开源)

BEV 3D检测方法简介02
学习目标:熟悉主流BEV下视觉检测方法,为BEV下融合打下基础

BEV 3D检测方法简介
自动驾驶之心
 Vision-Centric BEV Perception: A Survey
BEV检测方法分类
PV To BEV
• DETR3D\ORA3D
• PETR\PETRv2
• PolarDETR
• BEVFormer
• Ego3RT
• PolarFormer

BEV 3D检测方法简介
自动驾驶之心
PV To BEV
BEVFormer
DETR3D
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

BEV 3D检测方法简介:DETR3D
自动驾驶之心
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
DETR3D网络架构
 动机:以稀疏的向量构建与表示3D空间
 优点:稀疏表示更加节省空间,效率更高
 关键点:
• 3D object queries作为一种leanable ”anchor”负责目标检测

自动驾驶之心
DETR3D网络架构
DETR3D:结构
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
图像特征提取:Backbone + FPN
 输入:环视图像(N = 6)
 步骤:
• ResNet提取图像2D图像特征
• FPN输出提取多尺度特征
 输出:
• 环视相机多尺度特征(B, N, M, C, H, W)

自动驾驶之心
DETR3D:结构
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
Iterative bounding box estimates
Iterative bounding box estimates
 输入:可学习的稀疏queries(B, N, C)
 步骤:
• Self-attention 建模queries间全局特征交互
• Cross attention: 采样图像特征
1. 2D-to-3D feature transformation
2. 构建queries表示的稀疏BEV特征
• queries用于预测目标属性
• 进入下一个layer重复上述步骤
 构成:
• Initial queries
• Self-attention module
• Cross-attention module
• Prediction module
 输出:
• Iterative bounding boxes

自动驾驶之心
DETR3D:结构
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
2D到3D特征转换模块
2D-to-3D feature transformation
 输入:可学习的稀疏queries(B, N, C)
 步骤:
• 预测object queries对应的3D reference points
• 经转移矩阵投影到相机的像素空间(x, y, z) -> (u, v)
• 双线性采样投影点特征
 输出:
• 得到融合图像特征后的object queries(B, N, C)

自动驾驶之心
DETR预测流程
DETR3D:set-to-set loss
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries
 官方解读:https://zhuanlan.zhihu.com/p/499795161(推荐)
 匈牙利匹配与二分图
DETR3D: Set-to-Set Loss 二分图匹配
Set-to-Set Loss
 输入:多个layer预测结果preds:
 步骤:
• Decoder: MLP对queries映射得到类别、属性预测值
• 正负样本匹配:匈牙利匹配
• Focal loss, L1 Loss
 Loss:
 输出:
• 多层、多queries预测损失

自动驾驶之心
DETR3D:实验分析与性能对比
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

自动驾驶之心
DETR3D:实验分析与性能对比
 DETR3D: 3D Object Detection from Multi-view Images via 3D-to-2D Queries

自动驾驶之心
 BEVFormer: a Cutting-edge Baseline for Camera-based Detection
 https://github.com/fundamentalvision/BEVFormer
 https://zhuanlan.zhihu.com/p/543335939
 https://zhuanlan.zhihu.com/p/538490215
BEVFormer网络架构
BEV 3D检测方法简介:BEVFormer
BEVFormer检测流程
 动机:构建稠密BEV表征,加入时序特征
 优点:提高召回率,可扩展多个下游任务(分割\检测)
 关键点:
• 查询预先分配
• 复杂度由BEV空间的空间分辨率决定(grid size)

SPARSE & DENSE BEV融合对比03
学习目标:对比Sparse BEV和Dense BEV两种表示下融合方法的异同

Sparse & Dense BEV融合对比
自动驾驶之心
Sparse query based Radar Vision Fusion
 优势:
1. Radar点云稀疏
2. 表示3D空间效率更高(DETR3D queries num ablation)
3. 更易与sparse radar points融合
 劣势:
1. 时序融合较为复杂
2. 召回率相较低
Sparse query based Radar Vision Fusion
 Dense queries融合:
1. BEV grid feature 通道融合(Radar occupancy)
 Sparse queries融合:
1. Query-based(Radar points feature)
2. Proposal-based(Radar points feature)

FUTR3D04
学习目标:了解FUTR3D如何改进DETR3D用于RV融合

FUTR3D:简介
自动驾驶之心
 核心动机:
1. 端到端的统一传感器融合方案
2. 更加灵活地(模态无关)地融合多传感器信息
 核心:使用sparse queries融合多种模态形式完成对齐
 主要结构:
1. Camera, lidar, radar Backbone
2. Modality-Agnostic Feature Sampler
3. Transformer decoder
 FUTR3D: A Unified Sensor Fusion Framework for 3D Detection
FUTR3D网络架构

FUTR3D:网络架构
Image backbone
Lidar backbone
Radar backbone
 相机特征提取:
• 输入:环视图像(N = 6)
• 结构:ResNet + FPN
• 输出:环视图像多尺度特征(N=6, m=4)
 激光雷达特征提取:
• 输入:雷达点云(N points)
• 结构:VoxelNet + FPN
• 输出:多尺度voxel features
 雷达特征提取:
• 输入:融合多传感器信息
• 结构:多层MLP
• 输出:多层points features

FUTR3D:网络架构
多模态特征采样
加入Position embedding特征融合

FUTR3D:网络架构
x N
位置修正
 预测: x, y, z , w, h, l , sinθ, cosθ , v , (class)
Iterative 3D Box Refinement

FUTR3D:实验分析
自动驾驶之心

代码详解05
学习目标:通过train,test在代码层面了解FUTR3D融合深层细节

代码详解: MMdetection3D系列入门
自动驾驶之心
项目代码地址:https://github.com/nacayu/FUTR3D
• MMDet实例讲解:
1. 轻松掌握 MMDetection 中常用算法(一):RetinaNet 及配置详解
• OpenMMlab组件详解:
1. MMCV 核心组件分析(一):整体概述
2. MMCV 核心组件分析(四): Config
3. MMCV 核心组件分析(五): Registry
4. MMCV 核心组件分析(六): Hook
5. MMCV 核心组件分析(七): Runner
• MMdetection3D介绍:
1. MMDetection3D 整体框架介绍
2. 核心组件分析之坐标系和 Box
3. 可视化

FUTR3D: 环境配置
自动驾驶之心
项目代码地址:https://github.com/nacayu/FUTR3D
环境配置
环境安装

FUTR3D: Data generation
自动驾驶之心
项目代码地址:https://github.com/nacayu/FUTR3D
创建.pkl文件(pkl方便索引数据)
数据集结构(生成pkl后)
数据生成过程

FUTR3D : Train
自动驾驶之心
项目代码地址:https://github.com/nacayu/FUTR3D
Small or large model(见readme文件)

FUTR3D : Test
自动驾驶之心
项目代码地址:https://github.com/nacayu/FUTR3D
详见readme与视频

效果展示06

效果展示
自动驾驶之心
项目代码地址:https://github.com/nacayu/FUTR3D
可视化功能(待开放)

## 推荐学习资源

- [多模态融合综述](https://arxiv.org/abs/2302.13831)
- [DenseFusion 论文（RGB-D 融合）](https://arxiv.org/abs/1901.08043)
- [Perceiver: 通用多模态架构](https://arxiv.org/abs/2103.03206)

## 关联技能点

→ `proprio-fusion`、`ad-geo`、`slam`、`cv-det`、`lerobot`、`omni`

