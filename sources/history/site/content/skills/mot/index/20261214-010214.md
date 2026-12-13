+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多目标跟踪"
skill_id = "mot"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 7
description = "多目标跟踪：检测驱动跟踪范式、数据关联（匈牙利/JPDA）、卡尔曼滤波轨迹预测、ReID 关联、ByteTrack 与 DeepSORT，含流程、对比表、代码与面试追问链。"
math = true
+++

# 多目标跟踪

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`mot`

## 技能概述

多目标跟踪（MOT）要在视频序列中保持每个目标的身份连续：把每帧的检测框与已有轨迹正确关联，处理遮挡、交叉、进出画面。主流是**检测后跟踪（Tracking-by-Detection）**：先用检测器找出每帧目标，再用数据关联把检测分配给轨迹。核心三件事：运动预测（轨迹下一步在哪）、外观特征（ReID）、关联策略（谁配谁）。

```mermaid
flowchart TD
    A[当前帧检测框] --> B[运动预测<br/>卡尔曼滤波预测轨迹位置]
    B --> C[相似度矩阵<br/>运动距离 + ReID 外观]
    C --> D[数据关联<br/>匈牙利/JPDA]
    D --> E[匹配成功 → 更新轨迹]
    D --> F[未匹配检测 → 新建轨迹]
    D --> G[未匹配轨迹 → 暂存/删除]
    E & F & G --> H[输出带 ID 的轨迹]
```

## 数据关联

- **匈牙利算法**：求代价矩阵的最小代价二分匹配，一对一分配（DeepSORT 用它）。
- **JPDA（联合概率数据关联）**：计算每个检测属于每条轨迹的概率，加权更新，适合密集场景。
- **代价矩阵**：结合运动相似度（预测框与检测框的 IoU/马氏距离）+ 外观相似度（ReID 特征余弦距离）。

## 卡尔曼滤波与 ReID

- **运动模型**：恒定速度模型，状态含位置/速度；卡尔曼滤波预测下一帧位置、用观测更新（详见 `ad-filter`）。
- **ReID**：用外观特征区分外观相似的目标，在遮挡后重新识别是关键；DeepSORT 用 CNN 提取 128 维特征做级联匹配。
- **ByteTrack**：关键洞察——低置信度检测也含正确目标（遮挡时），用两次关联（高置信度先匹配，低置信度再补匹配）显著提升效果，无需 ReID 也能很强。

## 方法对比

| 方法 | 关联依据 | 特点 |
|---|---|---|
| SORT | IoU + 卡尔曼 | 快，无外观，遮挡差 |
| DeepSORT | 运动 + ReID + 级联匹配 | 遮挡鲁棒，较重 |
| ByteTrack | 高低置信度两次关联 | 简单高效，SOTA 常用基线 |
| JPDA/概率 | 联合概率 | 密集场景理论完备 |

## 代码：匈牙利关联骨架

```python
from scipy.optimize import linear_sum_assignment
import numpy as np

def associate(dets, tracks, cost_matrix):
    """cost_matrix[i][j]: 第 i 条轨迹与第 j 个检测的代价"""
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches, unmatched_tracks, unmatched_dets = [], [], []
    for t, d in zip(row_ind, col_ind):
        if cost_matrix[t, d] < GATE_THRESHOLD:
            matches.append((t, d))
        else:
            unmatched_tracks.append(t); unmatched_dets.append(d)
    return matches, unmatched_tracks, unmatched_dets

# 代价 = 运动距离 + λ * 外观距离
cost = motion_dist + 0.5 * appearance_dist
```

## 面试追问链

- **Q：MOT 的主要难点？** → 遮挡导致检测丢失、目标交叉时的 ID 切换（IDSW）、密集场景关联歧义、进出画面管理。
- **Q：匈牙利算法在 MOT 里做什么？** → 把"轨迹-检测"的关联看成二分图最小代价匹配，一次性得到最优的一对一分配。
- **Q：为什么需要 ReID？** → 运动预测在遮挡/交叉时会失效，外观特征能在目标重现时正确恢复身份。
- **Q：ByteTrack 为什么有效？** → 低置信度检测常是遮挡目标，丢弃它们会造成轨迹断裂；分两次关联能有效捡回这些目标。
- **Q：卡尔曼滤波在跟踪里的作用？** → 用运动模型预测轨迹下一帧位置，提供运动相似度并平滑轨迹，减少抖动。

<!-- course-full-migration:autodrive:多传感器融合跟踪全栈教程-4cdb3936 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230810-多传感器融合跟踪全栈教程 · 第1节-自动驾驶中的融合跟踪

第一节 自动驾驶中的融合跟踪
主  讲:Edison
公众号:自动驾驶之心
基于多传感器后融合的目标跟踪

主要内容
1 自动驾驶中的感知任务
2 多传感器融合的主要方法
3 多传感器后融合跟踪的基本流程
4 多目标跟踪的数据集与性能指标

自动驾驶中的感知任务01

自动驾驶中的感知任务
自动驾驶之心
目标检测与跟踪 语义分割 场景理解

自动驾驶中的感知任务
自动驾驶之心
◼ 用于自动驾驶感知的传感器
◼ 激光雷达 ◼ 毫米波雷达◼ 摄像头

自动驾驶中的感知任务
自动驾驶之心
◼ 摄像头
◼ 优势
◼ 被动式检测
◼ 功率低,价格低
◼ 分类、识别的准确率高
◼ 高分辨率
◼ AI技术成熟
◼ 劣势
◼ 依赖光照和可见性
◼ 受阴影和反射影响
◼ 镜头容易变脏
◼ (单目)无深度信息

自动驾驶中的感知任务
自动驾驶之心
◼ 激光雷达
◼ 优势
◼ 天然的3D信息
◼ 不受光照条件影响
◼ 测量精度很高
◼ 可以达到较高分辨率
◼ AI技术较为成熟
◼ 劣势
◼ 价格昂贵
◼ 没有外观纹理信息
◼ 在雨雪雾天气下性能较差
◼ 机械式旋转部件

自动驾驶中的感知任务
自动驾驶之心
◼ 毫米波雷达
◼ 优势
◼ 直接测量位置和速度
◼ 价格较低
◼ 不受光照条件影响
◼ 不受恶劣天气影响
◼ 工作状态稳定,技术相对成熟
◼ 劣势
◼ 测量结果带有较大的噪声
◼ 对目标分类的能力很差
◼ 观测分辨率较低
◼ 小目标检测能力较差
◼ AI技术研究刚起步

自动驾驶中的感知任务
多传感器融合感知
冗余
互补
协同

自动驾驶中的感知任务
自动驾驶之心
自动驾驶
感知模块
交通参与者1
交通参与者2
交通参与者3
交通参与者N
·
·
·
·
·
·
位置、
速度、
加速度、
朝向、
尺寸、
类别等
摄像头图像
激光雷达点云
毫米波雷达点云

自动驾驶中的感知任务
自动驾驶之心
自动驾驶
感知模块
所
有
传
感
器
的
原
始
数
据
所
有
交
通
参
与
者
的
状
态
轨
迹

多传感器融合的主要方法02

多传感器融合的主要方法
自动驾驶之心
端到端检测与跟踪所
有
传
感
器
的
原
始
数
据
所
有
交
通
参
与
者
的
状
态
轨
迹
目标检测 目标跟踪

多传感器融合方法 - 端到端检测与跟踪
自动驾驶之心
Koh J, Kim J, Yoo J H, et al. Joint 3d object detection and tracking using spatio-temporal representation of camera image
and lidar point clouds[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2022, 36(1): 1210-1218.
◼ 输入:原始数据
◼ 输出:跟踪轨迹
◼ 无显式的数据关联和状态预测更新操作

多传感器融合方法 – 先检测再跟踪
自动驾驶之心
传
感
器
原
始
数
据
目
标
的
状
态
轨
迹
目标检测 目标跟踪
所有传感器数据拿到一
起只做一次目标检测
每种传感器数据各自做
一次目标检测
前融合 后融合
多传感器融合 多传感器融合

多传感器融合方法 – 先检测再跟踪
自动驾驶之心
Fusion
前融合
Fusion
后融合
Camera Data
Camera Feature
Camera Object
Lidar Data
Lidar Feature
Lidar Object
Radar Data
Radar Feature
Radar Object

多传感器融合方法 – 先检测再跟踪
自动驾驶之心
◼ 分类方式、名称不尽相同
◼ 万变不离其宗
Huang K ,  Shi B ,  Li X , et al. Multi-modal Sensor Fusion for Auto Driving Perception: A Survey[J]. arXiv e-prints, 2022.

多传感器融合方法 – 前融合对比后融合
自动驾驶之心
前融合 后融合
优势
1. 保留了丰富的传感器原始信息,理论
上可以达到更高的检测精度;
2. 端到端网络实现,只要训练数据足够,
理论上泛化性很强;
1. 流程、理论、算法、工程化较成熟;
2. 可解释性强,易于调试优化,可快速
解决问题;
3. 容易在不同传感器方案中迁移;
劣势
1. 主要通过深度学习网络实现,可解释
性差;
2. 技术尚未完全成熟;
3. 解决问题周期较长;
1. 主要依赖基于规则的逻辑;
2. 各类传感器目标损失了丰富原始信息,
检测精度可能受影响;

多传感器后融合跟踪的基本流程03

自动驾驶之心
多传感器后融合跟踪的基本流程
Camera Image
Lidar Points
Cloud
Radar Points
Cloud
Detection
Algorithm
Camera
Objects
Tracking
Algorithm
Camera
Tracks
Detection
Algorithm
Lidar
Objects
Tracking
Algorithm Lidar Tracks
Detection
Algorithm
Radar
Objects
Tracking
Algorithm
Radar
Tracks
Tracking
And
Fusion
Optional
Final
Tracks

自动驾驶之心
多传感器后融合跟踪的基本流程
Time tk Time tk+1
Nk Tracks
at tk
Mk Measurements
at tk
Data
Association
Associated
Tracks
Associated
Measurements
Update
Track States
Updated
Tracks
States
Prediction
Unassociated
Measurements
Nk+1 Tracks
at tk+1
Mk+1 Measurements
at tk+1
Data
Association
......
New
Tracks

自动驾驶之心
多传感器后融合跟踪的基本流程
◼ 核心工作一:状态估计
• 在每个给定时刻,给出对于目标真实状态的最优估计。
• 如何定义最优?如何达到最优?
◼ 核心工作二:数据关联
• 在每个给定时刻,确定跟踪目标与传感器观测之间的最优的对应关系。
• 如何定义最优的对应关系?如何高效地完成这种最优关联?
◼ 核心工作三:轨迹管理
◼ 当真实交通参与者进入感知范围时,为其创建跟踪唯一轨迹,当其离开感知范围时删除这条唯一轨迹。
◼ 如何确定是否要建立轨迹?如何决定是否删除一条轨迹?

多目标跟踪的数据集与性能指标04

自动驾驶之心
多目标跟踪的数据集与性能指标
◼ KITTI(Karlsruhe Institute of Technology and Toyota Technological Institute)
◼ 2011年由德国卡尔斯鲁厄理工学院和丰田美国技术研究院联合创办
◼ 移动机器人和自动驾驶领域最常用的数据集之一
◼ 包含市区、乡村和高速公路等场景采集的真实图像数据
◼ 传感器包括彩色(双目)相机,激光雷达,GPS及惯导系统等
◼ KITTI:Tracking Benchmark
◼ 包括21个训练场景/视频/序列和29个测试场景/视频/序列
◼ Object Tracking Evaluation (2D bounding-boxes)
◼ Multi-Object Tracking and Segmentation (MOTS) Evaluation
◼ Segmenting and Tracking Every Pixel (STEP) Evaluation
https://www.cvlibs.net/datasets/kitti/eval_tracking_overview.php

自动驾驶之心
多目标跟踪的数据集与性能指标
◼ nuScenes Dataset
◼ 2019年由Motional团队(前nuTonomy公司)公布的超大规模自动驾驶公共数据集
◼ 包括在波士顿和新加坡采集的1000个驾驶场景、140万帧图像和39万帧激光雷达点云数据
◼ 标注了23个物体类别和140万个三维检测框
◼ 传感器包括1个激光雷达,5个毫米波雷达,6个摄像头,GPS及IMU
◼ Tracking Task
◼ 3D Multi Object Online Tracking with inputs of camera, lidar and radar.
sample_result {
"sample_token":   <str>         -- Foreign key. Identifies the sample/keyframe for which objects are detected.
"translation":    <float> [3]   -- Estimated bounding box location in meters in the global frame: center_x, center_y, center_z.
"size":           <float> [3]   -- Estimated bounding box size in meters: width, length, height.
"rotation":       <float> [4]   -- Estimated bounding box orientation as quaternion in the global frame: w, x, y, z.
"velocity":       <float> [2]   -- Estimated bounding box velocity in m/s in the global frame: vx, vy.
"tracking_id":    <str>         -- Unique object id that is used to identify an object track across samples.
"tracking_name":  <str>         -- The predicted class for this sample_result, e.g. car, pedestrian.
Note that the tracking_name cannot change throughout a track.
"tracking_score": <float>       -- Object prediction score between 0 and 1 for the class identified by tracking_name.
We average over frame level scores to compute the track level score.
The score is used to determine positive and negative tracks via thresholding.
}
https://www.nuscenes.org/tracking?externalData=all&mapData=all&modalities=Any

自动驾驶之心
多目标跟踪的数据集与性能指标
◼ Waymo Open Dataset, WOD
◼ 2020年由Google旗下无人驾驶公司Waymo发布的自动驾驶公开数据集
◼ 使用的传感器包括:1个中距Lidar、4个短距Lidar、5个Camera
◼ 主要包括Perception Dataset和Motion Dataset两部分
◼ 主要从凤凰城、旧金山、西雅图、山景城、底特律和洛杉矶采集数据
◼ Perception Dataset
◼ 1,950 segments of 20s each, collected at 10Hz (390,000 frames)
◼ Labels for 4 object classes - Vehicles, Pedestrians, Cyclists, Signs
◼ 12.6M 3D bounding box labels with tracking IDs on lidar data
◼ 11.8M 2D bounding box labels with tracking IDs on camera data
◼ Association of 2D and 3D bounding boxes
https://waymo.com/open/data/perception/

自动驾驶之心
多目标跟踪的数据集与性能指标
◼ MOT Challenge: The Multiple Object Tracking Benchmark
◼ 计算机视觉领域多目标跟踪方向比较有影响力的比赛;
◼ 侧重于视频序列中的行人跟踪;
◼ 包括MOT15、 MOT16、 MOT17、 MOT20、TAO等数据集;
https://motchallenge.net/

https://motchallenge.net/results/MOT20/
多目标跟踪的数据集与性能指标
◼ 多目标跟踪的性能指标
Multiple Object Tracking Precision (MOTP): The total error in estimated position for matched
object-hypothesis pairs over all frames, averaged by the total number of matches made.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
29

<!-- course-full-migration:autodrive:多传感器融合跟踪全栈教程-cd5e1ac7 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230810-多传感器融合跟踪全栈教程 · 第2节-目标跟踪中的状态估计

第二节 目标跟踪中的状态估计
主  讲:Edison
公众号:自动驾驶之心
基于多传感器后融合的目标跟踪

目标跟踪中的状态估计
自动驾驶之心
◼ 目标的状态(States)
◼ 狭义:一组完整描述它随时间运动的物理量(位置、速度、加速度等)。
◼ 广义:一组完整描述它的固有和动态特性的物理量(运动、轮廓、类别等)。
◼ 往往是抽象的和数学意义上的,一般无法直接测量。
◼ 是我们真正想要知道的对象。
◼ 传感器的观测/测量(Measurements/Observations)
◼ 传感器以主动或被动的方式获取的环境信息(直尺读数、相机曝光、天线收到的回波信号)。
◼ 是目标状态在真实世界下的一种反映,y = f(x|θ)。
◼ 观测过程会附加各种噪声和偏差。
◼ 是我们可以直接获取到的。

目标跟踪中的状态估计
自动驾驶之心
◼ 状态估计
◼ 根据目标的先验模型和观测序列,对目标的状态进行估计。
◼ 从观测估计状态
◼ 观测直尺的读数,估计桌子的长度。
◼ 观测太阳的方位,估计船在大海中的位置。
◼ 观测雷达接收到的回波信号,估计反射体距离雷达的距离。
◼ 观测GNSS接收机与位置之间的距离,估计接收机的位置。
◼ 什么是一个好的估计?
◼ 估计值与真实状态之间的误差最小;
◼ 如何定义这种估计误差?

主要内容
1 概率论基础
2 状态估计问题建模
3 线性高斯系统状态估计
4 非线性非高斯系统状态估计
5 常见的运动与观测模型
6 作业与实践

概率论基础01

概率论基础
自动驾驶之心
◼ 随机变量
◼ 随机现象/试验/事件中各种结果的实值单值函数,本质上是从事件到实值的映射。
◼ 离散随机变量:取值是有限的或者可数的,例如骰子的点数,自车周围的行人数量。
◼ 连续随机变量:取值由全部实数或部分区间组成,例如自车的海拔高度,前车到自车的距离。
◼ 概率密度函数
◼ 概率:描述随机事件发生的可能性大小,取值在[0, 1]。
◼ 概率密度函数p(x),描述连续随机变量在某个确定取值点附近的可能性。
◼ 随机变量落在某个区间上的概率等于概率密度函数在这个区间上的积分。
◼ 全概率公理:概率密度函数在随机变量的全部取值范围上的积分恒等于1。

概率论基础
自动驾驶之心
◼ 联合概率密度函数
◼ 联合概率,描述多个随机事件同时分别发生/多个随机变量同时各自取某个值的可能性。
◼ 联合概率密度函数p(x, y),描述多个随机变量同时各自取某个值附近的可能性。
◼ 条件概率密度函数
◼ 条件概率,描述在事件B已经发生的情况下事件A发生的可能性。
◼ 条件概率密度函数p x y ,描述给定连续随机变量y取某个值附近时,随机变量x取某个值附
近的可能性。
◼ 联合概率密度函数和条件概率密度函数满足全概率公理
◼ ׭ p x, y = 1
◼ ׬ p x y dx = 1 , ∀y

概率论基础
自动驾驶之心
◼ 贝叶斯公式
◼ p x, y = p x y p y = p y x p(x)
◼ p x|y =
p(y|x)p(x)
p(y)
◼ 贝叶斯推断
◼ 先验概率,基于以往经验知识,在获得观测之前,对随机变量概率分布的估计。
◼ 后验概率,得到了相应于当前状态的观测,由此修正或推断出的概率分布估计。
◼ p y = p y ׬ p x y dx = ׬ p x y p y dx = ׬ p(x, y)dx = ׬ p y x p x dx
◼ p x|y =
p(y|x)p(x)
p(y) =
p(y|x)p(x)
׬ p(y|x)p x dx
◼ 基于状态的先验概率密度函数p(x)和传感器的观测模型p(y|x),就可以推断出状态的后验概
率密度函数p(x|y)。

概率论基础
自动驾驶之心
◼ 连续随机变量/概率分布的矩
◼ 期望(Expectation)算子:E[∙],E f x = ׬ f x p(x)dx
◼ 随机变量X的N阶矩:E xN = ׬ xNp(x)dx
◼ 零阶矩恒为1: E x0 = ׬ x0p(x)dx = 1
◼ 一阶矩,一般称为期望或均值, E x = ׬ xp(x)dx
◼ N阶中心矩: E (x − E[x])N = ׬(x − E[x])Np(x)dx
◼ 二阶中心矩,一般称为协方差矩阵,E (x − E[x])(x − E[x])T = ׬(x − E[x])(x − E[x])Tp(x)dx
◼ 当x为标量时,二阶中心矩也为标量,称作方差,E (x − E[x])2 = σx2
◼ 离散随机变量/概率分布
◼ 将上述积分替换为求和即可。
◼ 期望/均值: E x = σi xiP(xi)
◼ 协方差矩阵: E (x − E[x])(x − E[x])T = σi(xi − E[xi])(xi − E[xi])TP(xi)

概率论基础
自动驾驶之心
◼ 样本均值和样本方差
◼ 假设有随机变量x及其概率密度函数p(x)
◼ 从概率密度函数上进行采样/观测,得到N个样本。
◼ 通过这N个样本可以去估计随机变量的均值和(协)方差,称为样本均值和样本(协)方差
◼ 样本均值:μmeas = σi=1 N xi,meas
◼ 样本(协)方差:Σmeas =
1
N−1 σi=1 N (xi,meas − μmeas)(xi,meas − μmeas)T
◼ 上述归一化系数N − 1称为贝塞尔修正,这是为了修正由样本均值引入的自由度的损失。
◼ 无偏估计
◼ 估计量本身是一个随机变量,服从一定的概率分布。
◼ 估计量的均值/期望等于估计对象的真值,E ෝx = x
◼ 估计误差的均值/期望为零, E ෝx − x = 0
◼ 样本均值和样本方差是无偏估计。

概率论基础
自动驾驶之心
◼ 统计独立性
◼ 如果随机变量x与随机变量y的联合概率密度函数满足:p x, y = p(x)p(y),则称这两个
随机变量是统计独立的。
◼ 相关性
◼ 如果随机变量x与随机变量y的期望运算满足:E xyT = E x E y T,则称这两个随机变量
是不相关的。
◼ 联系与区别
◼ 如果两个随机变量是统计独立的,那它们一定不相关。
◼ 如果两个随机变量不相关,它们不一定统计独立。
◼ 对于高斯概率密度函数来说,不相关意味着独立。
考虑单位圆内某点的横坐标x和纵坐标y,
它们分别服从均匀分布。可以证明
它们互不相关,但是并非统计独立。

概率论基础
自动驾驶之心
◼ 高斯分布
◼ N维高斯分布的概率密度函数为:p x μ, Σ = 1
(2π)NdetΣ exp(− 1 2 (x − μ)TΣ−1(x − μ))
◼ μ ∈ RN为均值, Σ ∈ RN×N为协方差矩阵。
◼ 随机变量x服从高斯分布,可简写为:x ~ N(μ, Σ)
◼ 一维情况下,p x μ, σ2 = 1 2πσ2 exp(− 1 2 (x−μ)2 σ2 )

概率论基础
自动驾驶之心
◼ 高斯分布的归一化积
◼ 定义:η ςk=1 K exp(− 1 2 (x − μk)TΣk −1 (x − μk))
◼ 可以证明:
◼ η ςk=1 K exp − 1 2 x − μk TΣk −1 x − μk = exp(− 1 2 (x − μ)TΣ−1(x − μ))
◼ 其中, Σ−1 = σk=1 K Σk −1, Σ−1μ = σk=1 K Σk −1μk
◼ η是一个与x无关的归一化常数
◼ 作业1:
◼ 已知p x y1 ~N(y1, σ1 2), p x y2 ~N(y2, σ2 2),求解p x y1, y2 的均值和方差。

概率论基础
自动驾驶之心
◼ 高斯推断
◼ 假设随机变量(x, y)服从多元高斯分布,它们的联合概率密度函数为:p x, y = N( μx μy , Σxx Σxy Σyx Σyy )。
◼ 将联合概率密度函数分解成条件概率乘以边缘概率的形式: p x, y = p x|y p(y)
◼ 可以证明:
◼ p x|y = N(μx + ΣxyΣyy−1 y − μy , Σxx − ΣxyΣyy−1Σyx)
◼ p y = N(μy, Σyy)
◼ 理解:已知状态的先验分布p(x)和某次观测的分布p(y)都是高斯的,可以基于观测去调整对于状态的概
率分布的估计。(协方差矩阵变小了一些,不确定性减少了一些,但不一定更准确。)

概率论基础
自动驾驶之心
◼ 高斯分布经过线性变换
◼ 假设有高斯随机变量 x ∈ RN~ N μx, Σxx
◼ 另外有随机变量 y = g x = Gx + b ∈ RM 是x经过线性变换得到(G和b 为常量)
◼ 可以证明y的均值和方差分别为:
◼ μy = E y = E Gx + b = Gμx + b
◼ Σyy = E y − μy y − μy
T
= GΣxxGT
◼ 上述结论对于单射(M = N)成立,M < N时情况更复杂一些。

概率论基础
自动驾驶之心
◼ 高斯分布经过非线性变换
◼ 假设有高斯随机变量 x~ N μx, Σxx
◼ 另外有随机变量 y = g x + w,其中g ∙ 是非线性变换/映射/函数, w是零均值高斯噪声N(0, R)
◼ 当x确定时,y服从高斯分布(只受高斯噪声干扰):p y x = N(g x , R)
◼ 一般来说,随机变量y不服从高斯分布。
◼ 示例
◼ 考虑一维高斯随机变量 x ~ N 0, σ2 ,p x σ2 = 1 2πσ2 exp(− 1 2 x2 σ2)
◼ 考虑非线性映射:y = g x = exp(x),显然其可逆:x = ln(y)
◼ 同时有:dy = exp x dx,dx =
1
x dy

概率论基础
自动驾驶之心
◼ 高斯分布经过非线性变换 – 线性化
◼ y = g x + w,对非线性变换进行线性化(一阶泰勒展开):
◼ g x ≈ μy + G(x − μx),G = ቚ∂g(x) ∂x x=μx , μy = g(μx)
◼ 当x确定时, y只受高斯白噪声影响:
◼ p y x = N(μy + G x − μx , R)
◼ 线性化后,容易求得y的概率密度函数:y~N μy, Σyy = N(g μx , R + GΣxxGT)
定义矩阵F使得:
配方

状态估计问题建模02

状态估计问题建模
自动驾驶之心
◼ 一维坐标轴上的目标状态估计问题
◼ 假设自车固定不动,自车前方有一个速度变化不大的运动目标。
◼ 自车装有一个雷达,每隔∆t时间发射一次探测信号,经目标表面反射回雷达接收天线。
◼ 该雷达可以测量出第k次回波信号与其对应发射信号的时间差τk,该测量带有一定噪声。
◼ 已知电磁波传播速度c为常数,试估计tk时刻目标到自车的距离与目标运动速度。
◼ 问题建模
◼ 待估计状态: sk, vk
◼ 状态转移过程:sk = sk−1 + vk−1 ∗ ∆t + ws,k ,vk = vk−1 + wv,k
◼ 状态观测过程: τk =
2
c ∗ sk + nk
s
Ego Target

状态估计问题建模
自动驾驶之心
◼ 离散时间线性时变系统
◼ 运动方程:xk = Ak−1xk−1 + wk,k = 1, ⋯ , K
◼ 观测方程:yk = Ckxk + nk,k = 0,1, ⋯ , K
◼ 系统状态:xk ∈ RN
◼ 初始状态:x0 ∈ RN~N(෕x0, ෙP0)
◼ 过程噪声:wk ∈ RN~N(0, Qk)
◼ 测量:yk ∈ RM
◼ 测量噪声:nk ∈ RM~N(0, Rk)
◼ 状态转移矩阵: Ak ∈ RN×N
◼ 观测矩阵: Ck ∈ RM×N
◼ 状态估计问题定义
◼ 在第k个时间点上,基于初始的状态信息෕x0和所有历史观测数据y0:k,以及系统的运动模型和
观测模型,来计算系统的真实状态的估计值ෝxk 。

状态估计问题建模
自动驾驶之心
◼ 重要性质1:线性
◼ 线性性:因变量对自变量的一阶导数为常量
◼ 直观理解:所有系数与状态变量无关
◼ 重要性质2:零均值高斯噪声
◼ 零均值保证了不会引入偏差
◼ 高斯噪声经过线性过程后还是高斯的
◼ 重要性质3:噪声相互独立
◼ E wknk T = E nkwk T = E ෕x0wk T = E ෕x0nk T = 0
◼ 重要性质4:马尔科夫性
◼ 一个随机过程在给定现在状态及所有过去状态的情况下,其未来状态的条件概率分布仅依赖于当前状态;
◼ 或者说,在给定现在状态时,未来状态与过去状态(即该过程的历史路径)是条件独立的。
◼ 运动方程:xk = Ak−1xk−1 + wk,k = 1, ⋯ , K
◼ 观测方程:yk = Ckxk + nk,k = 0,1, ⋯ , K
◼ 系统状态:xk ∈ RN
◼ 初始状态:x0 ∈ RN~N(෕x0, ෙP0)
◼ 过程噪声:wk ∈ RN~N(0, Qk)
◼ 测量:yk ∈ RM
◼ 测量噪声:nk ∈ RM~N(0, Rk)
◼ 状态转移矩阵: Ak ∈ RN×N
◼ 观测矩阵: Ck ∈ RM×N

状态估计问题建模
自动驾驶之心
◼ 一维坐标轴上的目标状态估计问题
◼ 系统状态:xk = [sk, vk]T,测量:yk ∈ RM
◼ 过程噪声:wk~N(0, Qk),测量噪声:nk~N(0, Rk)
◼ 状态转移矩阵: Ak = 1 ∆t 0 1 ,观测矩阵: Ck = [2 c 0]
◼ 运动方程:xk = Ak−1xk−1 + wk,k = 1, ⋯ , K
◼ 观测方程:yk = Ckxk + nk
◼ 该状态估计问题是一个离散时间线性时变高斯系统
s
Ego Target
◼ 运动方程:xk = Ak−1xk−1 + wk,k = 1, ⋯ , K
◼ 观测方程:yk = Ckxk + nk,k = 0,1, ⋯ , K
◼ 系统状态:xk ∈ RN
◼ 初始状态:x0 ∈ RN~N(෕x0, ෙP0)
◼ 过程噪声:wk ∈ RN~N(0, Qk)
◼ 测量:yk ∈ RM
◼ 测量噪声:nk ∈ RM~N(0, Rk)
◼ 状态转移矩阵: Ak ∈ RN×N
◼ 观测矩阵: Ck ∈ RM×N

状态估计问题建模
自动驾驶之心
◼ 一维坐标轴上的目标状态估计问题
◼ 假设自车还装有一个针孔相机,可以测量目标在归一化图像坐标系上的高度y,该测量也带有噪声。
◼ 假设已知目标的真实高度为h,试基于上述测量估计目标到自车的距离与目标运动速度。
◼ 根据相似三角形关系:
y
1 =
h
s
◼ 观测过程:yk = g sk =
h
sk
+ nk
◼ 观测过程是非线性的
◼ 该状态估计问题是一个离散时间非线性非高斯系统
s
Ego Target

状态估计问题建模
自动驾驶之心
◼ 离散时间非线性非高斯系统
◼ 运动方程:xk = f(xk−1, wk),k = 1, ⋯ , K
◼ 观测方程:yk = g(xk, nk) ,k = 0,1, ⋯ , K
◼ 状态转移函数f(∙)和观测函数g(∙)至少有一个是非线性函数
◼ 过程噪声和测量噪声分别被包含在f(∙)和g(∙)之中,不一定是加性的。
◼ 非线性系统的特性
◼ 一般来说非线性系统也是非高斯的,因为高斯分布经过非线性变换后一般不是高斯分布。
◼ 符合上述定义的非线性系统仍然具有马尔科夫性

线性高斯系统状态估计03

线性高斯系统状态估计
自动驾驶之心
◼ 离散时间线性时变系统
◼ 运动方程:xk = Ak−1xk−1 + wk,wk~N(0, Qk)
◼ 观测方程:yk = Ckxk + nk,nk~N(0, Rk)
◼ 目标:给定෕x0和y0:k,估计xk。
◼ 名词定义
◼ 先验估计: ෕xk ,在k时刻,尚未考虑测量时,仅考虑历史信息和先验模型对目标状态的估计。
◼ 后验估计:ෝxk ,在k时刻,考虑测量以及历史信息和先验模型时对目标状态的估计。
◼ 最优线性无偏估计:卡尔曼滤波
◼ 必须给出初始状态{෕x0, ෙP0}
◼ 三种推导思路,本质不同,结论相同。
◼ 贝叶斯推断
◼ 最大后验概率
◼ 增益最优化(误差方差最小化)

自动驾驶之心
线性高斯系统状态估计
◼ 方法一:基于贝叶斯推断进行线性高斯系统的状态估计
◼ 本质:直接求出待估计状态变量的后验高斯概率密度函数,以均值作为估计值。
◼ 数学归纳法:在第0时刻,假定状态的后验分布等同于先验分布:x0~N(෕x0, ෙP0)
◼ 在第k-1时刻,假定已知状态的后验分布:p xk−1 x0, y0:k−1 = N(ෝxk−1, ෠Pk−1)
◼ 根据预测方程:xk = Ak−1xk−1 + wk,wk~N(0, Qk)
◼ 易得xk 的先验分布: p xk x0, y0:k−1 = N(෕xk, ෙPk)
◼ 其中: ෕xk = Ak−1ෝxk−1, ෙPk = Ak−1 ෠Pk−1Ak−1 T + Qk
◼ 根据观测方程:yk = Ckxk + nk,nk~N(0, Rk)
◼ 易得yk服从高斯分布:p yk = N(Ck෕xk, Ck ෙPkCk T + Rk)
◼ 离散时间线性时变系统
◼ 运动方程:xk = Ak−1xk−1 + wk,wk~N(0, Qk)
◼ 观测方程:yk = Ckxk + nk,nk~N(0, Rk)
◼ 目标:给定෕x0和y0:k,估计xk。

自动驾驶之心
线性高斯系统状态估计
◼ 方法一:基于贝叶斯推断进行线性高斯系统的状态估计
◼ 我们希望求得已知测量时状态的最终概率分布,即后验概率分布: p(xk|yk)
◼ 考虑xk和yk的联合概率分布:p xk, yk = p(xk|yk)p yk
◼ 根据已经学习过的贝叶斯推断(高斯推断)的结论
◼ xk和yk的联合概率分布:p xk, yk = N( μx μy , Σxx Σxy Σyx Σyy )
◼ 可以求得:p xk|yk = N(μx + ΣxyΣyy−1 y − μy , Σxx − ΣxyΣyy−1Σyx)
◼ 这里, μx = ෕xk, μy = Ck෕xk, Σxx = ෙPk, Σyy = Ck ෙPkCk T + Rk
◼ 还需要求解Σxy和Σyx

自动驾驶之心
线性高斯系统状态估计
◼ 方法一:基于贝叶斯推断进行线性高斯系统的状态估计
◼ Σxy = E (xk−E[xk])(yk − E[yk])T = E (xk−෕xk) Ckxk + nk − Ck෕xk T =
E (xk−෕xk)(xk−෕xk)TCk T + (xk−෕xk)nkT = E (xk−෕xk)(xk−෕xk)T Ck T + E (xk−෕xk)nkT
◼ 由于噪声相互独立,所以E (xk−෕xk)nkT = 0
◼ Σxy = E (xk−෕xk)(xk−෕xk)T Ck T = ෙPkCk T
◼ 同理可得: Σyx = Ck ෙPk

自动驾驶之心
线性高斯系统状态估计
◼ 方法一:基于贝叶斯推断进行线性高斯系统的状态估计
◼ p xk|yk = N(μx + ΣxyΣyy−1 y − μy , Σxx − ΣxyΣyy−1Σyx)
◼ μx = ෕xk, μy = Ck෕xk, Σxx = ෙPk, Σyy = Ck ෙPkCk T + Rk
◼ Σxy = ෙPkCk T ,  Σyx = Ck ෙPk
◼ 代入可得:p xk x0, y0:k = N(ෝxk, ෡Pk),其中:
◼ ෝxk = ෕xk + Kk(yk − Ck෕xk)
◼ ෡Pk = (1 − Kk Ck)ෙPk
◼ Kk = ෙPkCk T( Ck ෙPkCk T + Rk)−1,卡尔曼增益
◼ 当求出p xk|yk 的高斯概率密度函数表达式时,
◼ 我们用其均值来表示对于状态的最可靠的估计,
◼ 用其协方差作为最估计的不确定性的度量。

自动驾驶之心
线性高斯系统状态估计
◼ 离散时间线性时变系统
◼ 运动方程:xk = Ak−1xk−1 + wk,wk~N(0, Qk)
◼ 观测方程:yk = Ckxk + nk,nk~N(0, Rk)
◼ 目标:给定෕x0和y0:k,估计xk。
◼ 方法二:基于最大后验概率进行线性高斯系统的状态估计
◼ 本质:求解使后验概率密度函数取最大值的状态作为估计值。
◼ ෝxk = argmax
xk
p(xk|x0, y0:k)
◼ 根据贝叶斯公式: p xk x0, y0:k =
p(yk|xk)p(xk|x0,y0:k−1)
p(x0,y0:k) ,分母与xk无关
◼ ෝxk = argmax
xk
p(xk|x0, y0:k) = argmax
xk
p(yk|xk)p(xk|x0, y0:k−1)

自动驾驶之心
线性高斯系统状态估计
◼ 方法二:基于最大后验概率进行线性高斯系统的状态估计
◼ 根据马尔科夫性:p xk x0, y0:k−1 = p(xk|xk−1)p(xk−1|x0, y0:k−1)
◼ ෝxk = argmax
xk
p(yk|xk)p(xk|xk−1)p(xk−1|x0, y0:k−1)
◼ 数学归纳法:由于x0~N(෕x0, ෙP0),假定xk−1~N(ෝxk−1, ෡Pk−1)
◼ 由先验假设知: p xk−1 x0, y0:k−1 = N(ෝxk−1, ෡Pk−1)
◼ 由运动方程知:p xk xk−1 = N(Ak−1xk−1, Qk)
◼ 由观测方程知:p yk|xk = N(Ckxk, Rk)
◼ 考虑到高斯概率密度函数为指数型,对优化式求对数,不影响最值点。
◼ ෝxk = argmax
xk
ln p yk xk p xk xk−1 p xk−1 x0, y0:k−1 =
argmax
xk
(ln p yk xk + ln(p xk xk−1 ) + ln(p xk−1 x0, y0:k−1 ))

自动驾驶之心
线性高斯系统状态估计
◼ 方法二:基于最大后验概率进行线性高斯系统的状态估计
◼ ෝxk = argmax
xk
ln p yk xk p xk xk−1 p xk−1 x0, y0:k−1 = argmax
xk
(ln p yk xk +
ln(p xk xk−1 ) + ln(p xk−1 x0, y0:k−1 ))
◼ 仅考虑上述各项中与xk有关的项目:
◼ ln p yk xk = −
1
2 (yk − Ckxk) TRk −1(yk − Ckxk)
◼ ln(p xk xk−1 = −
1
2 (xk − Ak−1xk) TQk −1(xk − Ak−1xk)
◼ ln(p xk−1 x0, y0:k−1 = −
1
2 (xk−1 − ෝxk−1) T ෡Pk−1 −1 (xk−1 − ෝxk−1)
◼ ෝxk = argmax
xk
−
1
2 [ yk − Ckxk TRk −1 yk − Ckxk + (xk − Ak−1xk) TQk −1(xk − Ak−1xk) +
(xk−1 − ෝxk−1) T ෡Pk−1 −1 (xk−1 − ෝxk−1)]

自动驾驶之心
线性高斯系统状态估计
◼ 方法二:基于最大后验概率进行线性高斯系统的状态估计
◼ 令 J xk = yk − Ckxk TRk −1 yk − Ckxk + (xk − Ak−1xk) TQk −1(xk − Ak−1xk) +
(xk−1 − ෝxk−1) T ෡Pk−1 −1 (xk−1 − ෝxk−1)
◼ ෝxk = argmin
xk
J xk
◼ 定义:x = xk−1 xk ,z = ෝxk−1 0 yk ,H = 1 0 −Ak−1 1 0 Ck ,W = ෡Pk−1 0 0 0 Qk 0 0 0 Rk
◼ 则有: J xk = (z − Hx)TW−1(z − Hx) 最小二乘法
◼ J x 是一个抛物面,最小值存在解析解,即偏导数为零的点。

自动驾驶之心
线性高斯系统状态估计
◼ 方法二:基于最大后验概率进行线性高斯系统的状态估计
◼ HTW−1H ෝx = HTW−1z
◼ 将z =
ෝxk−1
0
yk
,H =
1 0
−Ak−1 1
0 Ck
,W =
෡Pk−1 0 0
0 Qk 0
0 0 Rk
代入上式得:
◼ 结合SMW恒等式可以解得:
◼ ෕xk = Ak−1ෝxk−1, ෙPk = Ak−1 ෠Pk−1Ak−1 T + Qk
◼ ෡Pk −1 = ෙPk −1 + Ck TRk −1Ck
◼ ෡Pk −1ෝxk = ෙPk −1෕xk + Ck TRk −1yk
◼ 定义卡尔曼增益:Kk = ෡PkCk TRk −1,整理可得经典形式的卡尔曼滤波。
Sherman-Morrison-Woodbury(SMW)恒等式

自动驾驶之心
线性高斯系统状态估计
◼ 离散时间线性时变系统
◼ 运动方程:xk = Ak−1xk−1 + wk,wk~N(0, Qk)
◼ 观测方程:yk = Ckxk + nk,nk~N(0, Rk)
◼ 目标:给定෕x0和y0:k,估计xk。
◼ 方法三:基于增益最优化(误差方差最小化)进行线性高斯系统的状态估计
◼ 本质:对预测值和观测值进行加权平均,找到一个最优的系数,使得估计误差的方差最小化。
◼ 首先通过运动方程,获得xk的先验概率分布N(෕xk, ෙPk)
◼ 假定有一个估计器,可以适当地使用测量来修正我们对状态的估计:
◼ ෝxk = ෕xk + Kk yk − Ck෕xk = 1 − KkCk ෕xk + Kkyk
◼ 如何选取Kk的值?
◼ 我们希望估计器是无偏的
◼ 我们希望估计误差的方差尽可能小

自动驾驶之心
线性高斯系统状态估计
◼ 方法三:基于增益最优化(误差方差最小化)进行线性高斯系统的状态估计
◼ 定义估计状态的误差:
◼ 先验误差: ුek = ෕xk − xk = Ak−1ෝxk−1 − Ak−1xk−1 + wk = Ak−1 ොek−1 − wk
◼ 后验误差: ොek = ෝxk − xk = ෕xk + Kk yk − Ck෕xk − xk = ෕xk + Kk Ckxk + nk − Ck෕xk − xk =
1 − KkCk ුek + Kknk
◼ 只要初始状态是无偏的,即E ොe0 = 0
◼ 数学归纳法:假定E ොek−1 = 0
◼ 然后有:
◼ E ුek = Ak−1E ොek−1 − E wk = 0
◼ E ොek = 1 − KkCk E ුek + KkE nk = 0
◼ 即:该估计算法是无偏的

自动驾驶之心
线性高斯系统状态估计
◼ 方法三:基于增益最优化(误差方差最小化)进行线性高斯系统的状态估计
◼ 下面求后验误差的协方差
◼ ොek = ෝxk − xk = ෕xk + Kk yk − Ck෕xk − xk = ෕xk + Kk Ckxk + nk − Ck෕xk − xk =
1 − KkCk ෕xk − 1 − KkCk xk + Kknk
◼ 这里෕xk和nk为随机变量,xk为常量,等价于y = Ax + b + n的线性模型
◼ ෕xk和nk都服从高斯分布,经过线性变换后仍然是高斯的
◼ 易知其协方差为:E ොek ොek T = 1 − KkCk E ෕xk෕xk T 1 − KkCk T + KkE ොek ොek T Kk T =
1 − KkCk ෙPk 1 − KkCk T + KkRkKk T
◼ 方差对应于协方差阵对角线上的元素,我们定义代价函数为协方差阵的迹
◼ J Kk = 1 2 tr E ොek ොek T = E 1 2 ොek T ොek ,一定程度上量化了不确定性的大小

自动驾驶之心
线性高斯系统状态估计
◼ 方法三:基于增益最优化(误差方差最小化)进行线性高斯系统的状态估计
◼ E ොek ොek T = 1 − KkCk ෙPk 1 − KkCk T + KkRkKk T
◼ J Kk =
1
2 tr E ොek ොek T = 1 2 1 − KkCk ෙPk 1 − KkCk T + KkRkKk T
◼ 根据恒等式可以得到:
◼ 令导数为0可以解得:
◼ Kk = ෙPkCk T( Ck ෙPkCk T + Rk)−1
矩阵求导恒等式

线性高斯系统状态估计
自动驾驶之心
◼ 卡尔曼滤波
◼ ෕xk = Ak−1ෝxk−1
◼ ෙPk = Ak−1 ෠Pk−1Ak−1 T + Qk
◼ Kk = ෙPkCk T( Ck ෙPkCk T + Rk)−1
◼ ෝxk = ෕xk + Kk(yk − Ck෕xk)
◼ ෡Pk = (1 − Kk Ck)ෙPk
◼ 总结与回顾
◼ 根据贝叶斯推断,卡尔曼滤波估计的是后验概率分布的均值(期望)。
◼ 根据最大后验概率,卡尔曼滤波估计的是后验概率分布的模(概率最大值点)。
◼ 根据增益最优化,卡尔曼滤波估计的是使后验估计误差方差最小的状态值。
◼ 对于线性高斯系统,上述三个结论的形式是相同的。

线性高斯系统状态估计
自动驾驶之心
◼ 卡尔曼滤波
◼ ෕xk = Ak−1ෝxk−1
◼ ෙPk = Ak−1 ෠Pk−1Ak−1 T + Qk
◼ Kk = ෙPkCk T( Ck ෙPkCk T + Rk)−1
◼ ෝxk = ෕xk + Kk(yk − Ck෕xk)
◼ ෡Pk = (1 − Kk Ck)ෙPk
◼ 总结与回顾
◼ 卡尔曼滤波是最优线性无偏估计,但必须给出初始状态{෕x0, ෙP0}。
◼ 只要噪声协方差矩阵是正定的,卡尔曼滤波就是稳定的。
◼ 卡尔曼滤波达到稳态时,状态估计协方差和卡尔曼增益都会收敛到一个稳定值。

线性高斯系统状态估计
自动驾驶之心
◼ 卡尔曼滤波
◼ 预测:෕xk = Ak−1ෝxk−1,ෙPk = Ak−1 ෠Pk−1Ak−1 T + Qk
◼ 更新:Kk = ෙPkCk T( Ck ෙPkCk T + Rk)−1,ෝxk = ෕xk + Kk(yk − Ck෕xk),෡Pk = (1 − Kk Ck)ෙPk
◼ 实际操作中常常会定义一个中间变量:Sk = Ck ෙPkCk T + Rk, Kk = ෙPkCk TSk −1
◼ 对于更新量(innovation)的探究
◼ 先验分布经过观测过程产生的“预期”测量与实际观测的测量之间的偏差:
◼ innovation = yk − Ck෕xk~ N(0, Sk )
◼ 定义一个误差检验量来反映上述偏差的大小:
◼ πk = (yk − Ck෕xk)TSk −1(yk − Ck෕xk) 是一个标量
◼ πk服从卡方分布,其自由度为innovation的维度,也即测量向量yk的维度。
◼ 有文献称其为Normalized Innovation Squared (NIS)
参考资料:https://kalman-filter.com/normalized-innovation-squared/

线性高斯系统状态估计
自动驾驶之心
◼ Normalized Innovation Squared (NIS)
◼ Sk = Ck ෙPkCk T + Rk = Ck (Ak−1 ෠Pk−1Ak−1 T + Qk)Ck T + Rk
◼ πk = (yk − Ck෕xk)TSk −1(yk − Ck෕xk) 服从卡方分布
◼ πk的值反映了考虑不确定性情况下innovation的大小
◼ 值越大,说明测量与先验估计在统计意义上相差越大。
◼ 值越小,说明测量与先验估计在统计意义上相差越小。
◼ πk的值也受噪声的不确定性影响:
◼ 噪声协方差越大,Sk越大,πk越小。
◼ 噪声协方差越小,Sk越小,πk越大。
◼ πk的值与概率的关系可以通过查表获得
◼ 作业2:
◼ 证明上述πk服从卡方分布

非线性非高斯系统状态估计04

非线性非高斯系统状态估计
自动驾驶之心
◼ 离散时间非线性非高斯系统
◼ 为简化讨论和表示,我们考虑时不变系统
◼ 运动方程:xk = f(xk−1, wk),k = 1, ⋯ , K
◼ 观测方程:yk = g(xk, nk) ,k = 0,1, ⋯ , K
◼ 状态转移函数f(∙)和观测函数g(∙)至少有一个是非线性函数
◼ 过程噪声和测量噪声分别被包含在f(∙)和g(∙)之中,不一定是加性的。
◼ 目标:给定෕x0和y0:k,估计xk。
◼ 已经实践过的状态估计思路
◼ 最大后验概率估计:找到后验概率分布的最大值点。
◼ 贝叶斯推断/估计:计算出后验概率分布的均值(方差)。

非线性非高斯系统状态估计
自动驾驶之心
◼ 基于最大后验概率估计离散时间非线性非高斯系统的状态
◼ 观测方程:y = g x =
h
x + n
◼ 假设观测噪声服从零均值高斯分布: nk~N(0, R)
◼ 可以得到测量值的条件概率分布:p y x = N(
h
x , R)
◼ 假设先验状态估计也服从高斯分布:p(x) = N( ුx, ෘP)
◼ 下面进行最大后验概率估计:
◼ ොxmap = argmax
x
p(x|y) = argmax
x
p y x p(x)
◼ 取对数不影响最值点:
◼ ොxmap = argmin
x
(− ln p y x − ln p(x))
x
Ego Target

非线性非高斯系统状态估计
自动驾驶之心
◼ 基于最大后验概率估计离散时间非线性非高斯系统的状态
◼ ොxmap = argmin
x
(− ln p y x − ln p(x))
◼ ln p y x = −
1
2R (y −
h
x)2, ln p(x) = − 1 2 ෘP (x − ුx)2
◼ ොxmap = argmin
x
1
2R y −
h
x
2
+
1
2 ෘP x − ුx 2 = argmin x J x
◼ 通过数值优化方法求得J x 的最值点 ොxmap,p(x|y)不再服从高斯分布, ොxmap不是均值。
非高斯,非对称

非线性非高斯系统状态估计
自动驾驶之心
◼ 基于最大后验概率估计离散时间非线性非高斯系统的状态
◼ p(x|y)不再服从高斯分布, ොxmap不是均值。
◼ 最大后验概率估计是有偏差的,其估计量均值不等于先验估计的均值。
◼ 原因:非线性测量模型
◼ 最大化后验概率的计算过程计算非常复杂,往往需要数值优化的手段。
非高斯,非对称

非线性非高斯系统状态估计
自动驾驶之心
◼ 基于贝叶斯推断估计离散时间非线性非高斯系统的状态
◼ 运动方程:xk = f(xk−1, wk),k = 1, ⋯ , K
◼ 观测方程:yk = g(xk, nk) ,k = 0,1, ⋯ , K
◼ 根据贝叶斯公式:p(xk|෕x0, y0:k) = ηp(yk|xk)p(xk|෕x0, y0:k−1)
◼ p xk ෕x0, y0:k−1 = ׬ p xk, xk−1 ෕x0, y0:k−1 dx = ׬ p(xk|xk−1)p(xk−1 |෕x0, y0:k−1) dx
◼ p xk ෕x0, y0:k = η p yk xk ׬ p xk xk−1 p(xk−1 |෕x0, y0:k−1) dxk−1
后验概率分布 利用g ∙ 进行更新 利用f ∙ 进行预测 先验概率分布
◼ 贝叶斯估计的缺点
◼ 概率密度函数是连续函数,需要无限的存储空间来完全表示。
◼ 积分计算非常耗时,需要无限的计算资源来获得精确的结果。
◼ 实际应用中需要用近似手段来解决上述问题。

非线性非高斯系统状态估计
自动驾驶之心
◼ 近似贝叶斯滤波器
◼ 用有限的空间和计算来近似任意可能的非高斯后验分布
◼ 第一类方法:用高斯分布近似非高斯分布
◼ 方法1:线性化
◼ 将非线性变换进行线性化,高斯分布经过线性变换后仍然是高斯分布。
◼ 线性化会引入误差,变换后的均值和协方差会发生偏移。
◼ 方法2:无迹变换
◼ 不近似非线性变换,而是直接近似概率分布本身。
◼ 无迹变换可以更加精确地估计高斯分布经过非线性变换后的均值和方差。
◼ 第二类方法:蒙特卡罗方法
◼ 用大量样本近似和恢复非高斯分布,适用于任何非线性函数。
◼ 根据大数定律,可以得到精确的结果。
◼ 对计算资源要求非常高。

非线性非高斯系统状态估计
自动驾驶之心
◼ 近似贝叶斯滤波器 - 用高斯分布近似非高斯分布
◼ p xk ෕x0, y0:k = η p yk xk ׬ p xk xk−1 p(xk−1 |෕x0, y0:k−1) dxk−1
◼ 希望用高斯分布去近似经过非线性预测过程和非线性观测过程之后的概率分布
◼ N(ෝxk, ෡Pk) = η N(μy,k, Σyy,k) ׬ N μx,k, Σxx,k N(ෝxk−1, ෡Pk−1) dxk−1
◼ 广义高斯滤波
◼ 假设在0时刻和k-1时刻, xk−1服从高斯分布N(ෝxk−1, ෡Pk−1)
◼ xk−1通过非线性预测过程后的概率分布为p xk xk−1 ,我们希望用高斯分布N(෕xk, ෙPk)去近似
◼ xk通过非线性观测过程后的概率分布为p yk xk  ,我们希望用高斯分布N(μy,k, Σyy,k)去近似
◼ 根据高斯推断,很容易的得到xk的后验高斯概率分布。
后验概率分布 利用g ∙ 进行更新 利用f ∙ 进行预测 先验概率分布

非线性非高斯系统状态估计
自动驾驶之心
◼ 广义高斯滤波
◼ 回顾我们学习过的高斯推断结论:
◼ 随机变量(x, y)服从多元高斯分布,联合概率密度函数为:p x, y = N( μx μy , Σxx Σxy Σyx Σyy )
◼ 可以证明:p x|y = N(μx + ΣxyΣyy−1 y − μy , Σxx − ΣxyΣyy−1Σyx)
◼ 考虑用测量更新后验估计的过程:
◼ μx = ෕xk为先验分布均值, Σxx = ෙPk为先验分布的协方差。
◼ μy为先验估计经过观测过程预期产生的观测。
◼ 定义卡尔曼增益为: Kk = Σxy,kΣyy,k −1 ,则后验估计为:
◼ ෝxk = ෕xk + Kk(y − μy,k),෡Pk = ෙPk − Kk ΣxyT
◼ 关键问题:如何在非线性模型下计算 ෕xk 、ෙPk 、μy、Σxy、Σyy?
◼ 本质问题:如何在非线性变换中传递概率分布?

非线性非高斯系统状态估计
自动驾驶之心
◼ 思路A:线性化
◼ 将非线性函数对于状态变量和噪声变量进行一阶泰勒展开
◼ 用经过近似线性变换后的高斯分布去近似真实的概率分布
◼ 扩展卡尔曼滤波(Extended Kalman Filter, EKF)
◼ 运动方程:xk = f(xk−1, wk),k = 1, ⋯ , K
◼ 观测方程:yk = g(xk, nk) ,k = 0,1, ⋯ , K
◼ 假设预测噪声和观测噪声服从零均值高斯分布(不一定是加性的):wk~N(0, Qk),nk~N(0, Rk)
◼ 在当前状态估计的均值处,将非线性函数对于状态变量和噪声变量进行一阶泰勒展开:
◼ 运动过程:xk = f xk−1, wk ≈ ෕xk + Fk−1 xk−1 − ෝxk−1 + wk ′
◼ 其中: ෕xk = f ෝxk−1, 0 ,Fk−1 = ฬ ∂f xk−1,wk ∂xk−1 ෝxk−1,0 ,wk ′ = ฬ ∂f xk−1,wk ∂wk ෝxk−1,0 wk
◼ 观测过程:yk = g xk, nk ≈ ෕yk + Gk xk − ෕xk + nk ′
◼ 其中: ෕yk = g ෕xk, 0 ,Gk−1 = ฬ∂g xk, nk ∂xk ෕xk,0 ,nk ′ = ฬ∂g xk, nk ∂nk ෕xk,0 nk

非线性非高斯系统状态估计
自动驾驶之心
◼ 扩展卡尔曼滤波(Extended Kalman Filter, EKF)
◼ 运动过程线性化:xk ≈ ෕xk + Fk−1 xk−1 − ෝxk−1 + wk ′ , wk ′ ~N(0, Qk ′ )
◼ 观测过程线性化:yk ≈ ෕yk + Gk xk − ෕xk + nk ′ , nk ′ ~N(0, Rk ′ )
◼ 给定xk−1的条件下:
◼ E xk ≈ ෕xk + Fk−1 xk−1 − ෝxk−1 + E wk ′ = ෕xk + Fk−1 xk−1 − ෝxk−1
◼ E xk − E xk xk − E xk T ≈ E wk ′ wk ′ T = Qk ′
◼ p xk xk−1 ≈ N(෕xk + Fk−1 xk−1 − ෝxk−1 , Qk ′ )
◼ 给定xk的条件下:
◼ E yk ≈ ෕yk + Gk xk − ෕xk + E nk ′ = ෕yk + Gk xk − ෕xk
◼ E yk − E yk yk − E yk T ≈ E nk ′ nk ′ T = Rk ′
◼ p yk xk ≈ N(෕yk + Gk xk − ෕xk , Rk ′ )
◼ 假定已有对于xk−1的估计: p xk−1 ෕x0, y0:k−1 ~N(ෝxk−1, ෡Pk−1)
◼ 代入贝叶斯滤波中: p xk ෕x0, y0:k = η p yk xk ׬ p xk xk−1 p(xk−1 |෕x0, y0:k−1) dxk−1

非线性非高斯系统状态估计
自动驾驶之心
◼ 扩展卡尔曼滤波(Extended Kalman Filter, EKF)
◼ 代入贝叶斯滤波中: p xk ෕x0, y0:k = η p yk xk ׬ p xk xk−1 p(xk−1 |෕x0, y0:k−1) dxk−1
◼ p xk ෕x0, y0:k = η N(෕yk + Gk xk − ෕xk , Rk ′ ) ׬ N ෕xk + Fk−1 xk−1 − ෝxk−1 , Qk ′ N(ෝxk−1, ෡Pk−1) dxk−1
◼ 回顾我们复习过的高斯分布经过非线性变换时,线性化操作带来的结论,可得:
◼ ׬ N ෕xk + Fk−1 xk−1 − ෝxk−1 , Qk ′ N(ෝxk−1, ෡Pk−1) dxk−1 = N(෕xk, Fk−1෡Pk−1Fk−1 T + Qk ′ )
◼ 回顾我们复习过的高斯分布归一化积的结论,可得:
◼ p xk ෕x0, y0:k = N(෕xk + Kk(yk − ෕yk), (1 − Kk Gk)(Fk−1෡Pk−1Fk−1 T + Qk ′ ))

非线性非高斯系统状态估计
自动驾驶之心
◼ 扩展卡尔曼滤波(Extended Kalman Filter, EKF)- 结论
◼ 线性化:
◼ 运动过程:xk = f xk−1, wk ≈ ෕xk + Fk−1 xk−1 − ෝxk−1 + wk ′ , Fk−1 = ฬ ∂f xk−1,wk ∂xk−1 ෝxk−1,0
◼ 观测过程:yk = g xk, nk ≈ ෕yk + Gk xk − ෕xk + nk ′ , Gk−1 = ฬ ∂g xk, nk ∂xk ෕xk,0
◼ 预测:
◼ ෕xk = f ෝxk−1, 0
◼ ෙPk = Fk−1෡Pk−1Fk−1 T + Qk ′
◼ 卡尔曼增益:Kk = ෙPkGk T( Gk ෙPkGk T + Rk ′ )−1
◼ 更新:
◼ ෝxk = ෕xk + Kk(yk − g ෕xk, 0 )
◼ ෡Pk = (1 − KkGk−1)ෙPk

非线性非高斯系统状态估计
自动驾驶之心
◼ 扩展卡尔曼滤波(Extended Kalman Filter, EKF)- 结论
◼ 线性化只保留泰勒展开的一阶项,忽略了二阶以上的误差。
◼ 对于强非线性函数效果不好,误差较大。
◼ 考虑从(r, θ)到(y1, y2)的非线性变换:
◼ y1 = rcosθ
◼ y2 = rsinθ
DanSimon.最优状态估计:卡尔曼,H∞及非线性滤波[M].国防工业出版社,2013.

非线性非高斯系统状态估计
自动驾驶之心
◼ 思路B:无迹变换 – 直接近似非线性变换后的概率分布
◼ 无迹变换不关心非线性变换的具体形式
◼ 用少量样本重建概率分布的一阶矩和二阶矩
◼ 无迹(Sigmapoint)变换
◼ 运动方程:xk = f(xk−1, wk),k = 1, ⋯ , K
◼ 观测方程:yk = g(xk, nk) ,k = 0,1, ⋯ , K
◼ 假设预测噪声和观测噪声服从零均值高斯分布(不一定是加性的):wk~N(0, Qk),nk~N(0, Rk)
◼ 基础观点:
◼ 对单一点执行非线性变换是容易的
◼ 在状态空间可以找到一组点来近似状态向量的概率分布
◼ 我们将上述用于通过非线性变换和近似概率分布的一组点称为sigmapoint

非线性非高斯系统状态估计
自动驾驶之心
◼ 无迹(Sigmapoint)变换
◼ 无迹变换的实现有多种不同形式,我们选取比较基础的一种进行了解。
◼ 考虑非线性变换y = g(x),其中x ~ N(μx, Σxx)。
◼ 先对协方差阵做Cholesky分解,得到其平方根矩阵L: Σxx = LLT
◼ 然后以x均值为中心,在附近等距离地选取2L + 1个sigmapoint:
◼ x0 = μx
◼ xi = μx + L + k li
◼ xi+L = μx − L + k li
◼ 其中,L为x的维度,li为L的第i列,k是用户自定义的参数,要求满足L + k ≠ 0。
◼ 考虑一组权重系数{αi}使得:
◼ μx = σi=0 2L αixi
◼ Σxx = σi=0 2L αi xi − μx xi − μx T
◼ 其中, αi = ቐ
k
L+k , i = 0
1
2
1
L+k , else

非线性非高斯系统状态估计
自动驾驶之心
◼ 无迹(Sigmapoint)变换
◼ 将上述一组sigmapoint {xi}代入非线性变换y = g(x)得到{yi}
◼ 于是可以得到y的均值和协方差的近似值:
◼ μy = σi=0 2L αiyi
◼ Σyy = σi=0 2L αi yi − μy yi − μy T
◼ 参数k根据具体的非线性变换的特性来确定,主要影响高阶近似误差,设为0也是可以的。
◼ 通过sigmapoint近似的均值和方差可以保留三阶甚至更高阶的误差。

非线性非高斯系统状态估计
自动驾驶之心
◼ 无迹卡尔曼滤波(Unscented Kalman Filter, UKF)
◼ 预测过程:xk = f(xk−1, wk),k = 1, ⋯ , K
◼ 预测噪声wk非加性,但是可以认为与ෝxk−1不相关, ෝxk−1和wk的联合概率分布为:
◼ 从{μz, Σz}中选取一组sigmapoint:
◼ Σzz = LLT,z0 = μz
◼ zi = μz + L + k li,zi+L = zx − L + k li
◼ 将zi = [ෝxk−1,i, wk,i]T代入非线性预测过程:෕xk,i = f(ෝxk−1,i, wk,i),i = 0, ⋯ 2L
◼ 将转换后的sigmapoint组合得到先验概率分布估计:
◼ ෕xk = σi=0 2L αi෕xk,i
◼ ෙPk = σi=0 2L αi ෕xk,i − ෕xk ෕xk,i − ෕xk T
◼ αi = ቐ
k
L+k , i = 0
1
2
1
L+k , else

非线性非高斯系统状态估计
自动驾驶之心
◼ 无迹卡尔曼滤波(Unscented Kalman Filter, UKF)
◼ 观测过程:yk = g(xk, nk) ,k = 0,1, ⋯ , K
◼ 观测噪声nk非加性,但是可以认为与෕xk不相关, ෕xk和nk联合概率分布为:
◼ 从{μz, Σz}中选取一组sigmapoint:
◼ Σzz = LLT,z0 = μz
◼ zi = μz + L + k li,zi+L = zx − L + k li
◼ 将zi = [෕xk,i, nk,i]T代入非线性观测过程:෕yk,i = g(෕xk,i, nk,i),i = 0, ⋯ 2L
◼ 将转换后的sigmapoint组合得到后验概率分布估计:
◼ μy,k = σi=0 2L αi෕yk,i
◼ Σyy,k = σi=0 2L αi ෕yk,i − μy,k ෕yk,i − μy,k T
◼ Σxy,k = σi=0 2L αi ෕xk,i − ෕xk ෕yk,i − μy,k T

非线性非高斯系统状态估计
自动驾驶之心
◼ 无迹卡尔曼滤波(Unscented Kalman Filter, UKF)
◼ 将转换后的sigmapoint组合得到后验概率分布估计:
◼ μy,k = σi=0 2L αi෕yk,i
◼ Σyy,k = σi=0 2L αi ෕yk,i − μy,k ෕yk,i − μy,k T
◼ Σxy,k = σi=0 2L αi ෕xk,i − ෕xk ෕yk,i − μy,k T
◼ 回顾广义高斯滤波的结论:
◼ 卡尔曼增益为: Kk = Σxy,kΣyy,k −1
◼ 后验估计为:ෝxk = ෕xk + Kk(y − μy,k),෡Pk = ෙPk − Kk ΣxyT
◼ 代入可得最终的更新后的后验概率估计。

非线性非高斯系统状态估计
自动驾驶之心
◼ 扩展卡尔曼滤波与无迹卡尔曼滤波的比较
◼ EKF:在线性化的运动和观测模型中传递概率分布。
◼ UKF:对概率分布进行确定性采样,在非线性运动和观测模型中传递采样点,然后重建概率分布。
◼ 本质上是线性化和无迹变换的区别。
EKF/线性化 UKF/无迹变换
• 需要计算雅可比矩阵,对有解析形式的非
线性函数来说相对简单,对无解析形式的
非线性函数来说需要使用数值方法,计算
量较大。
• 仅保留一阶近似,忽略高阶误差。
• 不需要计算雅可比矩阵,也不需要知道非
线性函数的解析形式。
• 可以保留三阶甚至更高阶误差。
• 需要选取一组sigmapoint,并进行Cholesky
分解,计算量较大。

非线性非高斯系统状态估计
自动驾驶之心
◼ 第一类方法:用高斯分布近似非高斯分布
◼ 方法1:线性化
◼ 方法2:无迹变换
◼ 只需要少量参数就能描述高斯分布,计算量相对较少,必然有高阶精度损失。
◼ 第二类方法:蒙特卡罗方法
◼ 用大量样本近似非高斯分布,不直接估计概率分布的参数,适用于任何非线性函数。
◼ 根据大数定律,可以得到精确的结果,但计算量非常大。
1. 根据输入概率密度采集大量样本;
2. 通过非线性函数精准变换每一个样本;
3. 从变换后的样本中构建输出概率密度。

非线性非高斯系统状态估计
自动驾驶之心
◼ 从随机样本集合中构建概率分布
◼ 随机变量的数学期望/均值:E X = ׬ xp x dx = σ xiP(xi)
◼ 假设{χi}i=0 N−1为从上述分布中随机采样得到的样本集合
◼ 根据大数定律,当N足够大时,有:
◼ E X ≈
1
N σi=0 N−1 χi
◼ 取值为χi 的概率越高,在它附近的采集的样本就越多,它出现的次数反映了它的概率。
◼ 进一步地,有的这组样本{χi}i=0 N−1,我们可以计算这个概率密度函数的任意统计量:
◼ E X = ׬ g x p x dx = 1 N σi=0 N−1 g(χi)

非线性非高斯系统状态估计
自动驾驶之心
◼ 粒子滤波(Particle Filter)- 一种基本的实现方式
◼ k = 0时刻,从初始化状态的概率分布中随机选取N个粒子{χ0 i }i=0 N ;
◼ k = 1,2,3 ⋯时刻,
1. 从k − 1时刻的状态后验分布和k时刻的预测噪声中随机选取N个粒子{ෝχk−1 i }i=0 N−1、 {wk i }i=0 N−1 ;
2. 代入非线性运动过程,得到N个预测粒子:
• ෕χk i = f(ෝχk−1 i , wk i )
3. 基于k时刻的观测yk,计算每个预测粒子的权重并进行归一化:
• ωk i = p(෕χk i |x0,y1:k) p(෕χk i |x0,y1:k−1) = ηp(yk|෕χk i ) 如果෕χk i 是真实状态,出现测量yk的概率有多大?
• 实际操作中可以先计算观测粒子 γk i = g(෕χk i , 0),然后计算 p yk ෕χk i = p(yk|γk i );
4. 基于归一化权重{ω0 i }i=0 N−1进行重采样:
1. 得到从k时刻的状态后验分布上随机选取的N个粒子{ෝχk i }i=0 N−1;
2. 使所有粒子权重恢复到
1
N。
◼ 运动方程:xk = f(xk−1, wk),k = 1, ⋯ , K
◼ 观测方程:yk = g(xk, nk) ,k = 0,1, ⋯ , K

非线性非高斯系统状态估计
自动驾驶之心
◼ 粒子滤波(Particle Filter)- 总结
◼ 预测步:更新粒子状态/位置,不更新权重(从概率分布中随机选取的粒子权重都为1 N )
◼ 更新步:更新粒子权重,不更新状态/位置(粒子状态不变,但是“重要性”改变了)
◼ 重采样:带有权重( “重要性” )的粒子刻画了概率分布,从其中随机采样得到新的粒子。
◼ 这里仅给出结论和直观理解,省去了严格繁琐的概率学证明。
更新步
重采样
预测步

非线性非高斯系统状态估计
自动驾驶之心
◼ 粒子权重已经可以描述概率分布,为什么需要重采样?
◼ 粒子退化问题
◼ 粒子权重: ωk i = p(෕χk i |x0,y1:k) p(෕χk i |x0,y1:k−1) = ηp(yk|෕χk i )
◼ 多次迭代后可能出现:
◼ 只有少数粒子落在p(yk|෕χk i )较大的区域,具有较大权重;
◼ 绝大多数粒子落在p(yk|෕χk i )很小的区域,具有很小权重;
◼ 退化后的粒子无法构建出真实的后验分布。
◼ 粒子滤波(Particle Filter)- 重采样
◼ 重采样有很多种不同的方法,这里介绍比较基本的一种。
◼ 权重大的粒子会被采样多次,权重小的粒子被采样的次数比较少,甚至不会被采样。
ωk 1ωk 0 ωk 2 ωk 3 ⋯ ωk N−2 ωk N−1
0 1
均匀分布随机数ρ
采样该权重对应的粒子෕χk i

常见的运动与观测模型05

常见的运动与观测模型
自动驾驶之心
◼ 常见的运动模型
◼ 假设目标为质点,主要考虑平面运动
◼ 恒定速度模型(Constant Velocity, CV)
◼ 恒定加速度模型(Constant Acceleration, CA)
◼ 恒定转率和速度模型(Constant Turn Rate and Velocity, CTRV)
◼ 恒定转率和加速度模型(Constant Turn Rate and Acceleration, CTRA)
◼ 介绍二维运动模型,三维运动模型依此类推,可以仅考虑平面运动。
◼ 常见的观测模型
◼ 三维位置、三维朝向、三维线速度、三维角速度、三维加速度
◼ 二维位置、二维朝向、二维线速度、二维角速度、二维加速度
◼ 图像平面内目标投影

常见的运动与观测模型
自动驾驶之心
◼ 恒定速度模型1
◼ 状态变量:xk = [xk, yk, vx,k, vy,k]T,状态转移过程: xk =
1 0 Δt 0
0 1 0 Δt
0 0 1 0
0 0 0 1
xk−1
◼ 线性过程
◼ 恒定速度模型2
◼ 状态变量:xk = [xk, yk, vk, θk]T,状态转移过程: xk =
1 0 Δt cos(θk) 0
0 1 0 Δtsin(θk)
0 0 1 0
0 0 0 1
xk−1
◼ 非线性过程

常见的运动与观测模型
自动驾驶之心
◼ 恒定加速度模型1
◼ 状态变量:xk = [xk, yk, vx,k, vy,k, ax,k, ay,k]T,状态转移过程: xk =
1 0 Δt 0
Δt2
2 0
0 1 0 Δt 0
Δt2
2
0 0 1 0 Δt 0
0 0 0 1 0 Δt
0 0 0 0 1 0
0 0 0 0 0 1
xk−1
◼ 线性过程
◼ 恒定加速度模型2
◼ 状态变量:xk = [xk, yk, vx, ak, θk]T,状态转移过程: xk =
1 0 Δ t cos θk
Δt2
2 cos θk 0
0 1 Δ t sin θk Δt2 2 sin θk 0
0 0 1 ∆t 0
0 0 0 1 0
0 0 0 0 1
xk−1
◼ 非线性过程

常见的运动与观测模型
自动驾驶之心
◼ 恒定转率和速度模型
◼ 状态变量:xk = [xk, yk, vk, θk, ωk]T,运动过程的微分方程: ൞
ሶx(t) = vx(t) = v(t)cos(θ(t))
ሶy(t) = vy(t) = v t sin(θ(t))
ሶθ(t) = ω(t),θk = θk−1 + ωk∆t
◼ 积分求解位置:
◼ xk = xk−1 + ׬tk
tk+1 v t cos θ t dt = vk−1
wk−1
(sin θk−1 + ωk−1∆t − sin(θk−1))
◼ yk = yk−1 + ׬tk
tk+1 v t sin θ t dt = vk−1
wk−1
(− cos θk−1 + ωk−1∆t + cos(θk−1))
◼ 状态转移过程: xk =
1 0
sin θk−1+ωk−1∆t −sin(θk−1)
wk−1
0 0
0 1
− cos θk−1+ωk−1∆t +cos(θk−1)
wk−1
0 0
0 0 1 0 0
0 0 0 1 ∆t
0 0 0 0 1
xk−1
◼ 虽然能写成矩阵形式,但是系数矩阵中含有状态变量,是非线性过程:xk = f(xk−1)

常见的运动与观测模型
自动驾驶之心
◼ 恒定转率和加速度模型
◼ 状态变量:xk = [xk, yk, vk, θk, ωk, ak]T
◼ 运动过程的微分方程: ൞
ሶx t = vx t = (v(t) + a(t)∆t)cos(θ(t))
ሶy(t) = vy(t) = (v(t) + a(t)∆t)sin(θ(t))
ሶθ t = ω t , ሶv t = a t
◼ 积分求解位置(计算过程繁琐,此处省略,感兴趣可自行研究)
◼ 状态转移过程:
xk = xk−1 +
ak−1
ωk−1 2 cos θk−1 + ωk−1∆t − cos θk−1 +
1
ωk−1
vk−1 + ak−1∆t sin θk−1 + ωk−1∆t − vk−1sin(θk−1)
yk = yk−1 +
ak−1
ωk−1 2 sin θk−1 + ωk−1∆t − sin θk−1 −
1
ωk−1
vk−1 + ak−1∆t cos θk−1 + ωk−1∆t − vk−1cos(θk−1)
vk = vk−1 + ak−1∆t
θk = θk−1 + ωk−1∆t
ωk = ωk−1
ak = ak−1
◼ 也可写成矩阵形式,但显然是非线性过程:xk = f(xk−1)

常见的运动与观测模型
自动驾驶之心
◼ 基于经验设计预测噪声Qk
◼ 符合数学原理:对称正定矩阵
◼ 可以为常数矩阵,最好与时间有关,预测时间越长,噪声越大。
◼ 基于运动模型设计预测噪声Qk
◼ 考虑恒定速度模型: xk = [xk, yk, vx,k, vy,k]T,状态转移过程: xk =
1 0 Δt 0
0 1 0 Δt
0 0 1 0
0 0 0 1
xk−1
◼ 由于运动模型未考虑加速度,假设该模型的主要误差来自加速度;
◼ 假设加速度为服从零均值高斯分布的随机变量:ax~N(0, σx2),ay~N(0, σy2),E axay = 0
◼ 加速度对状态变量的影响体现为:nk =
1
2 ax∆t2, 1 2 ay∆t2, ax∆t, ay∆t T

常见的运动与观测模型
自动驾驶之心
◼ 基于运动模型设计预测噪声Qk
◼ 假设加速度为服从零均值高斯分布的随机变量:ax~N(0, σx2),ay~N(0, σy2),E axay = 0
◼ 加速度对状态变量的影响体现为:nk =
1
2 ax∆t2, 1 2 ay∆t2, ax∆t, ay∆t T
◼ 噪声协方差为: Qk = E nknk T = E
1
2 ax∆t2
1
2 ay∆t2
ax∆t
ay∆t
1
2 ax∆t2, 1 2 ay∆t2, ax∆t, ay∆t =
1
4 ∆t4σx2 0 1 2 ∆t3σx2 0
0 1 4 ∆t4σy2 0 1 2 ∆t3σy2
1
2 ∆t3σx2 0 ∆t2σx2 0
0
1
2 ∆t3σy2 0 ∆t2σy2

常见的运动与观测模型
自动驾驶之心
◼ 常见观测1:真实世界/BEV视角下的目标位置
◼ 长方体(中心、特征点)
◼ 矩形(中心、特征点)
◼ 多边形(中心、质心)
◼ 三维质点、二维质点
◼ 观测模型:从一个坐标系到另一个坐标系的变换
◼ 如果测量和状态在不同笛卡尔坐标系(世界坐标系、车体坐标系、传感器坐标系),观测过程就是
坐标转换过程,是线性过程,观测矩阵就是旋转矩阵(另外加上平移向量)。
◼ 仿射变换 = 旋转 + 平移,y = R ∗ x + t,齐次形式:෥y = T ∗ ෥x
◼ 由于状态向量一般包括高阶项,观测矩阵不一定是方阵,坐标变换以外部分填0即可。
◼ xk s
yk s = cos(θ) sin(θ) 0 0 −sin(θ) cos(θ) 0 0
xk
yk
vx,k
vy,k
+ t + nk

常见的运动与观测模型
自动驾驶之心
◼ 常见观测1:真实世界/BEV视角下的目标位置
◼ 长方体(中心、特征点)
◼ 矩形(中心、特征点)
◼ 多边形(中心、质心)
◼ 三维质点、二维质点
◼ 观测模型:从一个坐标系到另一个坐标系的变换
◼ 如果测量和状态在不同坐标系,例如一个在笛卡尔/直角坐标系,另一个在极/球坐标系,观测过程仍然
是坐标变换的过程,但是是非线性过程:y = g x + n
◼ ቊx = ρcos(θ) y = ρsin(θ), ൝ ρ = x2 + y2 θ = arctan2(y, x)
◼ 如果非线性观测过程可逆,可以将原始观测通过逆变换后作为实际使用的观测,此时观测矩阵为单位阵。

常见的运动与观测模型
◼ 常见观测2:图像平面的2D检测框
◼ 2D检测框的像素位置
◼ 特征点(如接地点)的像素位置
◼ 观测模型:相机成像模型
◼ 本质上仍然是坐标系转换,但是中间坍塌/消失了一个维度。
◼ 以针孔相机为例,状态为世界坐标系下的一个点的坐标xw = (xw, yw, zw),测量为图像上一个点的
像素坐标(u, v),观测过程为:
◼ 将坐标从世界坐标系转换到相机坐标系: xc = R ∗ xw + t
◼ 将坐标从相机坐标系转换到归一化相机坐标系(维度坍塌):ቐ
xc′ = xc zc
yc′ = yc yc
◼ 将坐标从归一化相机坐标系转换到图像/像素坐标系(量纲转换): ቊu = f ∗ xc′ + u0
v = f ∗ yc′ + v0

常见的运动与观测模型
◼ 常见观测2:图像平面的2D检测框
◼ 2D检测框的像素位置
◼ 特征点(如接地点)的像素位置
◼ 观测模型:相机成像模型
◼ 由于成像过程中损失了一个维度,图像平面的一个点对应三维世界的一条射线。
◼ 从三维世界来看,图像上的测量实际上只有角度信息而没有距离信息。(此处先不考虑各类3D目
标检测技术)
◼ 实际工程实践中选取图像平面上的检测作为状态估计的测量时,一般需要一些额外的rule-based
的逻辑细心处理。

常见的运动与观测模型
自动驾驶之心
◼ 基于经验设计观测噪声Rk
◼ 符合数学原理:对称正定矩阵
◼ 可以为常数矩阵。
◼ 最好能符合传感器特性:
◼ 目标距离传感器越远,方差越大;
◼ 目标距离传感器视野边缘越近,方差越大;
◼ 传感器的工作状态越差,方差越大;
◼ 目标的存在可能性越小,方差越大;
◼ 目标在传感器视野中被遮挡可能性越大,方差越大;
◼ 基于样本统计设计观测噪声Rk
◼ 选取最近一段时间窗口的测量为样本集合;
◼ 假定短时间内噪声的概率分布不发生变化,计算其方差等统计特性。

作业与实践06

作业与实践
自动驾驶之心
◼ 作业1:
◼ 已知p x y1 ~N(y1, σ1 2), p x y2 ~N(y2, σ2 2),求解p x y1, y2 的均值和方差。
◼ 作业2:
◼ 证明卡尔曼滤波中的πk = (yk − Ck෕xk)TSk −1(yk − Ck෕xk) 服从卡方分布。
◼ 作业3:
◼ 使用C++实现一个具有预测和更新功能的线性卡尔曼滤波的类,其:
◼ 状态向量为世界坐标系下的位置:xk = [xk, yk, vx,k, vy,k]T
◼ 运动模型为恒定速度模型
◼ 观测模型支持任意笛卡尔坐标系下的目标位置xk s = [xk s, yk s]T(上标s表示sensor坐标系)

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
85

<!-- course-full-migration:autodrive:多传感器融合跟踪全栈教程-dcba4226 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230810-多传感器融合跟踪全栈教程 · 第3节-目标跟踪中的数据关联

第三节 目标跟踪中的数据关联
主  讲:Edison
公众号:自动驾驶之心
基于多传感器后融合的目标跟踪

目标跟踪中的数据关联
自动驾驶之心
◼ 目标跟踪的核心之一在于使用最新的观测数据来修正对于目标状态的估计
◼ 在多目标多传感器感知中,跟踪目标(track)与测量结果/检测目标
(measurement/object/observation)之间的关联匹配是一个重要而复杂的问题
◼ 假设在k时刻,有Nk个跟踪目标和来自传感器的Mk个检测目标,数据关联要解决的问题是:
◼ 如果一个跟踪目标被该传感器检测到,就在Mk个检测目标中找出对应于它的所有观测。

目标跟踪中的数据关联
自动驾驶之心
◼ 假设在k时刻,有Nk个跟踪目标和来自传感器的Mk个检测目标,数据关联要解决的问题是:
◼ 如果一个跟踪目标被该传感器检测到,就在Mk个检测目标中找出对应于它的所有观测。
◼ 实际问题:
◼ 由于遮挡、传感器性能、检测算法的限制,很难先验地判断目标是否被传感器检测到;
◼ 由于观测噪声的存在,目标产生的观测可能和目标自身很不相似;
◼ 由于观测噪声的存在,位置临近的目标产生的观测很难区分彼此;
◼ 由于传感器自身和目标可能处于运动状态,目标与观测的状态可能很不一致;
◼ 为了实现尽可能好的数据关联,我们需要:
◼ 在不同的感知域,恰当地估计/计算目标之间的相似性;
◼ 在数据结果存在多种可能性/冲突结果时,选择一种最优的策略来完成关联;
◼ 如何定义上述最优的策略?

主要内容
1 基于距离的目标相似性度量
2 基于IOU的目标相似性度量
3 最近邻匹配算法
4 匈牙利匹配算法
5 概率数据关联与多假设跟踪
6 作业与实践

基于距离的目标相似性度量01

基于距离的目标相似性度量
自动驾驶之心
◼ 基于距离的目标相似性度量是最常见的一种相似性度量
◼ 距离越近,相似性越大;
◼ 距离越远,相似性越小。
◼ 计算距离之前需要先定义对于物体/目标/位置的数学描述
◼ 通用描述:N维空间中的一个点 x ∈ RN
◼ 简单描述:物理空间中一个点(图像上某个像素的位置、前车的底盘中心的位置)
◼ 复杂描述:目标的一个特征向量(一张图像的直方图、一团Lidar点云的特征向量)
维基百科:距离是对两个物体或位置间相距
多远的数值描述,是个不具方向性的标量,
且不为负值。在数学里,距离是个称之为度
量的函数,为物理距离这个概念之推广。度
量是个函数,依据一组特定的规则作用,且
有具体的方法可用来描述一些空间内的元素
互相“接近”或“远离”。
?

基于距离的目标相似性度量
自动驾驶之心
◼ 考虑N维欧几里得空间中两个点x和y
◼ x = x1, x2, ⋯ , xN T, y = y1, y2, ⋯ , yN T
◼ 常见距离1:欧几里得/欧式距离(Euclidean Distance)
◼ 欧几里得空间中两点间“普通”(即直线)距离。
◼ d x, y = σi=1 N xi − yi 2
◼ 欧式距离对应圆形门
◼ 锚定x不动,所有满足d x, y ≤ gating的y形成N维球体(二维平面上的圆)

基于距离的目标相似性度量
自动驾驶之心
◼ 考虑N维欧几里得空间中两个点x和y
◼ x = x1, x2, ⋯ , xN T, y = y1, y2, ⋯ , yN T
◼ 常见距离2:曼哈顿距离(Manhattan Distance)
◼ 欧几里得空间中两点在坐标系上的绝对轴距之总和。
◼ d x, y = σi=1 N |xi − yi|
◼ 曼哈顿距离对应方形门
◼ 锚定x不动,所有满足d x, y ≤ gating的y形成N维正方体(二维平面上的正方形)
◼ 对于不同坐标轴使用不同的gating,可以得到矩形门:
◼ x1 − y1 < gating1, x2 − y2 < gating2

基于距离的目标相似性度量
自动驾驶之心
◼ 常见距离3:马哈拉诺比斯/马氏距离(Mahalanobis Distance)
◼ 两个服从同一分布的随机变量之间的差异程度。
◼ d x, y = x − y TΣ−1 x − y ,其中Σ为该概率分布的协方差
◼ 也可理解成服从均值为μ协方差为Σ的概率分布的随机变量的一次实现到均值的距离:
◼ d x, μ = x − μ TΣ−1 x − μ
◼ 马氏距离对应椭圆门
◼ 锚定x不动,所有满足d x, y ≤ gating的y形成N维椭球(二维平面上的椭圆)

基于距离的目标相似性度量
自动驾驶之心
◼ 常见距离3:马哈拉诺比斯/马氏距离(Mahalanobis Distance)
◼ 当概率分布的协方差Σ的协方差为对角阵Λ时,马氏距离等价于标准化欧氏距离:
◼ d x, y = x − y TΣ−1 x − y = x − y TΛ−1 x − y ,Λ = diag(σi 2)
◼ 标准化欧氏距离
◼ 先将各个分量都先进行标准化,再求得标准化后的欧氏距离。
◼ d x, y = σi=1 N xi−yi σi 2
◼ 可用于涉及量纲转换的距离度量:
◼ 假设目标A的状态为xA = xA, vA T,目标B的状态为xB = xB, vB T
◼ d xA, xB =
xA−xB
σx
2
+
vA−vB
σv
2
, σx可设为1, σv实现从速度到位置的量纲转换

基于距离的目标相似性度量
自动驾驶之心
◼ 常见距离4:余弦距离(Cosine Distance)
◼ 表征两个向量在方向上的差异:
◼ d x, y = cos Angle x, y =
x∙y
x y
◼ 夹角余弦越大,夹角越小,两个向量越接近;
◼ 一般用于衡量特征向量间的相似性。

基于距离的目标相似性度量
自动驾驶之心
◼ 其它距离
◼ 切比雪夫距离(Chebyshev Distance)
◼ d x, y = max|xi − yi|
◼ 闵可夫斯基距离(Minkowski Distance)
◼ d x, y =
p
σi=1 N |xi − yi|p
◼ p = 1为曼哈顿距离,p = 2为欧氏距离
◼ p → ∞为切比雪夫距离
◼ 兰氏距离(Lance Williams Distance)
◼ d x, y = σi=1 N xi−yi xi+yi

基于IOU的目标相似性度量02

基于IoU的目标相似性度量
自动驾驶之心
◼ 除了用点表示目标,还可以用物理轮廓表示目标
◼ 图像平面:轴向矩形、ROI Mask
◼ BEV平面:任意朝向矩形、(凸)多边形
◼ 三维空间:长方体、棱柱

基于IoU的目标相似性度量
自动驾驶之心
◼ 自动驾驶中常见的目标轮廓表示
◼ 二维:轴向矩形、任意朝向矩形、凸多边形
◼ 三维:长方体、棱柱
◼ 交并比( Intersection over Union, IoU)
◼ 两个图形的重叠部分面积比上合并部分的面积,最小为0,最大为1。
◼ 广义:两个集合的交集元素数量比上并集元素数量。
◼ 描述两个图形/集合的相似性/重合度:
◼ IoU越大,相似性越大;
◼ IoU越小,相似性越小。

基于IoU的目标相似性度量
自动驾驶之心
◼ 轴向矩形(Axis-Aligned)的表示
◼ 两个对角顶点的坐标:(xmin, ymin)、(xmax, ymax)
◼ 中心点坐标和长宽:(xcenter, ycenter),length,width
◼ 轴向矩形的IoU计算
◼ 两个轴向矩形的重叠部分,要么为空,要么也是一个轴向矩形。
◼ 设矩形A的左下和右上顶点坐标为(xA,min, yA,min)、(xA,max, yA,max)
◼ 设矩形B的左下和右上顶点坐标为(xB,min, yB,min)、(xB,max, yB,max)
◼ X轴上的重叠部分长度为:xinter = min xA,max, xB,max − max(xA,min, xB,min)
◼ Y轴上的重叠部分长度为:yinter = min yA,max, yB,max − max(yA,min, yB,min)
◼ 如果xinter或yinter小于等于0,则两个矩形的交集为空,IoU = 0;
◼ 如果xinter和yinter都大于0,则重叠部分面积Sinter = xinter ∗ yinter
x
y

基于IoU的目标相似性度量
自动驾驶之心
◼ 轴向矩形的IoU计算
◼ 两个轴向矩形的重叠部分,要么为空,要么也是一个轴向矩形。
◼ 设矩形A的左下和右上顶点坐标为(xA,min, yA,min)、(xA,max, yA,max)
◼ 设矩形B的左下和右上顶点坐标为(xB,min, yB,min)、(xB,max, yB,max)
◼ X轴上的重叠部分长度为:xinter = min xA,max, xB,max − max(xA,min, xB,min)
◼ Y轴上的重叠部分长度为:yinter = min yA,max, yB,max − max(yA,min, yB,min)
◼ 如果xinter或yinter小于等于0,则两个矩形的交集为空:
◼ IoU = 0
◼ 否则,说明xinter和yinter都大于0,则两个矩形有重叠:
◼ 重叠部分面积Sinter = xinter ∗ yinter
◼ 两个矩形的并集面积为:Sunion = SA + SB − Sinter
◼ IoU =
Sinter
Sunion
x
y

基于IoU的目标相似性度量
自动驾驶之心
◼ 任意朝向矩形的表示
◼ 基于中心的表示
◼ 中心点坐标:(xcenter, ycenter)、长宽尺寸:length,width
◼ 朝向: length与X轴正方向的夹角,[−Pi, Pi],一般定义逆时针为正
◼ 基于顶点的表示:4个顶点的坐标
◼ 凸多边形的表示
◼ 定义:所有内角都小于等于180°的多边形。
◼ 一般表示为平面上的一组顶点的集合 vi i=1 N
◼ vi i=1 N 内的顶点一般按照逆时针或者顺时针排序
◼ 三角形和矩形也是凸多边形的一种
x
y
θ
x
y
v1
v2
v3 v4
v5

基于IoU的目标相似性度量
自动驾驶之心
◼ 两个凸多边形/矩形的重叠部分,要么为空,要么是一个凸多边形。
◼ 两个任意朝向矩形/凸多边形的IoU计算
1. 假设两个凸多边形分别为A和B,它们的顶点集合分别为 vi A i=1 N 和 vi B i=1 M ;
2. 设A和B的重叠部分的顶点集合为 vi inter ,初始为空;
3. 找出A的在B内部的所有顶点,加入 vi inter 中;
4. 找出B的在A内部的所有顶点,加入 vi inter 中;
5. 找出A的每条边和B的所有边的交点,加入 vi inter 中;
6. 如果 vi inter 为空:
• 说明A和B没有交集,IoU = 0
7. 否则:
• 基于 vi inter 求出重叠部分面积Sinter;
• 基于 vi A i=1 N 和 vi B i=1 M 求出A和B的面积SA和SB;
• IoU =
Sinter
Sunion
=
Sinter
SA+SB−Sinter
x
y

基于IoU的目标相似性度量
自动驾驶之心
◼ 4个关键步骤/算法
◼ 对凸多边形的所有顶点进行排序
◼ 判断一个点是否在凸多边形的内部
◼ 计算两个凸多边形的所有边的交点
◼ 计算凸多边形的面积
x
y

基于IoU的目标相似性度量
自动驾驶之心
◼ 点积和叉积(二维情形)
◼ a = x1, y1 T, b = x2, y2 T
◼ 点积(Dot Product)
◼ a ∙ b = x1x2 + y1y2 = |a||b|cos(θ)
◼ 交换a、b顺序,结果不改变
◼ 几何意义:投影
◼ 叉积(Cross Product)
◼ a × b = x1y2 − x2y1 = |a||b|sin(θ)
◼ 交换a、b顺序,结果改变符号, a × b = −b × a
◼ 几何意义1:叉积结果的绝对值表示a和b围成的平行四边形的面积
◼ 几何意义2:
◼ 叉积结果的符号表示a和b的相对方向(右手坐标系确定)
◼ a × b > 0,说明从a到b是逆时针方向;
◼ a × b = −b × a < 0,说明从a到b是顺时针方向;
◼ a × b = 0,说明a和b共线。

基于IoU的目标相似性度量
自动驾驶之心
◼ 关键步骤/算法1:对凸多边形的所有顶点进行排序
◼ 假设 vi i=1 N 为凸多边形的一组顶点;
◼ 从 vi i=1 N 任取一个顶点v0作为起始点;
◼ 连接v0和其余所有顶点,得到从v0出发的N − 1个向量;
◼ 方法一:
◼ 计算这些向量与X轴正方向的夹角(arctan2);
◼ 将夹角按照升序/降序排序即可得到逆时针/顺时针排序顶点;
◼ 方法二:
◼ 任意两个向量的叉积结果为正,说明第二个向量在第一个向量的逆时针方向;
◼ 应用排序算法对向量进行排序;
x
y

基于IoU的目标相似性度量
自动驾驶之心
◼ 关键步骤/算法2:判断一个点是否在凸多边形的内部
◼ 假设 vi i=1 N 为凸多边形的按逆时针排序的一组顶点;
◼ 判断点P是否在由 vi i=1 N 构成的凸多边形的内部;
◼ 考虑由{vi, vi+1}构成的一条逆时针方向的边ei;
◼ 连接vi 和点P得到一个向量pi;
◼ 如果pi × ei > 0,说明pi在ei的顺时针方向;
◼ 如果pi × ei = 0,说明点P在ei上;
◼ 如果对于所有的i,都有pi × ei > 0 ,则点P在凸多边形内部;
◼ 只要有一条边不满足上式,则点P不在凸多边形内部;
x
y

基于IoU的目标相似性度量
自动驾驶之心
◼ 关键步骤/算法3:计算两个凸多边形的所有边的交点
◼ 遍历凸多边形A的所有边,求每条边与凸多边形B的所有边的交点;
◼ 只需要求一次(双重循环),不需要反过来遍历凸多边形B的所有边;
◼ 如何求解两个线段的交点?
◼ 方法一:
◼ 求解两个线段所在的直线方程;
◼ 计算两条直线的交点;(平行、重合、相交)
◼ 判断交点是否在其中一条线段上;
◼ 方法二:
◼ 通过跨立实验判断两个线段是否相交:
◼ ab × ac ∗ ab × ad < 0,说明c和d在ab两侧;
◼ cd × ca ∗ cd × cb < 0,说明a和b在cd两侧;
◼ 设交点为e,
ae
eb =
Scad
Scbd
=
cd×ca
cd×cb ,进而可以求出交点位置。
e

基于IoU的目标相似性度量
自动驾驶之心
◼ 关键步骤/算法4:计算凸多边形的面积
◼ 假设凸多边形一共有N个顶点/N条边;
◼ 任取凸多边形的一个顶点,连接其余所有顶点,得到:
◼ N-1个向量 pi i=1 N−1
◼ 由 pi i=1 N−1 构成的N-2个内分三角形;
◼ 根据叉积可以求得每个内分三角形的面积;
◼ 将所有内分三角形的面积求和即可得到凸多边形的面积。 x
y

基于IoU的目标相似性度量
自动驾驶之心
◼ 长方体和棱柱的IoU计算
◼ 自动驾驶感知中用长方体或者棱柱表示目标时,一般假设其地面均平行于地面(xOy平面)。
◼ 可以先计算底面的交集,再计算高度方向的交集。
◼ 一般做适当简化处理,计算精确交集较为复杂,不是很有必要。

关联匹配问题
自动驾驶之心
◼ 关联匹配问题
◼ 假设有N个track和M个measurement,以及它们之间的N*M个相似性度量;
◼ 距离越近或IoU越大,相似度越大;
◼ 距离越远或IoU越小,相似度越小;
◼ 对于一些track来说,可能不存在相应的measurement;
◼ 对于一些measurement来说,可能不存在已经建立的track;
◼ 对于一些track来说,可能有多个对应的measurement;
◼ 如何确定N个track和M个measurement之间的最优匹配关系?

关联匹配问题
自动驾驶之心
◼ 如何定义最优的关联匹配?
◼ 直觉思维:让最接近/相似的目标匹配上
◼ 最近邻匹配
◼ 大局观:让匹配相似度的总和最大
◼ 匈牙利匹配
◼ 不做选择:每一种可能我都要
◼ 概率数据关联
◼ 多假设跟踪
t2
t1
t4
t3
m2
m1
m4
m3

最近邻匹配算法03

最近邻匹配算法
自动驾驶之心
◼ 局部最近邻匹配
◼ 对每个track,使其与最相似的measurement匹配上
◼ 对每个measurement,使其与最相似的track匹配上
◼ 全局最近邻匹配
◼ 让全局范围内相似性最大的一对track和measurement匹配上
◼ 从所有的track和measurement中移除已经匹配上的关联对
◼ 重复上述步骤直到不再存在可用的关联对
t2
t1
t4
t3
m2
m1
m4
m3

最近邻匹配算法
自动驾驶之心
◼ 局部最近邻匹配1:为每个track寻找最相似的measurement
◼ 外层循环,遍历所有track,对每个track:
◼ 初始化最大相似度为0或者最低相似度门限;
◼ 初始化最大相似度对应measurement的索引为一个不可能的/非法索引;
◼ 内层循环,遍历所有measurement:
◼ 如果measurement为已关联状态则跳过本次循环;
◼ 计算每个measurement与track的相似度(IOU/距离),并与记录的最大相似度比较;
◼ 如果当前相似度大于记录的最大相似度,则更新最大相似度和对应索引;
◼ 检查最大相似度是否大于最低相似度门限
◼ 是则标记当前track和记录的最大相似度对应measurement索引为一对成功匹配,并记
录该measurement为已关联状态 ;
◼ 对每个measurement来说,不一定能和与自己最相似的track关联上;

最近邻匹配算法
自动驾驶之心
◼ 局部最近邻匹配2:为每个measurement寻找最相似的track
◼ 外层循环,遍历所有measurement,对每个measurement:
◼ 初始化最大相似度为0或者最低相似度门限;
◼ 初始化最大相似度对应track的索引为一个不可能的/非法索引;
◼ 内层循环,遍历所有track:
◼ 如果track为已关联状态则跳过本次循环;
◼ 计算每个track与measurement的相似度(IOU/距离),并与记录的最大相似度比较;
◼ 如果当前相似度大于记录的最大相似度,则更新最大相似度和对应索引;
◼ 检查最大相似度是否大于最低相似度门限
◼ 是则标记当前measurement和记录的最大相似度对应track索引为一对成功匹配,并记
录该track为已关联状态 ;
◼ 对每个track来说,不一定能和与自己最相似的measurement关联上;

最近邻匹配算法
自动驾驶之心
◼ 全局最近邻匹配:贪心策略
◼ N个track和M个measurement构成N*M相似度矩阵;
◼ 找出N*M个相似度中的最大值,将对应的track和measurement
关联上
◼ 从相似度矩阵中删除已关联上的track和measurement
◼ 找出剩余的(N-1)*(M-1)个相似度中的最大值,将对应的track和
measurement关联上
◼ 从相似度矩阵中删除已关联上的track和measurement
◼ ⋯ ⋯
◼ 直到相似度矩阵中不再有合法的相似度或矩阵为空
d11 ⋯ ⋯ ⋯ d1N
⋮ ⋯ ⋯ ⋯ ⋮
⋮ dij ⋯ ⋯ ⋮
⋮ ⋯ ⋯ ⋯ ⋮
dM1 ⋯ ⋯ ⋯ dMN

最近邻匹配算法
自动驾驶之心
◼ 相似度门限
◼ 如果track和measurement之间的相似度是合法的,即二者是有可能/被允许关联上的;
◼ 有时候我们有额外的约束条件/先验知识,我们想要限制:
◼ 某个track只可能和部分measurement关联上;
◼ 某个measurement只可能和部分track关联上;
◼ 可以使用一些门限来区分出允许关联的范围:
◼ 圆形门
◼ 椭圆门
◼ 矩形门

最近邻匹配算法
自动驾驶之心
◼ 允许一对多/多对多关联
◼ 局部最近邻匹配
◼ 为每个track/measurement关联最相似的k个measurement/track
◼ 允许多对多关联:遍历每个track/measurement时,允许已关联的
measurement/track参与后续关联
◼ 全局最近邻匹配
◼ 完成一次关联后,仅删除关联的track/measurement,保留measurement/track
◼ 完成一次关联后,不删除关联的track/measurement

匈牙利匹配算法04

匈牙利匹配算法
自动驾驶之心
◼ 大局观:让匹配相似度的总和最大
◼ 算法目标:寻找使所有匹配对的相似度之和最大的一组匹配
◼ 算法约束:仅支持一对一匹配关系
◼ 匈牙利匹配不保证某个track/measurement能关联上最相似的
measurement/track
t2
t1
t4
t3
m2
m1
m4
m3

匈牙利匹配算法
自动驾驶之心
◼ 图论基础
◼ 用G = (V, E)来表示一个无向图,V是顶点集合,E是边的集合;
◼ 二分图/二部图:顶点集合V可以分为两个不相交的子集,边集E中的每条边的
两个顶点分别属于这两个顶点子集;
◼ 匹配:一组没有公共顶点的边的集合;
◼ 最大匹配:一个二分图的所有可能的匹配中,边数最多的匹配;
◼ 完美/完备匹配:所有节点都得到连接的匹配(匹配数量等于顶点数量的一半)
◼ 完美匹配一定是最大匹配,但最大匹配不一定是完美匹配;
◼ 二分图的两个顶点子集的数量不同,不存在完美匹配;
◼ 如果一个顶点子集中的每个顶点都和另一个顶点子集中的所有顶点都存
在边,则一定存在完美匹配,否则不一定存在完美匹配,但一定存在最
大匹配;
t2
t1
t3
m2
m1
m4
m3

匈牙利匹配算法
自动驾驶之心
◼ 将关联匹配问题建模成二分图
◼ 所有track和所有measurement构成二分图的两个不相交的顶点集合
◼ Track和measurement之间的连接关系即二分图的边
◼ Track和measurement之间的相似度(距离/IoU)即边上的权重
◼ 带权二分图的最大权匹配问题
◼ 匈牙利算法(Hungarian Algorithm)/KM算法(Kuhn-Munkres Algorithm)
◼ 简化:无权二分图的最大匹配问题
t2
t1
t4
t3
m2
m1
m4
m3
w44
w11
w42
w32
w21

匈牙利匹配算法
自动驾驶之心
◼ 增广路径
◼ 路径:从一个顶点到另一个顶点所经过的不重合的点和边的集合;
◼ 交错路径/交替路径:给定二分图的一个匹配M,如果一条路径的边交替出现在M中和不出现在M中,则称
其为M-交错路径/交替路径;
◼ 增广路径:如果一条M-交错路径的首尾两个顶点都不在匹配M中,则称其为M-增广路径;
◼ Berge定理:图G的一个匹配M是最大匹配,当且仅当G没有M-增广路径。

匈牙利匹配算法
自动驾驶之心
◼ 匈牙利匹配算法:通过寻找新的增广路径来扩大匹配M
寻找第1条增广路径
寻找第2条增广路径
寻找第3条增广路径
图片来源:https://blog.csdn.net/Utahhhh/article/details/124912440

匈牙利匹配算法
自动驾驶之心
◼ 匈牙利算法总结
◼ 核心思路:通过寻找新的增广路径来扩大匹配M;
◼ 每次找到一条增广路径,将路径中的边取反,即可得到更大的一个匹配;
◼ 当找不到新的M-增广路径时,说明已经达到最大匹配;
◼ 对一个二分图来说,最大匹配的大小(边的数量)是唯一的,但是最大匹配不一定是唯一的。
◼ 复杂度分析
◼ 外层循环:遍历二分图的半部顶点,将当前顶点作为起点寻找当前匹配的增广路径,复杂度为O(V);
◼ 内层循环:每次寻找增广路径时,遍历边集E中的所有边(DFS/BFS),复杂度为O(E);
◼ 总体复杂度为O(V ∗ E)

匈牙利匹配算法
自动驾驶之心
◼ 带权二分图的最大权匹配问题
◼ 最大匹配并不唯一,如何找到最大权重和匹配?
◼ 此处要求二分部两个顶点子集的大小相同
◼ 定义:
◼ 顶点顶标:表征顶点在最大权匹配中所作的权重贡献
◼ 左顶点顶标lx[i]初始化为其所连接的最大边权重
◼ 右顶点顶标ly[j]初始化为0
◼ 相等子图:满足lx[i] + ly[j] − w[i, j] = 0的子图
◼ 定理:若二分图中存在某个相等子图有完美匹配,那么这个完美匹配就是
二分图的最大权匹配。
t2
t1
t3
m2
m1
m3
15
12
8
14 6
8
13 12
10
15
14
13
0
0
0

匈牙利匹配算法
自动驾驶之心
◼ 匈牙利算法/KM算法
◼ 步骤1:初始化顶点顶标,构建相等子图;
◼ 步骤2:在相等子图中应用无权二分图下的匈牙利算法,寻找增广路径;
◼ 步骤3:如果当前相等子图不存在增广路径,则调整顶点顶标以扩大相等子图;
◼ 步骤4:重复步骤2-3,直到相等子图中包含所有顶点;
t2
t1
t3
m2
m1
m3
15
12
8
14 6
8
13 12
10
15
14
13
0
0
0

匈牙利匹配算法
自动驾驶之心
◼ 步骤1:初始化顶点顶标,构建相等子图
◼ 步骤2:为顶点t1寻找匹配,成功匹配顶点m1
t2
t1
t3
m2
m1
m3
15
12
8
14 6
8
13 12
10
15
14
13
0
0
0
t1 m1 1515 0 t1 m1 1515 0
t2
t3
14
13
14
13
t2
t3
14
13
14
13

匈牙利匹配算法
◼ 步骤2:为顶点t2寻找匹配,与已存在的匹配< t1, m1>产生冲突,无法找到增广路径
◼ 步骤3:如果当前相等子图不存在增广路径,则调整顶点顶标以扩大相等子图
◼ 当前交错路径为: t2, m1, t1,遍历所有左节点在交错路径中而右节点不在交错路径中的边;
◼ 找到满足d = min(lx i + ly j − w[i, j])的边[t1, m2],得到d = 15 + 0 − 12 = 3;
◼ 将相等子图中左顶点顶标减去d,右顶点顶标加上d,将m2加入相等子图;重新寻找增广路径;
t2
t1
t3
m2
m1
m3
15
12
8
14 6
8
13 12
10
15
14
13
0
0
0
t2
t1 m1 15
14
12
11
3
m2 0 t2
t1 m1 15
14
13
11
3
m2 0
12 12
t3
13
10 t3
13
10

匈牙利匹配算法
◼ 步骤2:为t3寻找匹配,与已存在的匹配< t2, m1>产生冲突,无法找到增广路径
◼ 步骤3:调整顶点顶标以扩大相等子图
◼ 当前交错路径为: t3, m1, t2 ,遍历所有左节点在交错路径中而右节点不在交错路经中的边;
◼ 找到满足d = min(lx i + ly j − w[i, j])的边[t3, m3],得到d = 10 + 0 − 10 = 0;
◼ 将相等子图中左顶点顶标加上d,右顶点顶标减去d,将m3加入相等子图;重新寻找增广路径;
t2
t1
t3
m2
m1
m3
15
12
8
14 6
8
13 12
10
15
14
13
0
0
0
t2
t1
t3
m1 15
14
13
12
11
10
3
m2 0
m310 0
t2
t1
t3
m1 15
14
13
13
11
10
3
m2 0
m310 0
12 12

匈牙利匹配算法
自动驾驶之心
◼ 匈牙利算法/KM算法
◼ 步骤1:初始化顶点顶标,构建相等子图;
◼ 步骤2:在相等子图中应用无权二分图下的匈牙利算法,寻找增广路径;
◼ 步骤3:如果当前相等子图不存在增广路径,则调整顶点顶标以扩大相等子图;
◼ 步骤4:重复步骤2-3,直到相等子图中包含所有顶点;
◼ 复杂度分析
◼ 为每个顶点寻找增广路径,复杂度为O(n);
◼ 每次寻找增广路径需要遍历交错路径顶点,复杂度为O(n);
◼ 每次扩充相等子图需要遍历相应的边和节点找到min(lx i + ly j − w[i, j]) ,复杂度为O(n2);
◼ 整体复杂度为O(n4);
◼ 存在优化算法(为每个右顶点增加松弛度)可以减少计算量,优化后复杂度为O(n3);

匈牙利匹配算法
自动驾驶之心
◼ 应用与扩展1:顶点子集大小不同
◼ 匈牙利算法/KM算法要求二分图两个顶点子集大小相同,即track和measurement数量相同;
◼ 当两者数量不等时,可以为数量更少的一方增加虚拟顶点,使两者数量相同;
◼ 虚拟顶点的所有边的权重均为0,不影响最终结果;
◼ 应用与扩展2:最小权重和匹配
◼ 将边权重取相反数,再加上原来的全局最大权重+1即可;
◼ 对新的图求最大权重和匹配即等价于对原来的图求最小权重和匹配;

匈牙利匹配算法
自动驾驶之心
◼ 带权二分图的最大权匹配问题 – 基于邻接矩阵的方法
◼ 默认求解最小权重和匹配,将权重取反后可用于求解最大权匹配问题;
◼ 方法不同,本质相似;
◼ 第1步:每行减去行最小值;
◼ 第2步:每列减去列最小值;
◼ 第3步:以最少数量的线条划掉所有零,如果线条数量等于行列数,
则跳到第5步,否则执行第4步;
◼ 第4步:在剩下的矩阵中,每个元素减去最小值,在零被交叉的位置
把最小值加上去,跳到第3步;
◼ 第5步:从只有一个零的行开始一一对应,将对应的行列关联上,对
应完则整个行列删除;
m1 m2 m3
t1 10 15 9
t2 9 18 5
t3 6 14 3

概率数据关联与多假设跟踪05

概率数据关联与多假设跟踪
自动驾驶之心
◼ 状态估计理论仅考虑一个测量
◼ 贝叶斯滤波体系(卡尔曼滤波及其变种、粒子滤波)包括预测步和更新步;
◼ 在更新步使用一个当前帧的测量来更新/纠正对于状态量的估计;
◼ 对于每个目标(在每个传感器中)仅考虑一个最有可能性的测量;
◼ 实际上数据关联具有很大不确定性
◼ Radar的多径效应等可能对一个目标产生多个回波;
◼ Radar/Lidar目标检测算法可能对一个目标产生过分割;
◼ 由于噪声的存在,看起来最相似的测量,可能不是真正对应于目标的测量;
◼ 考虑多测量不确定性的状态估计/目标跟踪方法
◼ 概率数据关联滤波器(Probabilistic Data Association Filter)
◼ 联合概率数据关联滤波器(Joint Probabilistic Data Association Filter)
◼ 多假设跟踪(Multiple Hypothesis Tracking)

概率数据关联与多假设跟踪
自动驾驶之心
◼ 概率数据关联滤波器(Probabilistic Data Association Filter)
◼ 假设1:只存在一个感兴趣的跟踪目标;
◼ 假设2:如果该目标被传感器检测到,只会产生一个真实测量;
◼ 假设3:除了真实测量以外的其它测量都为误检或者杂波,它们独立同分布;
◼ 假设4:误检和杂波的数量服从参数为λ的泊松分布或者均匀分布;
◼ 假设5:考虑线性高斯系统或者可以被线性化的非线性系统;
◼ 误检和杂波可能落在关联门限内,数据关联存在不确定性
◼ 问题1:选择哪些测量来更新状态?
◼ 问题2:如何体现这些不确定性对于状态估计的影响?
Bar-Shalom Y, Daum F, Huang J. The probabilistic data association filter[J]. IEEE Control Systems Magazine, 2009, 29(6): 82-100.

概率数据关联与多假设跟踪
自动驾驶之心
◼ 概率数据关联滤波器(Probabilistic Data Association Filter)
◼ 问题1:选择哪些测量来更新状态?
◼ 问题2:如何体现这些不确定性对于状态估计的影响?
◼ 目标:最小均方误差估计(Minimum Mean Square Error, MMSE)
◼
◼ 其中,Z是所有可用的测量数据,Ai是一次关联事件,即zi是状态产生的真实测量;
Bar-Shalom Y, Daum F, Huang J. The probabilistic data association filter[J]. IEEE Control Systems Magazine, 2009, 29(6): 82-100.

概率数据关联与多假设跟踪
自动驾驶之心
◼ 考虑线性高斯系统
◼ 假设观测方程为:zk = Hkxk + nk,nk~N(0, Rk)
◼ 基于状态的先验估计,可知真实测量服从高斯分布:p zk = N(Hk෕xk, Sk),其中Sk = Hk ෙPkHk T + Rk
◼ 应用马氏距离,假设希望关联上所有置信度在PG以内的测量,根据PG设定相应的距离门限为γ:
◼ 得到门限内的m(k)个测量
◼ 以及每个测量是真实测量的概率系数:
◼ 其中,PD是目标被传感器检测到的概率,λ是杂波的均匀分布的密度;
◼ i = 0时β0(k)表示所有测量都不是真实测量的概率;
Bar-Shalom Y, Daum F, Huang J. The probabilistic data association filter[J]. IEEE Control Systems Magazine, 2009, 29(6): 82-100.

概率数据关联与多假设跟踪
自动驾驶之心
◼ 概率数据关联滤波器的状态估计
◼ 其中,                                     即卡尔曼增益,vi k = zi k − ුzi k|k − 1 为zi k 产生的innovation;
◼ 后验协方差的计算包含3个部分:
1. 所有测量都不是真实测量,后验协方差即先验协方差乘上一个概率权重:
2. 所有测量中包含了真实测量,概率权重为                 , 更新后的协方差为:
3. 由于无法确定关联上的m(k)个测量中哪一个是真实测量,这种不确定性引入了额外的协方差:
Bar-Shalom Y, Daum F, Huang J. The probabilistic data association filter[J]. IEEE Control Systems Magazine, 2009, 29(6): 82-100.

概率数据关联与多假设跟踪
自动驾驶之心
◼ 概率数据关联滤波器的局限
◼ PDAF仅考虑一个目标,未考虑多个目标;
◼ PDAF将所有非真实测量建模为服从均匀空间分布的随机干扰,实际上有可能
是来自附近目标的测量,其实是持续性的干扰;
◼ 联合概率数据关联滤波器(Joint Probabilistic Data
Association Filter, JPDAF)
◼ 假设1:已建立跟踪的目标数量是已知的;
◼ 假设2:一个目标产生的测量可以持续存在于其它目标的关联门限内;
◼ 假设3:多个目标可能共享一些测量;
◼ 其他假设与PDAF类似;
Bar-Shalom Y, Daum F, Huang J. The probabilistic data association filter[J]. IEEE Control Systems Magazine, 2009, 29(6): 82-100.

概率数据关联与多假设跟踪
自动驾驶之心
◼ 联合概率数据关联滤波器
◼ 考虑联合关联事件:                          在时间k,第j个测量来自于第tj个目标;
◼ 假设已知过往所有测量时,当前目标的状态与其产生的测量是独立的,即不考虑来自其它目标状态的影响;
◼ 将所有包含Ajt的事件累积求和,即可得到边缘关联概率:
◼ 联合概率数据关联耦合滤波器( Joint Probabilistic Data Association
Filter,JPDACF)
◼ 由于多个目标可能共享一些测量,不同目标的状态估计之间存在相关性,目标与测量之间也可存在相关性;
◼ 采取耦合的方式处理这种相关性,考虑目标状态之间的互协方差;
Bar-Shalom Y, Daum F, Huang J. The probabilistic data association filter[J]. IEEE Control Systems Magazine, 2009, 29(6): 82-100.

概率数据关联与多假设跟踪
自动驾驶之心
◼ 多假设跟踪(Multiple Hypothesis Tracking)
◼ 假设第k帧有Mk个测量,多假设跟踪认为每个测量:
◼ 可能来自任何一个已存在的目标;
◼ 可能来自一个新目标;
◼ 如果来自目标,只可能来自一个目标,即不可能被不同目标共享;
◼ 可能来自背景噪声或杂波,即误检;
◼ 对于状态的预测和更新,考虑线性高斯系统,即先验/后验估计为高斯分布;
◼ 步骤1:门限关联
◼ 根据每个跟踪轨迹/假设的均值和协方差设定椭圆门,计算马氏距离;
◼ 假设对于跟踪轨迹{ Ƽtk j },落在门内的测量有{nk j }个;
Kim C, Li F, Ciptadi A, et al. Multiple hypothesis tracking revisited[C]//Proceedings of the IEEE international conference on computer vision. 2015: 4696-4704.

概率数据关联与多假设跟踪
自动驾驶之心
◼ 步骤2:新建和更新跟踪树
◼ 已知对于跟踪轨迹{ Ƽtk j },落在门内的测量有{nk j }个;
◼ 为{ Ƽtk j }增加{nk j +1}个可能性分支{ Ƹtk j } ,分别对应关联上这nk j个测量,以及没有测量的情形;
◼ 假设某个分支在第k帧关联上的测量为ik,则ik ∈ {0,1, ... , Mk}, ik = 0即对应于漏检;
◼ 于是可以用i1:k = i1i2 ⋯ ik来表示一条跟踪轨迹/假设;
◼ 此处可能出现一个测量关联上多个跟踪的情况,暂时允许这种情况发生;
◼ 基于所有Mk个测量,新建Mk个跟踪树,即假设它们都是来自新的测量;
Kim C, Li F, Ciptadi A, et al. Multiple hypothesis tracking revisited[C]//Proceedings of the IEEE international conference on computer vision. 2015: 4696-4704.

概率数据关联与多假设跟踪
Kim C, Li F, Ciptadi A, et al. Multiple hypothesis tracking revisited[C]//Proceedings of the IEEE international conference on computer vision. 2015: 4696-4704.
◼ 步骤3:计算跟踪轨迹/假设的得分
◼ 表征跟踪轨迹/假设有多大可能性是真实轨迹;
◼ 本质上是看关联过的所有测量有多大可能是一个目标的真实测量;

概率数据关联与多假设跟踪
自动驾驶之心
◼ 步骤4:组建全局假设(Global Hypothesis Formation)
◼ 约束:每个测量只可能属于一个目标/跟踪轨迹/假设;
◼ 目标:找到第k帧使总得分最大的目标跟踪轨迹/假设的组合;
◼ 即求解一个最大有权独立集问题(Maximum Weighted Independent Set, MWIS)
◼ 可以转换成一个无向图,顶点表示跟踪假设,边表示连接的两个顶点无法共存/存在冲突;
◼ 一个独立集即一组没有边连接的顶点;
Kim C, Li F, Ciptadi A, et al. Multiple hypothesis tracking revisited[C]//Proceedings of the IEEE international conference on computer vision. 2015: 4696-4704.
图中蓝色顶点为一组MWIS

概率数据关联与多假设跟踪
自动驾驶之心
◼ 步骤5:裁剪跟踪树
◼ 如果不控制跟踪树的大小,问题的复杂度将会以指数级增长;
◼ 一般采用N-scan裁剪方法,在第k帧:
1. 找出包含全局假设中的跟踪轨迹的分支;
2. 对于每个分支,回溯到第k-N帧,删除那些不包含全局假设的分支;
3. 本质:用第k帧的估计结果解决第k-N帧及之前的数据关联的不确定性;
4. N越大,跟踪结果越精确,但是计算复杂度越大;
◼ 如果某个跟踪树在某一帧产生了过多的分支,也可裁剪到指定数量,删除得分较低的分支;
Kim C, Li F, Ciptadi A, et al. Multiple hypothesis tracking revisited[C]//Proceedings of the IEEE international conference on computer vision. 2015: 4696-4704.

作业与实践06

自动驾驶之心
作业与实践
◼ 作业1:
• 使用C++编程实现计算两个轴向矩形的IoU。
◼ 作业2:
• 使用C++编程实现基于贪心策略的全局最近邻匹配。

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 66

<!-- course-full-migration:autodrive:多传感器融合跟踪全栈教程-01e68cfc -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230810-多传感器融合跟踪全栈教程 · 第4节-目标跟踪中的轨迹管理

第四节 目标跟踪中的轨迹管理
主  讲:Edison
公众号:自动驾驶之心
基于多传感器后融合的目标跟踪

目标跟踪中的轨迹管理
自动驾驶之心
◼ 目标跟踪的结果是目标状态的时间序列,即一条唯一确定的轨迹。
◼ 目标轨迹包含了所有先验模型和历史观测信息,体现了最终的最优估计。
◼ 目标轨迹管理主要指的是对生命周期的管理。
◼ 合理的目标轨迹管理可以提升目标跟踪的鲁棒性、稳定性、准确性。

主要内容
1 目标轨迹的创建与发布
2 目标轨迹的合并与删除
3 多目标跟踪的性能评估
4 作业与实践

目标轨迹的创建与发布01

目标轨迹的创建与发布
自动驾驶之心
◼ 目标轨迹的定义
◼ 带唯一标识符的目标状态的时间序列
◼ 必要元素
◼ 唯一标识符:Track ID
◼ 目标状态:位置、速度
◼ 目标轮廓:尺寸、朝向、顶点
◼ 可以唯一确定目标在空间中的位置和形态
◼ 可选元素
◼ 类别
◼ 存在概率
◼ 角速度、加速度

目标轨迹的创建与发布
自动驾驶之心
◼ 目标轨迹的创建
◼ 任何能给出目标状态和目标轮廓的可信测量都可以创建目标轨迹
◼ 常见的可信测量:Lidar/Camera/Radar提供的3D长方体
◼ 包含目标位置和轮廓信息
◼ 速度一般初始化为0或Radar观测的速度
◼ 状态有缺失的测量:Camera/Radar
◼ 仅有单点位置(Camera/Radar)
◼ 图像内2D Bounding Box

目标轨迹的创建与发布
自动驾驶之心
◼ 状态有缺失的测量:仅有单点位置(Camera/Radar)
◼ 结合类别信息补充目标轮廓估计
◼ 预设一个基于经验值的标准轮廓
◼ 状态有缺失的测量:图像内2D Bounding Box
◼ 利用单目摄像头的深度估计方法获取三维坐标系下位置
◼ 根据上述方法补充轮廓信息

目标轨迹的创建与发布
自动驾驶之心
◼ 如何创建一条新的目标轨迹
◼ 找到在数据关联中未被关联的测量
◼ 检查是否具备目标轨迹必需的信息
◼ 如果缺乏必需信息则进行补全
◼ 用测量的信息初始化目标轨迹的状态
◼ 为新目标轨迹分配一个新的全局唯一的ID

目标轨迹的创建与发布
自动驾驶之心
◼ 目标轨迹的发布
◼ 向下游模块发布这条目标轨迹的存在与必要信息。
◼ 发布一条轨迹表示融合跟踪模块确定这个目标的存在。
◼ 创建目标轨迹不等于发布这条轨迹
◼ 新目标轨迹的存在性是未知的,可能来自误检、噪声、杂波。
◼ 新目标轨迹的状态是不稳定的,需要通过多帧融合跟踪来提升位置速度的精度。

目标轨迹的创建与发布
自动驾驶之心
◼ 何时可以发布目标轨迹
◼ 当可以确定目标的存在性时,就可以发布目标轨迹。
◼ 如何确定目标的存在性
◼ 目标被观测和跟踪的时间足够长;
◼ 目标被可靠传感器检测出已知类型;
◼ 目标被可靠传感器检测到较大体积;
◼ 目标被多传感器交叉验证;
◼ 可以要求多种条件同时满足;

目标轨迹的创建与发布
自动驾驶之心
◼ 如何发布目标轨迹
◼ 发布对于目标状态的最终估计;
◼ 发布对于目标状态估计的不确定性的估计;
◼ 可以将track的数据类型直接暴露给下游;
◼ 也可以填入指定的接口/Protocol;
◼ 有时需要预测到指定的时间戳上;
◼ 确定发布后一般会一直发布,直到删除该轨迹;
Publish

目标轨迹的合并与删除02

目标轨迹的合并与删除
自动驾驶之心
◼ 什么是目标轨迹的合并
◼ 将两条独立的目标轨迹合并为一条独立的目标轨迹,仅保留一个跟踪ID。
◼ 为什么需要合并目标轨迹
◼ 由于误检、噪声、过分割、多传感器检测偏差等因素,同一个目标可能产生多条跟踪轨迹;
◼ 或者多条目标轨迹之中只可能有一个真实目标。
◼ 合并目标轨迹,可以消除多条目标轨迹之间的冲突,降低误检。

目标轨迹的合并与删除
自动驾驶之心
◼ 如何合并目标轨迹
◼ 一般是完成这一帧的所有更新后,在发布轨迹之前进行轨迹合并。
◼ 主要步骤:
◼ 决定待合并轨迹的主次;
◼ 融合待合并轨迹的信息。
◼ 决定待合并轨迹的主次
◼ 谁的存在性越可靠,以谁为主要轨迹:
◼ 观测的时间越长,存在性越可靠;
◼ 关联过的传感器越多,存在性越可靠;
◼ 观测到的已知类型越多,存在性越可靠;
◼ 一般来说会保留跟踪时间更久的轨迹的跟踪ID。

目标轨迹的合并与删除
自动驾驶之心
◼ 融合待合并轨迹的信息
◼ 目标状态的融合:
◼ 以主要轨迹为先验概率估计,以次要轨迹为测量,进行卡尔曼更新,可以施加不同权重;
◼ 直接以主要轨迹的状态为合并后轨迹的状态,丢弃次要轨迹的状态估计结果;
◼ 历史观测信息的融合:
◼ 取两者历史信息的并集;
◼ 取次要轨迹中与主要轨迹不冲突的信息补入合并后的轨迹;
◼ 丢弃次要轨迹的历史信息。

目标轨迹的合并与删除
自动驾驶之心
◼ 为什么要删除目标轨迹
◼ 当目标离开感知范围后,应该对删除对应的跟踪轨迹,避免不必要的跟踪。
◼ 缺乏新的观测信息,状态估计的协方差会持续发散。
◼ 当计算资源有限时,需要主动删除一些不太重要的跟踪轨迹。
◼ 有些误检、噪声会产生被允许发布的误检轨迹,也需要及时删除。
◼ 与此同时,希望保留那些被短暂遮挡的目标的跟踪轨迹。

目标轨迹的合并与删除
自动驾驶之心
◼ 失去传感器观测的目标轨迹
◼ 目标离开感知范围意味着不再被传感器检测到;
◼ 目标被遮挡期间一般也无法被传感器检测到,离开被遮挡区域后又可以被检测到;
◼ 由于噪声、漏检、关联算法等原因,目标轨迹有时无法关联上传感器的测量;
◼ 由噪声、误检产生的目标,有时能被允许发布,但很快便无法获得传感器观测。
◼ 删除离开感知范围的目标轨迹
◼ 设定一个时间门限T,如果某个目标从最后一次关联上传感器观测开始,连续T时间内都
未曾关联上任何传感器或可信传感器,则认为该目标离开感知范围,删除这条目标轨
迹;
◼ 时间门限T需要保留那些短暂被遮挡、因某种原因未关联上正确测量的轨迹不被删除。

目标轨迹的合并与删除
自动驾驶之心
◼ 裁剪过多的目标轨迹
◼ 当计算资源或者传输带宽受限时,可能存在跟踪轨迹数量的限制;
◼ 假设某时刻产生的轨迹数量为N,允许最多的轨迹数量为M<N;
◼ 一般基于自车坐标系建立一个矩形滤除区域:
◼ 前向距离门限一般大于后向距离门限;
◼ 左右侧向距离门限一般相等,具体取决于有无无保护左右转的需求;
◼ 对于矩形区域以外的目标,按照距离远近或者存在性高低进行依次删除,直到N=M。

多目标跟踪的性能评估03

多目标跟踪的性能评估
自动驾驶之心
◼ 理想的多目标跟踪结果
◼ 在每个时刻为所有被检测到的目标建立跟踪轨迹;
◼ 尽可能精确地估计每个目标的状态(位置、速度、轮廓);
◼ 在时间域上对每个目标保持连续稳定的跟踪(即使存在遮挡);
◼ 多目标跟踪性能评估的目标
◼ 能够准确衡量跟踪器估计目标状态的精度;
◼ 能够准确衡量跟踪器连续跟踪目标并稳定关联的能力;
◼ 通过简单少量的数字来量化跟踪器的整体性能;

多目标跟踪的性能评估
自动驾驶之心
◼ MOTP, Multiple Object Tracking Precision
◼ 表征跟踪轨迹估计的目标位置与真实目标位置的总误差。
◼ MOTA, Multiple Object Tracking Accuracy
◼ 表征全体跟踪轨迹的存在性(configuration)误差。
◼ 包括三个部分:误检、漏检、误匹配。
◼ 误匹配指同一个目标的跟踪轨迹(ID)发生变化:
◼ 可能是距离接近的两个跟踪轨迹发生了错误关联;
◼ 可能是跟踪轨迹出现了丢失继而产生了新的轨迹。
K. Bernardin, R. Stiefelhagen: Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics. JIVP 2008.

多目标跟踪的性能评估
自动驾驶之心
◼ 计算MOTP/MOTA的步骤
◼ 假设在t时刻有nt个跟踪轨迹{hi}和gt个真实目标{oj};
◼ 先将所有跟踪轨迹和真实目标匹配起来;
◼ 定义一个有效的匹配:
◼ 如果跟踪目标中心,则要求跟踪轨迹与目标的欧氏距离小于阈值;
◼ 如果跟踪目标的轮廓,则要求跟踪轨迹与目标的重叠部分大于阈值(0);
K. Bernardin, R. Stiefelhagen: Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics. JIVP 2008.

多目标跟踪的性能评估
自动驾驶之心
◼ 计算MOTP/MOTA的步骤
◼ 假设在t时刻,所有匹配对的集合为Mt,初始化为空:
◼ 遍历Mt−1中的每个匹配对(oi, hj),如果它们之间的距离/重叠仍然满足门限要
求,则将其放入Mt中;
◼ 对于剩下的真实目标和跟踪轨迹,利用匈牙利匹配算法计算全局匹配关系并加
入Mt中,这里仍然要求每个匹配对的距离/重叠仍然满足门限要求;
◼ 如果新计算的匹配对(oi, hk)与Mt−1中的匹配对(oi, hj)有冲突,则表示产生了1
次误匹配(mismatch),将t时刻的误匹配计数mmtt加1;(即Id switch)
K. Bernardin, R. Stiefelhagen: Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics. JIVP 2008.

多目标跟踪的性能评估
自动驾驶之心
◼ 计算MOTP/MOTA的步骤
◼ 假设在t时刻,所有匹配对的集合为Mt,初始化为空;
◼ 经过上述步骤,已经得到t时刻完整的匹配集合Mt:
◼ 计算Mt包含的匹配对数量,记为ct;
◼ 计算匹配对(oi, hj)中两者的距离dt i;
◼ 所有未匹配上的跟踪轨迹即误检,将其数量记为fpt;
◼ 所有未匹配上的真实目标即漏检,将其数量记为mt;
K. Bernardin, R. Stiefelhagen: Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics. JIVP 2008.

多目标跟踪的性能评估
自动驾驶之心
◼ 平均误差计算
◼ 先计算所有时刻的误差总和,再取平均;
◼ 如果先计算每个时刻的误差率,再取平均,会导致反直觉的结果;
 先求误差和再平均:漏检率80%;
 先求误差率再平均:漏检率50%。
K. Bernardin, R. Stiefelhagen: Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics. JIVP 2008.

多目标跟踪的性能评估
自动驾驶之心
◼ HOTA, Higher Order Tracking Accuracy
◼ 衡量跟踪轨迹匹配对齐真实轨迹的平均性能;
◼ 同时评估检测性能、关联性能、跟踪精度。
◼ 目标&特点
◼ 使用一个分数值来包含多个方面的性能评估结果;
◼ 评估长期的、高阶的跟踪关联性能;
◼ 可以分解成几个评估不同方面性能的子指标。
J. Luiten, A. Os̆ep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, B. Leibe: HOTA: A Higher Order Metric for Evaluating Multi-object Tracking. IJCV 2020.

多目标跟踪的性能评估
自动驾驶之心
◼ 概念定义
◼ 真实目标:gtDet, Grount-truth detections
◼ 跟踪轨迹:prDet, Predicted detections
◼ 正检(True Positive):相似度大于α的匹配对<gtDet, prDet>
◼ 漏检(False Negative) :未关联上任何prDet的gtDet
◼ 误检(False Positive) :未关联上任何gtDet的prDet
J. Luiten, A. Os̆ep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, B. Leibe: HOTA: A Higher Order Metric for Evaluating Multi-object Tracking. IJCV 2020.

多目标跟踪的性能评估
自动驾驶之心
◼ 给定正检(True Positve)c =< gtDet, prDet > ,定义:
◼ 正检关联(True Positive Associations)
◼ 漏检关联(False Negative Associations)
◼ 误检关联( False Positive Associations )
J. Luiten, A. Os̆ep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, B. Leibe: HOTA: A Higher Order Metric for Evaluating Multi-object Tracking. IJCV 2020.

多目标跟踪的性能评估
◼ HOTA的计算
◼ HOTA的分解
◼ HOTA分解为detection和association
◼ Detection分解为precision和recall
◼ Association分解为precision和recall
J. Luiten, A. Os̆ep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, B. Leibe: HOTA: A Higher Order Metric for Evaluating Multi-object Tracking. IJCV 2020.

多目标跟踪的性能评估
自动驾驶之心
◼ 指标对比
MOTP MOTA HOTA
• 仅评估位置跟踪精度;
• 计算相对简单
• 主要关注检测性能,对关联性能的
评估不足;
• 计算相对简单,思路直观;
• 兼顾检测性能、关联性能、跟踪精
度;
• 计算相对复杂,可以细分为几个子
指标;
J. Luiten, A. Os̆ep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, B. Leibe: HOTA: A Higher Order Metric for Evaluating Multi-object Tracking. IJCV 2020.

作业与实践04

自动驾驶之心
作业与实践
◼ 作业1:
• 阅读原论文,理解性能评估指标的设计思路。
• K. Bernardin, R. Stiefelhagen: Evaluating Multiple Object Tracking Performance: The CLEAR
MOT Metrics. JIVP 2008.
• J. Luiten, A. Os̆ep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, B. Leibe: HOTA: A Higher
Order Metric for Evaluating Multi-object Tracking. IJCV 2020.
◼ 作业2:
• 使用尽可能详细的伪代码实现MOTA的计算步骤

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星
球,获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 33

<!-- course-full-migration:autodrive:多传感器融合跟踪全栈教程-7014778a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230810-多传感器融合跟踪全栈教程 · 第5节-基于单传感器的多目标跟踪

第五节 基于单传感器的多目标跟踪
主  讲:Edison
公众号:自动驾驶之心
基于多传感器后融合的目标跟踪

基于单传感器的多目标跟踪
自动驾驶之心
Time tk
Nk−1 Tracks
at tk
Mk Measurements
at tk
Data
Association
Associated
Tracks
Associated
Measurements
Update
Track States
Updated
Tracks
States
Prediction
Unassociated
Measurements
Nk Tracks
at tk
Time tk−1
Nk−1 Tracks
at tk−1
Tracks
Management
Unassociated
Tracks

主要内容
1 2D CAMERA目标跟踪
2 2D RADAR目标跟踪
3 3D LIDAR目标跟踪

2D CAMERA目标跟踪01

2D Camera目标跟踪
自动驾驶之心
◼ 2D Camera目标检测
◼ Image上的2D Bounding Box
◼ 第k帧有Mk个检测结果,编号从0到Mk−1
◼ 状态表示
◼ [centerx, centery, width, height]
◼ [centerx, centery, aspect_ratio, height]
◼ [centerx, centery, aspect_ratio, area]
◼ [top_leftx, top_lefty, width, height]

2D Camera目标跟踪
自动驾驶之心
◼ 线性高斯系统建模
◼ 跟踪状态:x = [u, v, γ, h, ሶu, ሶv, ሶγ, ሶh]
◼ 匀速运动模型:xk = Fk ∗ xk−1
◼ 测量:y = um, vm, γm, hm
◼ 线性观测模型:yk = G ∗ xk
◼ 主要流程
◼ 状态预测
◼ 数据关联
◼ 状态更新
◼ 轨迹管理

2D Camera目标跟踪
自动驾驶之心
◼ 状态预测
◼ 匀速模型:xk = Fk ∗ xk−1
◼ uk = uk−1 + ሶuk ∗ ∆tk
◼ vk = vk−1 + ሶvk ∗ ∆tk
◼ γk = γk−1 + ሶγk ∗ ∆tk
◼ hk = hk−1 + ሶhk ∗ ∆tk
◼ ሶuk = ሶuk−1
◼ ሶvk = ሶvk−1
◼ ሶγk = ሶγk−1
◼ ሶhk = ሶhk−1

2D Camera目标跟踪
自动驾驶之心
◼ 数据关联
◼ 相似度描述:2D Bounding Box的IoU
◼ 关联算法:全局最大相似度和:匈牙利匹配
◼ < ti, mj > 是合法的/可行的匹配:IoUij > IoUmin
t2
t1
t4
t3
m2
m1
m4
m3

2D Camera目标跟踪
自动驾驶之心
◼ 状态更新
◼ 测量:2D Bounding Box,y = um, vm, γm, hm
◼ 观测模型:yk = G ∗ xk
◼ G =
1 0 0 0 0 0 0 0
0 1 0 0 0 0 0 0
0 0 1 0 0 0 0 0
0 0 0 1 0 0 0 0
◼ Kk = ෙPkGT(GෙPkGT + Rk)−1
◼ ෝxk = ෕xk + Kk(yk − G෕xk)

2D Camera目标跟踪
自动驾驶之心
◼ 轨迹管理
◼ 未关联上任何track的测量将会创建新的track
◼ 新创建的track自动进入“试用期”,关联到足够的测量才能成为正式track;
◼ 删除所有在TLost时间内未关联上任何测量的track将会被删除
◼ SORT, Simple Online and Realtime Tracking
◼ 问题:未考虑目标外观信息,在遮挡交汇情形下易出错。
Bewley, Alex, et al. "Simple online and realtime tracking." 2016 IEEE international conference on image processing (ICIP). IEEE, 2016.

2D Camera目标跟踪
◼ DeepSORT
◼ Simple online and realtime tracking with a deep association metric
◼ 增加了基于外观特征的相似性描述
◼ 增加了级联匹配策略
◼ 更好地跟踪遮挡和交汇的情景
Wojke, Nicolai, Alex Bewley, and Dietrich Paulus. "Simple online and realtime tracking with a deep association metric." 2017 IEEE international conference on image processing (ICIP). IEEE, 2017.

2D Camera目标跟踪
◼ 基于外观特征的相似性描述
◼ 基于大规模Re-ID数据集离线训练的CNN网络
◼ 为每个Bounding Box生成外观描述特征
◼ 该特征为128维单位向量rj, rj = 1
◼ 基于外观特征向量定义余弦距离度量:
◼ d i, j = min{1 − rj Trk i |rk i ∈ Ri}
◼ Ri为第i个track最近关联上的L个外观特征向量
Wojke, Nicolai, Alex Bewley, and Dietrich Paulus. "Simple online and realtime tracking with a deep association metric." 2017 IEEE international conference on image processing (ICIP). IEEE, 2017.

2D Camera目标跟踪
◼ 级联匹配
◼ 做K次匈牙利匹配;
◼ 第1次使用上一帧关联上测量的track进行匹配;
◼ 第2次使用最近1帧未关联上测量的track进行匹配;
◼ 第3次使用最近2帧未关联上测量的track进行匹配;
◼ ......
◼ 让最近被看到的track优先去参与匹配
Wojke, Nicolai, Alex Bewley, and Dietrich Paulus. "Simple online and realtime tracking with a deep association metric." 2017 IEEE international conference on image processing (ICIP). IEEE, 2017.

2D Camera目标跟踪
◼ 轨迹管理
Wojke, Nicolai, Alex Bewley, and Dietrich Paulus. "Simple online and realtime tracking with a deep association metric." 2017 IEEE international conference on image processing (ICIP). IEEE, 2017.

2D Camera目标跟踪
◼ DeepSORT源码讲解
◼ https://github.com/nwojke/deep_sort

2D RADAR目标跟踪02

2D Radar目标跟踪
自动驾驶之心
◼ 3D Radar目标检测
◼ 表示为质点
◼ 三个维度:range,theta,velocity(range rate)
◼ 以质点表示目标,一般没有尺寸
◼ 原始数据中的速度一般为相对速度
◼ 状态表示
◼ 极坐标:(r, θ, v)
◼ 笛卡尔坐标: x, y, vx, vy = (rcosθ, rsinθ, vcosθ, vsinθ)

2D Radar目标跟踪
自动驾驶之心
◼ 状态估计问题建模
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay] ,惯性的世界/自车坐标系
◼ 匀变速运动模型:xk = Fk ∗ xk−1
◼ 考虑极坐标测量:y = r, θ, v
◼ 从笛卡尔坐标系到极坐标系:非线性观测过程,可逆过程
◼ 逆变换为笛卡尔坐标: y = x, y, vxrel, vyrel
◼ 考虑笛卡尔坐标系下相对速度: y = x, y, vxrel, vyrel
◼ 从惯性的自车/世界坐标系到非惯性的传感器坐标系:线性观测过程,可逆过程
◼ 逆变换为绝对速度:x2 = R ∗ x1 + t,v2 = d dt R ∗ x1 + R ∗ v1 + vcoordinate
◼ 关于运动坐标系下坐标变换的详细推导,参考《机器人学中的状态估计》第6.2.4节
◼ 考虑惯性笛卡尔坐标系下的测量,线性观测模型:yk = G ∗ xk
Fk =
1 0 Δt 0 Δt2
2 0
0 1 0 Δt 0 Δt2
2
0 0 1 0 Δt 0
0 0 0 1 0 Δt
0 0 0 0 1 0
0 0 0 0 0 1

2D Radar目标跟踪
自动驾驶之心
◼ 状态预测
◼ 匀变速运动模型:xk = Fk ∗ xk−1
◼ xk = xk−1 + vx,k ∗ ∆tk +
1
2 ax,k ∗ ∆tk 2
◼ yk = yk−1 + vy,k ∗ ∆tk +
1
2 ay,k ∗ ∆tk 2
◼ vx,k = vx,k−1 + ax,k ∗ ∆tk
◼ vy,k = vy,k−1 + ay,k ∗ ∆tk
◼ ax,k = ax,k−1
◼ ay,k = ay,k−1
◼ 主要流程
◼ 状态预测
◼ 数据关联
◼ 状态更新
◼ 轨迹管理

2D Radar目标跟踪
自动驾驶之心
◼ 数据关联
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay]
◼ 惯性笛卡尔坐标系下测量:y = [xm, ym, vxm, vym]
◼ 无轮廓信息,选用基于距离的相似性度量
◼ 标准化欧氏距离
◼ d x, y 2 = x−xm 2+ y−ym 2
σpos2 +
vx−vxm 2+ vy−vym 2
σvel 2
◼ 马氏距离
◼ d x, y 2 = x − y TΣ−1 x − y
◼ d x, y 2 = x − y TΛ−1 x − y , Λ = diag(σi 2)
x
y

2D Radar目标跟踪
自动驾驶之心
◼ 根据需求选用匹配算法
◼ 误检和过分割少,实行一对一匹配:
◼ 匈牙利匹配:运算量大、误匹配少
◼ 最近邻匹配:运算量小、非全局最优
◼ 误检和过分割多,实行一对多匹配:
◼ 局部最近邻匹配
◼ 贪婪匹配

2D Radar目标跟踪
自动驾驶之心
◼ 状态更新:考虑非惯性极坐标系下的测量
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay]
◼ 测量:y = [r, θ, v]
◼ 非线性观测模型:yk = G ∗ xk + t
◼ xradar
yradar = R ∗ x y + t
◼ vxradar
vyradar =
d
dt R ∗ x y + R ∗ vx vy + vego
◼ r = xradar 2 + yradar 2
◼ θ = arctan2(yradar, xradar)
◼ v = vx,radar 2 + vy,radar 2

2D Radar目标跟踪
自动驾驶之心
◼ 状态更新:考虑非惯性笛卡尔坐标系下的测量
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay]
◼ 测量:y = [xm, ym, vxm, vym],由原始测量[r, θ, v]逆变换得到
◼ 线性观测模型:yk = G ∗ xk + t
◼ xm ym = R ∗ x y + t
◼ vxm vym = d dt R ∗ x y + R ∗ vx vy + vego
◼ Kk = ෙPkGT(GෙPkGT + Rk)−1
◼ ෝxk = ෕xk + Kk(yk − G෕xk)
v

2D Radar目标跟踪
自动驾驶之心
◼ 状态更新:测量在惯性传感器坐标系下
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay]
◼ 测量:y = [xm, ym, vxm, vym]
◼ 线性观测模型:yk = G ∗ xk + t
◼ G =
cosθ sinθ 0 0 0 0
−sinθ cosθ 0 0 0 0
0 0 cosθ sinθ 0 0
0 0 −sinθ cosθ 0 0
,t =
tx
ty
0
0
◼ Kk = ෙPkGT(GෙPkGT + Rk)−1
◼ ෝxk = ෕xk + Kk(yk − G෕xk)

2D Radar目标跟踪
自动驾驶之心
◼ 状态更新:测量在惯性世界/自车坐标系下
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay]
◼ 测量:y = [xm, ym, vxm, vym]
◼ 线性观测模型:yk = G ∗ xk
◼ G =
1 0 0 0 0 0
0 1 0 0 0 0
0 0 1 0 0 0
0 0 0 1 0 0
◼ Kk = ෙPkGT(GෙPkGT + Rk)−1
◼ ෝxk = ෕xk + Kk(yk − G෕xk)

2D Radar目标跟踪
自动驾驶之心
◼ 轨迹管理
◼ 新建轨迹
◼ 由未关联上的测量创建新跟踪轨迹
◼ 发布轨迹
◼ 发布连续观测Tpublish时间的轨迹
◼ 合并轨迹
◼ 如果两条轨迹在同一时刻的位置误差小于εpos且速度误差小于εvel则将其进行合并
◼ 删除轨迹
◼ 删除连续Tlost时间内未关联上任何测量的轨迹

3D LIDAR目标跟踪03

3D Lidar目标跟踪
自动驾驶之心
◼ 3D Lidar检测
◼ 表示为长方体
◼ 中心点坐标:(x, y, z)
◼ 朝向:欧拉角(roll, pitch, yaw)或四元数(w, x, y, z)
◼ 尺寸:(length, width, height)
◼ 自动驾驶应用
◼ 一般考虑坐标系的xOy平面与地面平行,因此z坐标为0;
◼ 一般考虑平面运动,因此roll和pitch均为0。

3D Lidar目标跟踪
自动驾驶之心
◼ 线性高斯系统建模
◼ 中心点:
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay]
◼ 匀变速运动模型: xk = Fk c ∗ xk−1
◼ 测量:y = xm, ym
◼ 朝向:
◼ 跟踪状态:o = [θ, ω]
◼ 匀速运动模型: ok = Fk o ∗ ok−1
◼ 测量:y = θ
◼ 尺寸:
◼ 跟踪状态:s = [l, w, h]
◼ 静止模型: sk = sk−1
◼ 测量:y = l, w, h

3D Lidar目标跟踪
自动驾驶之心
◼ 状态预测:中心点位置
◼ 匀变速运动模型:xk = Fk c ∗ xk−1
◼ xk = xk−1 + vx,k ∗ ∆tk +
1
2 ax,k ∗ ∆tk 2
◼ yk = yk−1 + vy,k ∗ ∆tk +
1
2 ay,k ∗ ∆tk 2
◼ vx,k = vx,k−1 + ax,k ∗ ∆tk
◼ vy,k = vy,k−1 + ay,k ∗ ∆tk
◼ ax,k = ax,k−1
◼ ay,k = ay,k−1
◼ 状态预测:朝向
◼ 匀速运动模型: ok = Fk o ∗ ok−1
◼ θk = θk−1 + ωk ∗ ∆tk
◼ ωk = ωk−1
◼ 状态预测:尺寸
◼ 静止模型: sk = sk−1
◼ lk = lk−1
◼ wk = wk−1
◼ hk = hk−1

3D Lidar目标跟踪
自动驾驶之心
◼ 数据关联
◼ 相似性度量
◼ 目标与测量的中心点的距离:欧氏距离/马氏距离
◼ BEV视角下目标与测量的投影矩形的IoU
◼ 关联匹配算法
◼ 最近邻匹配算法
◼ 匈牙利匹配算法

3D Lidar目标跟踪
自动驾驶之心
◼ 状态更新:中心点位置
◼ 跟踪状态:x = [x, y, vx, vy, ax, ay]
◼ 测量:y = [xm, ym]
◼ 线性观测模型:yk = G ∗ xk
◼ G = 1 0 0 0 0 0 0 1 0 0 0 0
◼ 卡尔曼更新
◼ Kk = ෙPkGT(GෙPkGT + Rk)−1
◼ ෝxk = ෕xk + Kk(yk − G෕xk)
◼ 状态预测:朝向
◼ 跟踪状态:o = [θ, ω]
◼ 测量:y = [θm, ωm]
◼ 线性观测模型:yk = G ∗ xk
◼ G = 1 0
◼ 状态预测:尺寸
◼ 跟踪状态:s = [l, w, h]
◼ 测量:y = lm, wm, hm
◼ G = I3×3

3D Lidar目标跟踪
自动驾驶之心
◼ 轨迹管理
◼ 新建轨迹
◼ 由未关联上的测量创建新跟踪轨迹
◼ 发布轨迹
◼ 发布连续观测Tpublish时间的轨迹
◼ 面积/体积较大的目标可以优先发布
◼ 合并轨迹
◼ 如果两条轨迹在同一时刻的重叠区域面积大于sgating则将其进行合并
◼ 删除轨迹
◼ 删除连续Tlost时间内未关联上任何测量的轨迹

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 34

## 推荐学习资源

- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)
- [Deep SORT: Simple Online and Realtime Tracking with a Deep Association Metric](https://arxiv.org/abs/1703.07402)

## 关联技能点

→ `cv-track`、`ad-filter`、`metrics`、`cv-det`、`coord`、`embedding`

